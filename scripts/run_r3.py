"""One detached scheduler, one training process per GPU, one shared deadline."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback

from scripts.manage_2b import PY, URL, background, serve as serve_base
from src.live import ROOT, RUNS, atomic, dump
from src.multi_2b import run_name
from src.r3 import configurations, protocol, PLAN
from src.r3_results import read, snapshot, summarize, verify

BASE=RUNS/'r3'
STATE=BASE/'state.json'
BUDGET=protocol()['time_budget']
CONFIGS={cfg['r3_id']:cfg for cfg in configurations()}


def save(s):
    s['heartbeat']=time.time()
    atomic(STATE,dump(s))
    atomic(BASE/'backup.json',dump(s))


def devices():
    tokens=[s.strip() for s in os.getenv('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')]
    if len(tokens) not in (4,8) or len(set(tokens))!=len(tokens) or not all(
            re.fullmatch(r'(?:\d+|GPU-[\da-fA-F-]+)',s) for s in tokens):
        raise ValueError('请指定 4 或 8 张不同的可用卡')
    return tokens


def preflight(ids):
    if shutil.disk_usage(ROOT).free<15*2**30:
        raise RuntimeError('剩余磁盘不足 15 GiB')
    subprocess.run(PY+['-c','''import torch,sys,numpy,platform,importlib.metadata as md
print(platform.python_version(),torch.__version__,torch.version.cuda,numpy.__version__,md.version("gym-super-mario-bros"))
assert numpy.__version__=="1.23.5" and md.version("gym-super-mario-bros")=="7.4.0"
assert torch.cuda.device_count()==int(sys.argv[1]),"GPU 数量与分配不一致"
for i in range(torch.cuda.device_count()):
    if hasattr(torch.cuda,"mem_get_info") and torch.cuda.mem_get_info(i)[0]<6*2**30:
        raise RuntimeError("GPU %d 可用显存不足 6 GiB"%i)
    print(i,torch.cuda.get_device_name(i),torch.ones(1,device="cuda:%d"%i).item())
''',str(len(ids))],env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(ids)),check=True,timeout=120)


def initial(now,ids):
    jobs={k:dict(status='排队',priority=c['priority'],goal=c['warp']['goal'],attempts=[])
          for k,c in CONFIGS.items()}
    if len(ids)==4:
        first='A1 B1 C1 D1 E1 F1 I1 J1 E2 F2 E3 F3'.split()
        jobs={k:jobs[k] for k in first+[x for x in jobs if x not in first]}
    return dict(started=now,deadline=now+60*BUDGET['wall_minutes'],
                cutoff=now+60*BUDGET['work_cutoff_minutes'],
                latest_start=now+60*BUDGET['latest_start_minutes'],gpus=ids,
                jobs=jobs,phase='准备',smoke={},plan_sha256=CONFIGS['A1']['plan_sha256'])


def pending(s,now):
    completed=[j['finished']-j['started'] for j in s['jobs'].values() if j['status']=='完成']
    reserve=max([60*BUDGET['planning_minutes_per_job']]+completed)
    if now>s['latest_start'] or now+reserve>s['cutoff']:
        return []
    return [k for k,j in s['jobs'].items() if j['status']=='排队']


def spawn(args,gpu,log):
    with log.open('x') as out:
        return subprocess.Popen(PY+args,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),
            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)


def terminate(p):
    if p.poll() is None:
        try:
            os.killpg(p.pid,signal.SIGTERM)
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait(timeout=5)
        except ProcessLookupError:
            pass


def checks(s,ids):
    s.update(phase='短测',note='检查依赖、30 种开局与 GPU')
    save(s)
    preflight(ids)
    subprocess.run(PY+['-m','pytest','-q','-p','no:cacheprovider','--disable-warnings',
                       '--tb=short','tests/test_r3.py','tests/test_warp.py','tests/test_r3_queue.py',
                       '-k','not test_rnd and not test_vector_rnd'],check=True,timeout=300)
    # If the optional RND branch fails, still run the non-RND controls.
    active={}
    try:
        for group,gpu in zip(('G','H'),ids):
            log=BASE/('check_%s_%d.log'%(group,time.time_ns()))
            p=spawn(['-m','scripts.r3_smoke',group],gpu,log)
            active[group]=p
            s['smoke'][group]=dict(pid=p.pid,start=time.time(),gpu=gpu,log=log.name,status='运行中')
        while active:
            for group,p in list(active.items()):
                item=s['smoke'][group]
                if time.time()-item['start']>600 or time.time()>=s['cutoff']:
                    terminate(p)
                if p.poll() is not None:
                    text=(BASE/item['log']).read_text(errors='replace')
                    ok=p.returncode==0 and 'R3_SMOKE_OK '+group in text
                    item.update(status='通过' if ok else '失败',exit=p.returncode)
                    if not ok:
                        print(text[-2200:],flush=True)
                    del active[group]
            save(s)
            if active:
                time.sleep(3)
    finally:
        for p in active.values():
            terminate(p)
    if s['smoke']['G']['status']!='通过':
        raise RuntimeError('G 短测失败，见 runs/r3/'+s['smoke']['G']['log'])
    if s['smoke']['H']['status']!='通过':
        for k,j in s['jobs'].items():
            if k.startswith('H') and j['status']=='排队':
                j.update(status='跳过',note='RND 短测失败')
    s['checked']=True
    save(s)


def issue(s,key,gpu):
    j=s['jobs'][key]
    cfg=dict(CONFIGS[key],stop_at=s['cutoff'])
    if j['attempts']:
        cfg['tag']+='_retry%d'%len(j['attempts'])
    name=run_name(cfg)
    path=BASE/(name+'.json')
    if (RUNS/name).exists() or path.exists() or path.with_suffix('.log').exists():
        raise FileExistsError('已有同名任务 '+name)
    j.update(name=name,gpu=gpu,started=time.time(),status='运行中',pid=None,exit=None,note='初始化')
    save(s)
    atomic(path,dump(cfg))
    p=spawn(['-m','src.train_dqn_v2',str(path)],gpu,path.with_suffix('.log'))
    j['pid']=p.pid
    print('START',key,gpu,p.pid,flush=True)
    return p,cfg


def finalize(j,code,cfg,reason=''):
    j.update(exit=code,finished=time.time())
    try:
        if code!=0 or reason:
            raise ValueError(reason or '退出码 %s，检查 %s.log'%(code,j['name']))
        result=verify(RUNS/j['name'],cfg)
        j.update(status='完成',note='已验收',last_hits=result['evaluations'][-1]['goal_hits'])
    except Exception as exc:
        j.update(status='截止' if reason=='预算截止' else '失败',note=str(exc)[:240])
    print('END',j['name'],j['status'],j['note'],flush=True)


def supervise(s,ids):
    active={}
    s.update(phase='训练',note='每卡一个任务，按优先级自动补位')
    save(s)
    try:
        while True:
            now=time.time()
            free=list(ids)
            changed=False
            for k,(p,cfg) in list(active.items()):
                j=s['jobs'][k]
                reason=''
                if p.poll() is None:
                    progress=RUNS/j['name']/'progress.json'
                    last=progress.stat().st_mtime if progress.is_file() else j['started']
                    if now>=s['cutoff']:
                        reason='预算截止'
                    elif now-last>1200:
                        reason='20 分钟没有进度'
                    if reason:
                        terminate(p)
                if p.poll() is None:
                    free.remove(j['gpu'])
                else:
                    finalize(j,p.returncode,cfg,reason)
                    del active[k]
                    changed=True
                    save(s)
            todo=pending(s,time.time())
            if shutil.disk_usage(ROOT).free < 3*2**30:
                s['note']='磁盘余量过低，停止派发'
                todo=[]
            if not todo:
                for j in s['jobs'].values():
                    if j['status']=='排队':
                        j.update(status='跳过',note='剩余时间或磁盘不足')
            for k,gpu in zip(todo,free):
                if not pending(s,time.time()):
                    break
                active[k]=issue(s,k,gpu)
                save(s)
            if changed:
                summarize(RUNS)
            if not active:
                break
            save(s)
            time.sleep(5)
    finally:
        for k,(p,cfg) in active.items():
            terminate(p)
            finalize(s['jobs'][k],p.returncode,cfg,'调度中断')
        save(s)
    s.update(phase='结束',finished=time.time(),note='按任务状态验收，未完成项不计入成绩')
    save(s)
    summarize(RUNS)


def restore(s,ids):
    if not s or s.get('plan_sha256')!=CONFIGS['A1']['plan_sha256']:
        raise ValueError('原调度记录缺失或协议已变，未重启')
    if time.time()>s['latest_start']:
        raise ValueError('已超过本轮最晚派发时间，保留现有结果')
    # A dead coordinator may have live detached children. Never duplicate them.
    owned=list(s['jobs'].values())+list(s.get('smoke',{}).values())
    for item in owned:
        if not item.get('pid'):
            continue
        path=Path('/proc')/str(item['pid'])/'cmdline'
        try:
            args=path.read_bytes().split(b'\0')
            if (b'src.train_dqn_v2' in args or b'scripts.r3_smoke' in args) and (path.parent/'cwd').resolve()==ROOT:
                raise ValueError('仍有本轮训练或短测在运行，未重新派发')
        except OSError:
            continue
    for k,j in s['jobs'].items():
        if j['status']=='完成':
            continue
        if j.get('name'):
            j['attempts'].append({a:b for a,b in j.items() if a!='attempts'})
        j.update(name=None,started=None,finished=None,pid=None,status='排队',note='',exit=None)
    s.update(gpus=ids,phase='恢复',finished=None,note='',checked=False)
    return s


def manager(resume):
    with (RUNS/'r3-manager.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ids=devices()
        if resume:
            s=restore(read(STATE) or read(BASE/'backup.json'),ids)
        else:
            BASE.mkdir()
            s=initial(time.time(),ids)
            shutil.copyfile(PLAN,BASE/'protocol.json')
        s['pid']=os.getpid()
        save(s)
        try:
            checks(s,ids)
            supervise(s,ids)
        except BaseException as exc:
            s.update(phase='异常',note=str(exc)[:350])
            save(s)
            traceback.print_exc()
            raise


def status():
    a=snapshot()
    print('R3',a['phase'] or '未启动',a['note'] or '',flush=True)
    if a['cutoff']:
        print('训练截止',time.strftime('%m-%d %H:%M',time.gmtime(a['cutoff']+8*3600)),'北京时间')
    for k,v in (a['smoke'] or {}).items():
        print('短测',k,v['status'],v['log'])
    for row in a['rows']:
        if row['status']=='排队':
            continue
        t=row.get('train_warp') or {}
        last=(row.get('scores') or {}).get('last',{})
        print(row['id'],'GPU',row.get('gpu'),row['status'],row.get('step',0),'步',
              '训练 2/3/4','/'.join(str(t.get(k,0)) for k in ('2-1','3-1','4-1')),
              '终测目标',str(last['goal_hits'])+'/30' if last else '—',row['note'] or '')
    print('总览',URL+'r3.html')


def web():
    serve_base(r3=True)
    print('R3 总览',URL+'r3.html')


def start(resume):
    if not resume and BASE.exists():
        status()
        print('目录已存在，未重复启动。')
        return
    try:
        web()
    except SystemExit as exc:
        print('看板未启动，可用 web 重试',exc)
    p=background(['-m','scripts.run_r3','recover' if resume else 'manager'],'r3-manager')
    print('调度器正在后台自检，SSH 断开不影响后台运行。',flush=True)
    for i in range(240):
        time.sleep(3)
        s=read(STATE)
        if p.poll() is not None or (s.get('pid')==p.pid and s.get('phase')=='异常'):
            print((RUNS/'r3-manager.log').read_text(errors='replace')[-2000:])
            raise SystemExit('启动未通过，请查看上方原因。')
        if s.get('pid')!=p.pid:
            continue
        if i%10==0:
            print(s['phase'],s.get('note',''),{k:item['status'] for k,item in s.get('smoke',{}).items()},flush=True)
        if s['phase']=='训练':
            running=[r for r in s['jobs'].values() if r['status']=='运行中']
            if running and all(read(RUNS/r['name']/'progress.json').get('step',0)>=500 for r in running):
                status()
                print('后台正式训练已开始，%d 个进程均已写入进度，可以关闭终端。'%len(running))
                return
    status()
    print('请用 status 核对，尚未确认所有进程都写入进度。')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['start','resume','status','plan','manager','recover','web'])
    mode=parser.parse_args().action
    RUNS.mkdir(exist_ok=True)
    if mode=='plan':
        for w in protocol()['queue']:
            print(w['priority'],*w['ids'])
        print('每项 200 万决策步，24 项主体、8 项视时间补做。')
    elif mode=='status':
        status()
    elif mode=='web':
        web()
    elif mode in ('manager','recover'):
        manager(mode=='recover')
    else:
        start(mode=='resume')


if __name__=='__main__':
    main()
