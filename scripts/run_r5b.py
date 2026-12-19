"""Detached World 1 supervisor. Only GPUs explicitly listed for R5B are eligible."""
import fcntl
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from urllib.request import build_opener,ProxyHandler
from src.r5b import ROOT,RUNS,PORT,STRIDE,GROUPS,jobs,config,make_plan,calibrate,verify,summarize,require,read,write

PY=[sys.executable,'-u','-B','-m']
STATE=RUNS/'manager.json'

def active():
    with (RUNS/'manager.lock').open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False

def snapshot():
    state=read(STATE,{})
    wave=state.get('wave','smoke')
    root=RUNS/wave
    plan=read(root/'plan.json')
    rows=[]
    eta=[]
    for job in jobs():
        folder=root/job['id']
        j=dict(job)
        if plan:
            j['budget']=config(plan,job)['base']['total_steps']
        j.update(read(folder/'progress.json',{}))
        j.setdefault('gpu',state.get('mapping',{}).get(job['id'],'-'))
        code=read(folder/'exit.json')
        if code:
            j['phase']='异常退出 '+str(code)
        if j.get('sps'):
            eta.append((j['budget']-j['step'])/j['sps'])
        rows.append(j)
    return dict(state=state,jobs=rows,active=active(),now=time.time(),eta=round(max(eta)) if len(eta)==len(GROUPS) else None,
                free=round(shutil.disk_usage(ROOT).free/2**30,1))

def assign(request,listing,visible=None):
    cards=[]
    for line in listing.splitlines():
        i,uuid,name,free,used,busy=map(str.strip,line.split(','))
        if i not in request or (visible is not None and not {i,uuid}.intersection(visible)):
            continue
        if 'A100' in name and int(used)<512 and int(busy)<25 and int(free)>70000:
            cards.append((i,uuid))
    require(cards,'指定卡当前没有空闲的 A100，请查 nvidia-smi 和 GPU 可见范围')
    order=[0,1,1,0,0,1,0,1,0,1,0,1,0,1,1,0] if len(cards)==2 else range(16)
    return {k:cards[i%len(cards)] for k,i in zip(GROUPS,order)}

def batches(slots):
    # Never place more than eight PPO processes on one card.
    if len(set(slots.values()))==1:
        return [list(GROUPS[:8]),list(GROUPS[8:])]
    return [list(GROUPS)]

def devices():
    require(platform.node().split('.')[0]=='lyg0326','主机与计划不符')
    require(shutil.disk_usage(ROOT).free>24*2**30 and shutil.disk_usage('/dev/shm').free>2**30,'可用磁盘需 24 GiB，共享内存需 1 GiB')
    requested=os.getenv('R5B_GPUS','5,7').split(',')
    visible=os.getenv('CUDA_VISIBLE_DEVICES')
    listing=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'],text=True).strip()
    print('CPU',len(os.sched_getaffinity(0)),'候选卡',requested,flush=True)
    slots=assign(requested,listing,None if visible is None else visible.split(','))
    print('任务分配', {k:v[0] for k,v in slots.items()},flush=True)
    return slots

def capacity(root):
    rates=[]
    for j in jobs():
        p=root/j['id']/'logs'
        times=[read(f)['seconds'] for f in sorted(p.glob('*.json'))[1:]]
        rates.append(round(STRIDE/statistics.median(times),2))
    return rates

def wave(plan,state,slots):
    tag='smoke' if plan['smoke'] else 'formal'
    root=RUNS/tag
    root.mkdir(exist_ok=True)
    require(read(root/'plan.json',plan)==plan,'计划与已有目录不匹配')
    write(root/'plan.json',plan)
    state.update(phase='并发短测' if plan['smoke'] else '正式实验',wave=tag,
                 mapping={k:v[0] for k,v in slots.items()},nominal_frames=plan['nominal_frames'])
    write(STATE,state)
    procs={}
    def launch(k,attempt):
        path=root/k
        path.mkdir(exist_ok=True)
        card,uuid=slots[k]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,R5B_GPU=card)
        if (path/'exit.json').exists():
            (path/'exit.json').rename(path/('exit-%d.json'%time.time_ns()))
        with (path/'train.log').open('a') as log:
            proc=subprocess.Popen(PY+['src.r5b_train',str(path)],env=env,stdout=log,stderr=subprocess.STDOUT)
        procs[k]=(proc,attempt)
        print(tag,k,'GPU',card,'PID',proc.pid,'attempt',attempt,flush=True)
    failures=[]
    for index,keys in enumerate(batches(slots),1):
        state.update(batch=index,batches=len(batches(slots)),running=keys)
        write(STATE,state)
        for k in keys:
            if read(root/k/'exit.json')!=0:
                launch(k,1)
        while procs:
            for k,(p,attempt) in list(procs.items()):
                if p.poll() is None:
                    continue
                del procs[k]
                write(root/k/'exit.json',p.returncode)
                print(tag,k,'exit',p.returncode,flush=True)
                if p.returncode:
                    print((root/k/'train.log').read_bytes()[-1400:].decode(errors='replace'),flush=True)
                    if attempt<2 and shutil.disk_usage(ROOT).free>3*2**30:
                        launch(k,attempt+1)
                    else:
                        failures.append(k)
            if procs:
                time.sleep(3)
    require(not failures,'异常组 '+str(failures))
    state.update(phase='验收')
    write(STATE,state)
    total=verify(root,plan['smoke'])
    summarize(root)
    write(root/'done.json',dict(episodes=total,finished=time.time()))
    print(tag,'验收通过',total,flush=True)

def manage(action):
    lock=(RUNS/'manager.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (RUNS/'formal/done.json').exists():
        return
    state=dict(pid=os.getpid(),started=time.time(),wave='smoke',phase='资源检查')
    write(STATE,state)
    try:
        slots=devices()
        subprocess.run(PY+['pytest','-q','tests/test_r5b.py','--disable-warnings','-p','no:cacheprovider'],check=True)
        pilot=RUNS/'smoke'
        if not (pilot/'done.json').exists():
            wave(make_plan(3,True),state,slots)
        verify(pilot,True)
        if action!='smoke':
            rates=capacity(pilot)
            plan=read(RUNS/'formal/plan.json') or calibrate(rates,batches(slots))
            state.update(smoke_sps=rates)
            print('短测步速',rates,'每组名义帧数',plan['nominal_frames'],flush=True)
            wave(plan,state,slots)
        state.update(phase='已验收',finished=time.time())
    except BaseException as exc:
        state.update(phase='失败',error=str(exc))
        traceback.print_exc()
        raise
    finally:
        write(STATE,state)

def background(module,args,fn):
    with (RUNS/fn).open('a') as f:
        return subprocess.Popen(PY+[module]+args,start_new_session=True,stdin=subprocess.DEVNULL,stdout=f,stderr=f)

def web():
    for i in range(25):
        try:
            with build_opener(ProxyHandler({})).open('http://127.0.0.1:%s/health'%PORT,timeout=1) as r:
                require(r.read()==b'r5b-lyg0326','端口被占用')
            return
        except OSError:
            if i==0:
                background('scripts.r5b_web',[],'web.log')
            time.sleep(.2)
    raise RuntimeError('看板启动失败，检查 runs/r5b/web.log')

def status():
    s=snapshot()
    print('运行中' if s['active'] else '已停止',s['state'].get('phase','待启动'),s['state'].get('error',''),
          '可用 GiB',s['free'],'最长剩余训练分钟',round(s['eta']/60) if s['eta'] is not None else '待测')
    for j in s['jobs']:
        print('GPU',j['gpu'],j['id'],j['name'],j['skip'],'帧 seed',j['seed'],
              j.get('phase','待启动'),j.get('step',0),'/',j.get('budget','-'),j.get('sps','-'),'步/秒',
              '上台',j.get('counts',{}).get('land',0),'1-3 训练通关',j.get('counts',{}).get('flags',0),'终测',j.get('last',''))

def main(action):
    RUNS.mkdir(parents=True,exist_ok=True)
    if action=='manager':
        return manage(sys.argv[2])
    if action=='web':
        return web()
    if action=='status':
        return status()
    require(action in ('start','resume','smoke'),'未知命令')
    if active() or (RUNS/'formal/done.json').exists():
        return status()
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if f.stat().st_uid==os.getuid() and any(m in f.read_bytes() for m in (b'src.r5b_train\x00',b'src.r5_train\x00')):
                raise SystemExit('仍有 R5B 训练进程，避免重复启动')
        except OSError:
            pass
    if (RUNS/'formal').exists() and action!='resume':
        raise SystemExit('存在正式记录，请用 resume 恢复')
    devices()
    try:
        web()
    except Exception as e:
        print('看板暂不可用，训练继续',e)
    proc=background('scripts.run_r5b',['manager',action],'manager.log')
    for _ in range(30):
        time.sleep(.4)
        if proc.poll() is not None:
            print((RUNS/'manager.log').read_bytes()[-1600:].decode(errors='replace'))
            raise SystemExit('调度未启动，请查 log')
        if active() and read(STATE,{}).get('mapping') and read(STATE,{}).get('pid')==proc.pid:
            break
    require(active() and read(STATE,{}).get('pid')==proc.pid,'后台未启动，请检查 log')
    print('R5B 后台已启动，PID',proc.pid, '仅短测' if action=='smoke' else '自动执行短测、正式训练和终测。现在可以关闭 Mac。')
    status()

if __name__=='__main__':
    main(sys.argv[1])
