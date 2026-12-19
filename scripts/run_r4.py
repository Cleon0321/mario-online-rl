"""Single-host R4 scheduler. The only supported training target is lyg0326."""
import fcntl
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from urllib.request import build_opener, ProxyHandler

from src.r4 import ROOT, RUNS, config, read, write
from src.r4_results import require, summarize, verify, verify_job

PORT = 8774
PY = [sys.executable,'-u','-B','-m']
MANAGER = RUNS/'manager.json'


def active():
    with (RUNS/'manager.lock').open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def snapshot():
    state = read(MANAGER, {})
    name = state.get('wave', 'smoke')
    root = RUNS/name
    cfg = read(root/'config.json', config(name=='smoke'))
    jobs = []
    for job in cfg['jobs']:
        folder = root/job['id']
        status = read(folder/'progress.json', {})
        for phase in ('train','final'):
            code = read(folder/(phase+'.exit.json'))
            if code:
                status['phase'] = '异常退出 '+str(code)
        jobs.append({**job, **status})
    eta = None
    running = active()
    if running and name=='formal' and all(j.get('dev') for j in jobs):
        # Coarse estimate only. All final evaluations wait for the slowest training job.
        trains, finals = [], []
        for j in jobs:
            seconds = j['dev_seconds'] / len(j['dev'])
            pending = 8 - len(j['dev'])
            trains.append(j['train_left_s'] + pending*seconds)
            count = 540*sum(k not in j for k in ('last','best'))
            if j['phase'] in ('last','best') and j['evaluated'] >= 8:
                count -= j['evaluated']
                finals.append(count*j['eval_seconds']/j['evaluated'])
            else:
                finals.append(count*seconds/60)
        eta = round(max(trains)+max(finals))
    return dict(state=state, jobs=jobs, active=running, now=time.time(), eta=eta,
                free=round(shutil.disk_usage(ROOT).free/2**30,1))


def resources():
    require(platform.node().split('.')[0]=='lyg0326', '目标主机不匹配')
    require(os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7')=='0,1,2,3,4,5,6,7',
            'GPU 可见范围不同，请核查资源分配')
    n = len(os.sched_getaffinity(0))
    limit = Path('/sys/fs/cgroup/cpu.max')
    if limit.exists():
        quota, period = limit.read_text().split()
        if quota != 'max':
            n = min(n, int(quota)//int(period))
    else:
        quota = Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
        if quota.exists() and int(quota.read_text())>0:
            n = min(n, int(quota.read_text())//int(quota.with_name('cpu.cfs_period_us').read_text()))
    print('CPU 配额', n, '磁盘余量 GiB', round(shutil.disk_usage(ROOT).free/2**30))
    require(shutil.disk_usage(ROOT).free>20*2**30 and shutil.disk_usage('/dev/shm').free>2**30,
            '磁盘余量需 20 GiB，共享内存需 1 GiB')
    if n<128:
        print('可用 CPU 低于 128，预计训练速度下降')
    lines = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'],text=True).strip().splitlines()
    shared = os.environ.get('MARIO_R4_SHARED') == '1'
    gpus = {}
    if shared:
        print('共享模式已开启，GPU 利用率仅作提示，训练吞吐可能降低')
    for line in lines:
        index, uuid, name, free, busy = [x.strip() for x in line.split(',')]
        require('A100' in name, '目标 GPU 型号不符 '+line)
        require(int(free)>65000, 'GPU 空闲显存需超过 65000 MiB '+line)
        if int(busy)>=25:
            message = f'GPU {index} 本次利用率 {busy}%，空闲显存 {free} MiB'
            require(shared, message+'，默认暂停。允许共享时在 Mac 上用 bash ~/mario-r4.sh shared')
            print(message)
        gpus[int(index)] = uuid
    require(set(gpus)==set(range(8)), '未发现完整的 8 张卡')
    return gpus


def run_wave(smoke, state):
    cfg = config(smoke)
    wave = 'smoke' if smoke else 'formal'
    root = RUNS/wave
    root.mkdir(exist_ok=True)
    if (root/'config.json').exists():
        require(read(root/'config.json')==cfg, '运行配置已变化')
    else:
        write(root/'config.json',cfg)
    state.update(wave=wave)
    old_lock = read(root/'locked.json')
    for phase in ('train','final'):
        pending = []
        for job in cfg['jobs']:
            path = root/job['id']
            if read(path/(phase+'.exit.json'))==0:
                verify_job(path, cfg, job, phase=='final')
                continue
            if path.exists():
                archive = RUNS/'replaced'/('%s-%s-%s'%(wave,path.name,time.time_ns()))
                archive.parent.mkdir(exist_ok=True)
                if phase=='train':
                    require(old_lock is None, '已有锁定记录，禁止修改训练权重')
                    path.rename(archive)
                else:
                    archive.mkdir()
                    for name in ['last','best','final.log','final.exit.json','completion.json']:
                        if (path/name).exists():
                            (path/name).rename(archive/name)
            path.mkdir(exist_ok=True)
            pending.append((job, path))
        state.update(phase=phase, pending=[job['id'] for job,_ in pending])
        write(MANAGER,state)
        if pending:
            gpus = resources() if phase=='train' else {}
            if gpus:
                write(root/'devices.json',gpus)
            procs = {}
            try:
                for job, path in pending:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus.get(job['slot'],''))
                    with (path/(phase+'.log')).open('a') as log:
                        p = subprocess.Popen(PY+['src.r4_train',str(path),phase],env=env,
                                             stdout=log,stderr=subprocess.STDOUT)
                    procs[path] = p
                    print(wave, phase, path.name, 'PID', p.pid)
                failures = []
                while procs:
                    for path, p in list(procs.items()):
                        if p.poll() is None:
                            continue
                        write(path/(phase+'.exit.json'),p.returncode)
                        if p.returncode:
                            failures.append(path.name)
                            print('任务异常',path,phase, (path/(phase+'.log')).read_text(errors='replace')[-1200:])
                        del procs[path]
                    if procs:
                        time.sleep(2)
                require(not failures, '以下组退出异常 '+','.join(failures))
            finally:
                for p in procs.values():
                    if p.poll() is None:
                        p.terminate()
        if phase=='train':
            locked = {j['id']:verify_job(root/j['id'],cfg,j) for j in cfg['jobs']}
            if old_lock is not None:
                require(locked==old_lock, '冻结后检测到权重变动')
            else:
                write(root/'locked.json',locked)
            state['locked'] = time.time()
            write(MANAGER,state)
    total = verify(root,smoke)
    if not smoke:
        summarize(root)
    else:
        clips = list(root.glob('*/*/*.mp4'))
        frames = sum(r['decision_steps']+1 for p in root.glob('*/*/results.json') for r in read(p)['episodes'])
        byte_rate = sum(p.stat().st_size for p in clips)/frames
        print('短测每录像帧平均字节数',round(byte_rate),'按每局 1000 次决策推算 GiB',round(byte_rate*12480*1001/2**30,2))
        print('短测各组步/秒', {j['id']:read(root/j['id']/'progress.json')['sps'] for j in cfg['jobs']})
    write(root/'done.json', dict(episodes=total, finished=time.time()))
    print(wave, '验收完成',total)


def manage(action):
    lock = (RUNS/'manager.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (RUNS/'formal/done.json').exists():
        print('正式任务已完成，不重复启动')
        return
    state = dict(pid=os.getpid(), started=time.time(), phase='自检', wave='smoke',
                 shared=os.environ.get('MARIO_R4_SHARED')=='1')
    write(MANAGER,state)
    try:
        subprocess.run(PY+['pytest','-q','tests/test_r4.py','--disable-warnings','-p','no:cacheprovider'],check=True)
        if not (RUNS/'smoke/done.json').exists():
            run_wave(True,state)
        else:
            verify(RUNS/'smoke',True)
        if action!='smoke':
            state.pop('locked',None)
            run_wave(False,state)
        state.update(phase='完成',finished=time.time())
    except BaseException as exc:
        state.update(phase='失败',error=str(exc))
        traceback.print_exc()
        raise
    finally:
        write(MANAGER,state)


def background(module, args, logfile):
    with (RUNS/logfile).open('a') as log:
        return subprocess.Popen(PY+[module]+args,start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=log,stderr=subprocess.STDOUT)


def web():
    for i in range(25):
        try:
            with build_opener(ProxyHandler({})).open('http://127.0.0.1:%s/health'%PORT,timeout=1) as r:
                require(r.read()==b'r4-lyg0326','端口被其他服务使用')
            return
        except OSError:
            if i==0:
                background('scripts.r4_web',[], 'web.log')
            time.sleep(.2)
    raise RuntimeError('看板启动失败，请查看 runs/r4/web.log')


def main(action):
    RUNS.mkdir(parents=True,exist_ok=True)
    if action=='manager':
        manage(sys.argv[2])
    elif action=='web':
        web()
    elif action=='status':
        s = snapshot()
        print('后台运行中' if s['active'] else '调度已停止', s['state'], '磁盘剩余 GiB',s['free'])
        for j in s['jobs']:
            print('GPU', j['slot'], j['id'], j.get('phase','待启动'), j.get('step',0),'/',j.get('budget','-'),
                  j.get('sps','-'),'步/秒', 'dev', j.get('dev',[])[-1:], 'last', j.get('last',{}).get('argmax',''))
    elif action in ('start','smoke','resume'):
        web()
        if active() or (RUNS/'formal/done.json').exists():
            return main('status')
        if action!='resume' and (RUNS/'formal').exists():
            raise SystemExit('存在正式记录，请先查 status，再用 resume 只重跑中断的组')
        if any(b'src.r4_train\x00' in x for x in accessible_processes()):
            raise SystemExit('检测到 R4 子进程，避免重复启动')
        resources()
        proc = background('scripts.run_r4',['manager',action],'manager.log')
        time.sleep(1)
        require(proc.poll() is None and active(),'后台未启动，请查看 log')
        print('后台已启动，PID',proc.pid,'短测后自动运行正式实验' if action!='smoke' else '只做短测')
    else:
        raise SystemExit('start | smoke | status | resume | web')


def accessible_processes():
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if path.stat().st_uid == os.getuid():
                yield path.read_bytes()
        except OSError:
            pass


if __name__=='__main__':
    main(sys.argv[1])
