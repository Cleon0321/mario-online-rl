"""Local R6 supervisor. Each slot owns one independent training process."""
import fcntl
import os
import shutil
import subprocess as sp
import sys
import time
import zipfile
from src.r4 import ROOT,read,write,digest
from src.r4_results import require
from src.r6 import RUNS,SPEC,config,verify_training

def gpus():
    out=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu',
                         '--format=csv,noheader,nounits'],text=True)
    cards={}
    for line in out.splitlines():
        i,uuid,name,free,busy=map(str.strip,line.split(','))
        require('A100' in name and int(free)>65000 and int(busy)<25,'GPU 负载变化 '+line)
        cards[i]=uuid
    require(len(set(cards.values()))==8,'需要 8 张 GPU')
    return cards

def launch(root,p,phase,cards):
    pool={}
    failed=[]
    for j in sorted(p['jobs'],key=lambda j:j['slot']):
        path=root/j['id']
        path.mkdir(exist_ok=True)
        if read(path/(phase+'.exit.json'))==0:
            continue
        gpu=str(j['gpu'])
        env=dict(os.environ,R6_GPU=gpu,CUDA_VISIBLE_DEVICES=cards[gpu] if phase=='train' else '')
        with open(path/(phase+'.log'),'a') as log:
            proc=sp.Popen([sys.executable,'-u','-m','src.r6_train',str(path),phase],env=env,
                          stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT)
        pool[path]=proc
        write(path/(phase+'.exit.json'),None)
        write(path/(phase+'.pid.json'),proc.pid)
        print(phase,path.name,proc.pid,gpu)
        time.sleep(.16)
    while pool:
        for path,proc in list(pool.items()):
            code=proc.poll()
            if code is None:
                continue
            write(path/(phase+'.exit.json'),code)
            if code!=0:
                failed.append(path.name)
            print(phase,path.name,'exit',code)
            del pool[path]
        if pool:
            time.sleep(2)
    require(not failed,phase+' 异常退出 '+str(failed))

def supervise(root,p):
    lock=open(RUNS/'manager.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(root/'manager.json',dict(pid=os.getpid(),started=time.time()))
    cards=read(root/'cards.json')
    if not (root/'locked.json').exists():
        require(cards==gpus(),'设备映射改变')
        launch(root,p,'train',cards)
        initial=set()
        frozen={}
        for j in p['jobs']:
            path=root/j['id']
            initial.add(read(path/'run.json')['initial'])
            frozen[j['id']]=verify_training(path,config(p,j))
            require(frozen[j['id']]==read(path/'locked.json'),'冻结校验失败')
        require(len(initial)==1,'初始权重不一致')
        write(root/'locked.json',frozen)
    launch(root,p,'final',cards)
    complete={j['id']:read(root/j['id']/'completion.json') for j in p['jobs']}
    require(all(complete.values()),'终测未完成')
    n=sum(sum(x.get('episodes',0) for x in row['results'].values()) for row in complete.values())
    if p['status']=='formal':
        require(n+p['totals']['dev_episodes']==p['totals']['all_episodes'],'局数不符')
    write(root/'complete.json',dict(finished=time.time(),final_episodes=n,groups=complete))
    print('完成',n)

def status(root):
    p=read(root/'plan.json')
    for j in p['jobs']:
        path=root/j['id']
        s=read(path/'progress.json',{})
        fail=read(path/'train.exit.json') or read(path/'final.exit.json')
        print(j['gpu'],j['id'],s.get('phase','初始化') if not fail else '异常 '+str(fail),
              s.get('step',0),s.get('updates',0),'更新',s.get('sps','-'),'步/秒',
              len(s.get('dev',[])),'轮开发')

def main(args):
    cmd=args[0] if args else 'status'
    root=RUNS/('smoke' if 'smoke' in args else 'formal')
    if cmd=='manager':
        return supervise(root,read(root/'plan.json'))
    if cmd=='status':
        return status(root)
    if cmd=='serve':
        from .r6_web import serve
        return serve()
    RUNS.mkdir(exist_ok=True)
    if cmd=='web':
        return sp.check_call(['tmux','new-session','-d','-s','mario-r6-web','bash r6.sh serve >> runs/r6/web.log 2>&1'])
    require(cmd in ('smoke','start','resume'),'使用 smoke/start/status/resume/web')
    p=read(SPEC)
    if root.name=='smoke':
        p['status']='smoke'
    if cmd=='resume':
        require(read(root/'plan.json')==p and not (root/'complete.json').exists(),'配置不符或已完成')
    else:
        if cmd=='start':
            require(read(RUNS/'smoke/complete.json'),'须先通过全机短测')
            require(shutil.disk_usage(RUNS).free>50*2**30,'磁盘余量不足')
        cards=gpus()
        root.mkdir()
        with zipfile.ZipFile(root/'source.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted((ROOT/'src').glob('*.py'))+[ROOT/'r6.sh',ROOT/'scripts/run_r6.py',SPEC]:
                z.write(f,f.relative_to(ROOT))
        write(root/'source.json',dict(sha256=digest(root/'source.zip'),python=sys.executable))
        write(root/'plan.json',p)
        write(root/'cards.json',cards)
    sp.check_call(['tmux','new-session','-d','-s','mario-r6-'+root.name,
                   'bash r6.sh manager '+root.name+' >> runs/r6/'+root.name+'/manager.log 2>&1'])
    print(root)

if __name__=='__main__':
    main(sys.argv[1:])
