"""Detached course queue, restricted to nominated GPUs. No changes to prior work."""
import fcntl, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
from src.course import ROOT, RUNS, PORT, NAMES, ORDER, SMOKE, config, folder, read, write
from scripts.course_transfer import verify

STATE=RUNS/'manager.json'
PY=[sys.executable,'-u','-B','-m']

def lock():
    file=(RUNS/'manager.lock').open('a')
    try:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        return None
    return file

def snapshot():
    state=read(STATE,{})
    smoke=state.get('mode')=='smoke'
    rows=[]
    for k in (SMOKE if smoke else NAMES):
        p=folder(k,smoke)
        try:
            d=read(p/'progress.json',{})
        except ValueError:
            d={'note':'进度文件损坏，请查日志'}
        v=read(p/'verified.json',{})
        row=dict(id=k,name=NAMES[k],step=d.get('step',0),total=config(k,smoke)['total_steps'],
                 gpu=state.get('cards',{}).get(k,'—'),speed=round(d.get('speed',0),1),
                 flags=d.get('train_flags',0),note=d.get('note','排队中'),
                 seconds=round(time.time()-d.get('time',time.time())),eval=d.get('evaluation',{}),
                 metrics=d.get('metrics',''),ok=bool(v),last=v.get('last'),sample=v.get('last_sample'))
        if v:
            row['note']='已验收'
        elif k in state.get('failed',{}):
            row['note']='异常 '+state['failed'][k]
        rows.append(row)
    handle=lock()
    active=handle is None
    if handle:
        handle.close()
    return dict(state=state,active=active,rows=rows,free=round(shutil.disk_usage(ROOT).free/2**30,1))

def status():
    d=snapshot()
    print(d['state'].get('note','未启动'),'· 调度', '运行中' if d['active'] else '已退出','· 磁盘',d['free'],'GiB')
    for j in d['rows']:
        a=j['last'] or j['eval']
        print(j['id'],j['name'],'GPU',j['gpu'],j['step'],'/',j['total'],j['speed'],'步/秒',
              j['note'], ('%s %d/%d'%(a.get('label','末次'),a['wins'],a['n'])) if a else '')
    print('http://127.0.0.1:18778/course.html')

def query(kind,fields):
    return [list(map(str.strip,line.split(','))) for line in subprocess.check_output(
        ['nvidia-smi','--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],text=True,timeout=20
        ).splitlines() if line.strip()]

def resources(request,own):
    visible=os.getenv('CUDA_VISIBLE_DEVICES')
    gpus=query('gpu','index,uuid,name,memory.free,utilization.gpu')
    procs=query('compute-apps','gpu_uuid,pid')
    cards={}
    reasons=[]
    for i,uuid,name,free,busy in gpus:
        if i not in request or (visible is not None and not {i,uuid}.intersection(visible.split(','))):
            continue
        others=[]
        for u,pid in procs:
            if u!=uuid or pid in own:
                continue
            if not pid.isdigit():
                others.append('?')
                continue
            proc=Path('/proc')/pid
            try:
                ours=proc.stat().st_uid==os.getuid()
                cmd=(proc/'cmdline').read_bytes() if ours else b''
            except OSError:
                ours,cmd=False,b''
            if not (ours and (b'r5b_train' in cmd or b'r5_train' in cmd)):
                others.append(pid)
        if 'A100' not in name or int(free)<20000 or others or (i not in own.values() and int(busy)>30):
            reasons.append('GPU %s 占用 %s%% 其他计算进程 %s'%(i,busy,','.join(others) or '无'))
        else:
            cards[i]=uuid
    if not any(i in request and (visible is None or {i,u}.intersection(visible.split(','))) for i,u,*_ in gpus):
        raise RuntimeError('指定卡不可见')
    return cards,'，'.join(reasons)

def wave(smoke,request,state,handle,adopted=None):
    mode='smoke' if smoke else 'formal'
    state.update(mode=mode,cards={},failed={},note='短测' if smoke else '正式实验')
    write(STATE,state)
    live=dict(adopted or {})
    todo=[]
    for k in SMOKE if smoke else ORDER:
        p=folder(k,smoke)
        if k in live:
            state['cards'][k]=live[k][1]
        elif (p/'verified.json').exists():
            if read(p/'verified.json')!=verify(p,k,smoke):
                raise ValueError('已有验收记录不匹配 '+k)
            state['cards'][k]=read(p/'gpu.json','—')
        else:
            todo.append(k)
    while todo or live:
        for k,(child,card,logname) in list(live.items()):
            code=child.poll()
            if code is None:
                continue
            del live[k]
            p=folder(k,smoke)
            try:
                if code:
                    raise ValueError('exit %d'%code)
                report=verify(p,k,smoke)
                write(p/'verified.json',report)
                print(mode,k,report,flush=True)
            except Exception as e:
                state['failed'][k]=str(e)[:100]
                traceback.print_exc()
                print(logname,flush=True)
                if logname.is_file():
                    print(logname.read_text(errors='replace')[-1800:])
        msg=''
        if todo and len(live)<len(request)*3:
            cards,msg=resources(request,{str(p.pid):i for p,i,_ in live.values()})
            if shutil.disk_usage(ROOT).free<6*2**30:
                cards,msg={},'磁盘不足 6 GiB'
            for _ in range(len(todo)):
                load={i:sum(v[1]==i for v in live.values()) for i in cards}
                choices=[(v,i) for i,v in load.items() if v<3]
                if not choices:
                    break
                key=next((k for k in todo if k not in 'OPQR' or sum(x in 'OPQR' for x in live)<2),None)
                if not key:
                    break
                _,card=min(choices)
                todo.remove(key)
                p=folder(key,smoke)
                if p.exists():
                    p.rename(RUNS/('interrupted-%s-%d'%(key,time.time_ns())))
                logname=RUNS/(mode+'-'+key+'.log')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[card])
                with logname.open('a') as log:
                    child=subprocess.Popen(PY+['src.course_worker',key,mode],env=env,stdout=log,
                                           stderr=subprocess.STDOUT,pass_fds=(handle.fileno(),))
                state['cards'][key]=card
                live[key]=(child,card,logname)
                print(mode,key,'GPU',card,'PID',child.pid,flush=True)
        for k,(_,card,_) in live.items():
            p=folder(k,smoke)
            if p.exists() and not (p/'gpu.json').exists():
                write(p/'gpu.json',card)
        state['note']=('%s · 运行 %d · 待启动 %d · 异常 %d '%('短测' if smoke else '正式',len(live),len(todo),len(state['failed'])))+msg
        write(STATE,state)
        if live or todo:
            time.sleep(5 if live else 25)
    if state['failed']:
        raise RuntimeError(str(state['failed']))

def manager(action,fd):
    state={}
    with os.fdopen(fd,'a') as handle:
        try:
            request=os.environ.get('COURSE_GPUS','1,7').split(',')
            wave(True,request,state,handle)
            if action!='smoke':
                wave(False,request,state,handle)
            state['note']='短测通过' if action=='smoke' else '全部 18 组已验收'
            write(STATE,state)
        except BaseException as e:
            state['note']='异常 '+str(e)[:240]
            write(STATE,state)
            raise

def detach(args,log,**kwargs):
    with (RUNS/log).open('a') as out:
        return subprocess.Popen(PY+args,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                start_new_session=True,**kwargs)

def web():
    def healthy():
        try:
            with build_opener(ProxyHandler({})).open('http://127.0.0.1:%d/health'%PORT,timeout=1) as r:
                return r.read()==b'course-18'
        except OSError:
            return False
    if not healthy():
        detach(['scripts.course_web'],'web.log')
        for _ in range(30):
            time.sleep(.2)
            if healthy():
                return
        raise RuntimeError('网页未启动，查看 runs/web.log')

if __name__=='__main__':
    RUNS.mkdir(exist_ok=True)
    mode=sys.argv[1]
    if mode=='manager':
        manager(sys.argv[2],int(sys.argv[3]))
    elif mode=='switch':
        from scripts.course_switch import switch
        switch()
    elif mode=='status':
        status()
    elif mode=='web':
        web()
    elif mode in ('start','resume','smoke'):
        handle=lock()
        if handle is None:
            print('已有任务在运行，跳过重复启动')
            status()
            sys.exit(0)
        if shutil.disk_usage(ROOT).free<8*2**30 or shutil.disk_usage('/dev/shm').free<2**30:
            raise SystemExit('磁盘至少留 8 GiB，共享内存至少留 1 GiB')
        cards,msg=resources(os.getenv('COURSE_GPUS','1,7').split(','),{})
        print('当前低负载候选卡',list(cards),msg or '', '无合适卡时在后台等待')
        child=detach(['scripts.course_run','manager',mode,str(handle.fileno())],'manager.log',
                     pass_fds=(handle.fileno(),))
        handle.close()
        print('已提交后台 · PID',child.pid,'· 先短测，正式运行共 5,000 万决策步' if mode!='smoke' else '仅短测')
        time.sleep(1)
        if child.poll() not in (None,0):
            raise SystemExit((RUNS/'manager.log').read_text()[-1200:])
