"""Hand off an existing course queue without interrupting any learner."""
import fcntl, os, select, signal, sys, time, traceback
from pathlib import Path
from scripts.course_run import (ROOT,RUNS,STATE,NAMES,SMOKE,lock,resources,detach,read,
                                write,folder,verify,wave,status)

def args(pid):
    p=Path('/proc')/str(pid)
    if p.stat().st_uid!=os.getuid() or (p/'cwd').resolve()!=ROOT:
        return []
    return (p/'cmdline').read_bytes().decode().strip('\0').split('\0')[1:]

def find_manager():
    for entry in Path('/proc').glob('[0-9]*'):
        pid=int(entry.name)
        try:
            if os.getsid(pid)!=pid:
                continue
            a=args(pid)
            if a[:5]==['-u','-B','-m','scripts.course_run','manager'] and len(a)==7 and a[5] in ('start','resume','smoke') and a[6].isdigit():
                if (entry/'fd'/a[6]).samefile(RUNS/'manager.lock'):
                    return pid
        except (OSError,UnicodeError):
            continue
    return None

class Adopted:
    def __init__(self,pid):
        self.pid=pid
        self.fd=os.pidfd_open(pid)
        self.wait=select.poll()
        self.wait.register(self.fd,select.POLLIN)
    def poll(self):
        if not self.wait.poll(0):
            return None
        os.close(self.fd)
        # Not our child. The full independent evidence check in wave() is mandatory.
        return 0

def handoff(pid,handle):
    old=Adopted(pid)
    proc=Path('/proc')/str(pid)
    if find_manager()!=pid:
        raise RuntimeError('旧调度已变化，请重试')
    for _ in range(80):
        if (proc/'stat').read_text().split(') ')[1][0]=='S':
            break
        time.sleep(.1)
    else:
        raise RuntimeError('调度忙，请稍后重试')
    # Pause only the matched supervisor while checking all direct children. The
    # learners have separate PIDs and their stdout/stderr go to their own logs.
    signal.pidfd_send_signal(old.fd,signal.SIGSTOP)
    try:
        for _ in range(100):
            if (proc/'stat').read_text().split(') ')[1][0]=='T':
                break
            time.sleep(.01)
        else:
            raise RuntimeError('旧调度未暂停')
        state=read(STATE)
        mode=state['mode']
        if mode not in ('smoke','formal'):
            raise RuntimeError('无法确认原阶段')
        adopted={}
        children=(proc/'task'/str(pid)/'children').read_text().split()
        for child in children:
            a=args(child)
            if len(a)!=6 or a[:4]!=['-u','-B','-m','src.course_worker'] or a[5]!=mode:
                raise RuntimeError('调度正在切换任务，保留原调度，请重试')
            k=a[4]
            if k not in NAMES or k in adopted or k not in state['cards']:
                raise RuntimeError('任务列表未稳定，保留原调度，请重试')
            adopted[k]=(Adopted(int(child)),state['cards'][k],RUNS/(mode+'-'+k+'.log'))
        if not adopted and not children and state.get('note','').startswith('异常'):
            raise RuntimeError('旧调度异常，请先查看日志')
        print('接管',mode,{k:(v[0].pid,v[1]) for k,v in adopted.items()},flush=True)
        signal.pidfd_send_signal(old.fd,signal.SIGTERM)
    finally:
        try:
            signal.pidfd_send_signal(old.fd,signal.SIGCONT)
        except ProcessLookupError:
            pass
    if not old.wait.poll(5000):
        raise RuntimeError('旧调度未退出')
    # The old flock is inherited by workers. Publish the already locked new
    # inode so resume/status still see a single running supervisor.
    os.replace(handle.name,RUNS/'manager.lock')
    return mode,adopted

def run():
    request=os.environ['COURSE_GPUS'].split(',')
    with (RUNS/'switch.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if lock() is not None:
            raise RuntimeError('调度刚退出，重新执行 switch 即可')
        pid=find_manager()
        if not pid:
            raise RuntimeError('未找到可安全接管的调度，保留原任务')
        path=RUNS/('handoff-%d.lock'%os.getpid())
        with path.open('x') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            mode,live=handoff(pid,handle)
            state={'requested':request}
            try:
                if mode=='smoke':
                    wave(True,request,state,handle,live)
                    live={}
                wave(False,request,state,handle,live)
                state['note']='全部 18 组已验收'
                write(STATE,state)
            except BaseException as exc:
                state['note']='异常 '+str(exc)[:200]
                write(STATE,state)
                raise

def switch():
    selected=os.environ.get('COURSE_GPUS','1,7')
    os.environ['COURSE_GPUS']=selected
    handle=lock()
    if handle is not None:
        handle.close()
        os.execv(sys.executable,[sys.executable,'-u','-B','-m','scripts.course_run','start'])
    state=read(STATE,{})
    if state.get('requested')==selected.split(','):
        print('已切换到',selected)
        status()
        return
    pid=find_manager()
    if pid is None:
        raise SystemExit('未找到原版调度，保留当前任务。请查看 status。')
    cards,msg=resources(selected.split(','),{})
    print('候选卡',selected,'当前可新增任务',list(cards),'旧队列进程将继续')
    child=detach(['scripts.course_switch'],'manager.log')
    for _ in range(80):
        time.sleep(.25)
        state=read(STATE,{})
        if state.get('requested')==selected.split(',') and '运行' in state.get('note',''):
            print('切换完成，新任务限制在',selected)
            status()
            return
        if child.poll() is not None:
            if child.returncode:
                raise SystemExit((RUNS/'manager.log').read_text()[-1000:])
            break
    status()

if __name__=='__main__':
    run()
