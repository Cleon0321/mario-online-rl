"""Expand a live formal course queue, retaining workers from earlier handoffs."""
import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

from scripts.course_run import (RUNS, STATE, ORDER, detach, folder, lock, read, resources,
                                status, verify, wave, write, query)
from scripts.course_switch import Adopted, args, find_manager

EXTRA = ['0','3','4','6']
MARK = RUNS/'expansion.json'

def supervisor():
    found=[]
    first=find_manager()
    if first:
        found.append(first)
    for p in Path('/proc').glob('[0-9]*'):
        try:
            pid=int(p.name)
            if os.getsid(pid)!=pid or args(pid)!=['-u','-B','-m','scripts.course_switch']:
                continue
            if any(fd.samefile(RUNS/'manager.lock') for fd in (p/'fd').iterdir() if fd.exists()):
                found.append(pid)
        except (OSError,UnicodeError):
            continue
    if len(found)!=1:
        raise RuntimeError('无法唯一确认本批旧调度，未操作任何训练')
    return found[0]

def new_cards():
    # New jobs may only enter the nominated empty cards. A previous R5 job
    # must not be treated as free capacity at this handoff.
    available,_=resources(EXTRA,{})
    occupied={u for u,p in query('compute-apps','gpu_uuid,pid')}
    return [i for i,u in available.items() if u not in occupied]

def pending(state):
    if state.get('mode')!='formal':
        raise RuntimeError('当前不在正式阶段，保留原队列')
    return [k for k in ORDER if k not in state['cards'] and not folder(k).exists()]

class Finished:
    def poll(self):
        # No longer a live process. wave() will audit all its evidence.
        return 0

def inventory(pid,state):
    # Some learners have already been reparented. Their original worker PIDs
    # are in the launch journal. Emulator children share argv, so do not use
    # a substring search, process name, or the current PPID as sole evidence.
    journal=(RUNS/'manager.log').read_text(errors='replace')
    launches={k:(g,int(p)) for k,g,p in re.findall(r'^formal ([A-R]) GPU ([0-7]) PID (\d+)$',journal,re.M)}
    direct=set(map(int,Path('/proc/%d/task/%d/children'%(pid,pid)).read_text().split()))
    live={}
    todo=pending(state)
    for key in ORDER:
        path=folder(key)
        if key in todo:
            if key in launches:
                raise RuntimeError('任务状态正在变化 '+key)
            continue
        if (path/'verified.json').exists():
            continue
        if key not in state['cards'] or key not in launches:
            raise RuntimeError('无法核对已有组 '+key)
        card,worker=launches[key]
        if card!=state['cards'][key]:
            raise RuntimeError('GPU 记录不一致 '+key)
        progress=read(path/'progress.json',{})
        if progress.get('pid',worker)!=worker:
            raise RuntimeError('进程记录不一致 '+key)
        try:
            process=Adopted(worker)
        except ProcessLookupError:
            process=Finished()
        else:
            if args(worker)!=['-u','-B','-m','src.course_worker',key,'formal']:
                raise RuntimeError('训练进程正在切换 '+key)
            direct.discard(worker)
        live[key]=(process,card,RUNS/('formal-'+key+'.log'))
    if direct:
        raise RuntimeError('调度有未登记子进程，稍后重试')
    return live,todo

def take_over(handle,selected):
    pid=supervisor()
    old=Adopted(pid)
    # Only pause the validated controller, never its process group or learners.
    if supervisor()!=pid:
        raise RuntimeError('调度变化')
    signal.pidfd_send_signal(old.fd,signal.SIGSTOP)
    try:
        for _ in range(100):
            if Path('/proc/%d/stat'%pid).read_text().split(') ')[1][0]=='T':
                break
            time.sleep(.01)
        else:
            raise RuntimeError('调度繁忙')
        state=read(STATE)
        live,todo=inventory(pid,state)
        if not todo:
            return None
        print('保留',[(k,v[1]) for k,v in live.items()],'待分配',todo,'新卡',selected,flush=True)
        signal.pidfd_send_signal(old.fd,signal.SIGTERM)
    finally:
        try:
            signal.pidfd_send_signal(old.fd,signal.SIGCONT)
        except ProcessLookupError:
            pass
    if not old.wait.poll(5000):
        raise RuntimeError('原调度未退出')
    os.replace(handle.name,RUNS/'manager.lock')
    return live

def run():
    with (RUNS/'expand.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if lock() is not None:
            raise RuntimeError('原队列已停止')
        for k in ORDER:
            path=folder(k)
            if (path/'verified.json').exists() and read(path/'verified.json')!=verify(path,k):
                raise RuntimeError('验收记录异常 '+k)
        selected=new_cards()
        if not selected:
            raise RuntimeError('当前无空闲候选卡，保留原调度')
        with (RUNS/('expand-%d.lock'%os.getpid())).open('x') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            live=take_over(handle,selected)
            if live is None:
                return
            requested=sorted(set(selected+['1','7']))
            state=dict(requested=requested,expanded=selected)
            write(MARK,dict(pid=os.getpid(),cards=selected))
            try:
                wave(False,requested,state,handle,live)
                state['note']='全部 18 组已验收'
            except Exception as error:
                state['note']='异常 '+str(error)[:240]
                raise
            finally:
                write(STATE,state)

def main():
    state=read(STATE,{})
    todo=pending(state)
    if not todo or state.get('expanded'):
        print('无待启动任务或本轮已扩容，跳过重复操作。')
        status()
        return
    if lock() is not None:
        raise SystemExit('无运行中的调度，未重新训练任何组。请查看 status')
    supervisor()
    print('尚未启动',','.join(todo),'· 当前可加卡',new_cards())
    child=detach(['scripts.course_expand','run'],'manager.log')
    for _ in range(120):
        time.sleep(.5)
        state=read(STATE,{})
        if state.get('expanded') and '运行' in state.get('note',''):
            print('已扩容',state['expanded'],'· 新任务分配',{k:state['cards'][k] for k in todo if k in state['cards']})
            status()
            return
        if child.poll() is not None:
            if child.returncode:
                raise SystemExit((RUNS/'manager.log').read_text(errors='replace')[-1200:])
            break
    status()

if __name__=='__main__':
    if sys.argv[1:]==['run']:
        run()
    else:
        main()
