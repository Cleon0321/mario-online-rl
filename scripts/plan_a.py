"""Single GPU FIFO. One clean training process per cell. Times are Unix seconds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.live import RUNS,ROOT,atomic,dump,clock
from src.plan_a import configs,verify
from src.plan_a_report import publish

OUT=RUNS/'exp_plan_a'


def run(deadline):
    cells=dict(configs(deadline))
    checks={k:verify(c) for k,c in cells.items()}
    if deadline<=time.time()+90:
        raise ValueError('deadline already reached')
    if any((RUNS/('exp_'+c['tag']+'_seed0')).exists() for c in cells.values()):
        raise FileExistsError('refusing to reuse a run')
    OUT.mkdir(parents=True)
    shutil.copy2(__file__,OUT/'launcher.py')
    shutil.copy2(ROOT/'src/plan_a_report.py',OUT/'report.py')
    manifest=dict(start=time.time(),deadline=deadline,utc=clock(deadline),pid=os.getpid(),
                  device=os.getenv('CUDA_VISIBLE_DEVICES'),checks=checks,configs=cells)
    atomic(OUT/'manifest.json',dump(manifest))
    states={}
    for name,cfg in cells.items():
        atomic(OUT/(name+'.json'),dump(cfg))
        states[name]=dict(name='exp_'+cfg['tag']+'_seed0',status='排队中')
    def update(done=False):
        atomic(OUT/'queue.json',dump(states))
        try:
            publish(OUT,manifest,states,done)
        except Exception:
            traceback.print_exc()
    update()
    for name,state in states.items():
        if time.time()>=cells[name]['stop_at']:
            state.update(status='未启动 · 预算截止')
            continue
        print(clock(time.time()),'launch',name,flush=True)
        with (OUT/(name+'.log')).open('x') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m','src.train_ppo',str(OUT/(name+'.json'))],
                                  stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
            state.update(status='运行中',started=time.time(),pid=proc.pid)
            try:
                while proc.poll() is None:
                    update()
                    left=deadline-time.time()
                    if left<=0:
                        break
                    try:
                        proc.wait(timeout=min(6,left))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    # Only this supervisor's isolated child process group.
                    try:
                        os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
        end=RUNS/state['name']/'completion.json'
        result=json.loads(end.read_text()) if end.exists() else {}
        status=result.get('status','预算截止' if time.time()>=deadline else '异常')
        if status=='已完成':
            if (proc.returncode or result['step']!=cells[name]['total_steps']
                or result['updates']!=checks[name]['updates'] or len(result['evaluations'])!=12
                or sum(e['n'] for e in result['evaluations'])!=240):
                status='结果不完整'
        state.update(status=status,finished=time.time(),exit_code=proc.returncode)
        print(clock(time.time()),name,status,proc.returncode,flush=True)
        update()
    update(done=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--deadline',type=int,required=True)
    run(parser.parse_args().deadline)
