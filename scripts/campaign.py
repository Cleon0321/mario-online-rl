"""Sequential three-seed supervisor. Only owns children launched by this process."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path(sys.executable)

def write(path,data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)+'\n'); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--gpu',default='0')
    p.add_argument('--source', help='Existing frozen source directory; default is runs/baseline/source')
    p.add_argument('--resume-migration', help='Audited checkpoint/source migration manifest')
    args=p.parse_args()
    campaign=ROOT/'runs'/'baseline'; campaign.mkdir(exist_ok=True,parents=True)
    lock=(campaign/'supervisor.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stopped=[False]; child=[None]
    def stop(sig,frame):
        stopped[0]=True
        if child[0] is not None and child[0].poll() is None: child[0].terminate()
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    state=dict(supervisor_pid=os.getpid(),gpu=args.gpu,seeds=[0,1,2],
               per_seed_decision_budget=1000000,status='running',runs=[])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    source=Path(args.source).resolve() if args.source else campaign/'source'
    if args.source and not all((source/p).is_file() for p in ('src/train.py','baseline.json')):
        raise ValueError('Explicit source must contain src/train.py and baseline.json')
    migration=Path(args.resume_migration).resolve() if args.resume_migration else None
    if migration is not None and not migration.is_file():
        raise ValueError('Migration manifest does not exist')
    if not source.exists():
        source.mkdir(); shutil.copytree(ROOT/'src',source/'src')
        shutil.copy(ROOT/'configs'/'baseline.json',source/'baseline.json')
    state['frozen_source']=str(source)
    write(campaign/'status.json',state)
    for seed in state['seeds']:
        if stopped[0]: break
        run=campaign/('seed%d'%seed); run.mkdir(exist_ok=True)
        if (run/'completion.json').exists() and json.loads((run/'completion.json').read_text())['reason']=='budget':
            state['runs'].append(dict(seed=seed,status='already_complete')); continue
        outcome=None
        for attempt in range(3):
            command=[str(PYTHON),'-u','-m','src.train','--config',str(source/'baseline.json'),
                     '--run-dir',str(run),'--seed',str(seed)]
            if (run/'latest.pt').exists():
                command+=['--resume',str(run/'latest.pt')]
                if migration is not None: command+=['--resume-migration',str(migration)]
            elif (run/'config.json').exists():
                outcome='failed_before_recoverable_checkpoint'; break
            with (run/'console.log').open('a') as log:
                proc=subprocess.Popen(command,cwd=str(source),env=env,stdout=log,stderr=subprocess.STDOUT)
                child[0]=proc
                state.pop('progress',None)
                state.update(phase='initializing_or_restoring')
                state.update(active_seed=seed,child_pid=proc.pid,attempt=attempt,command=command)
                write(campaign/'status.json',state)
                while proc.poll() is None:
                    state['heartbeat_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
                    if (run/'progress.json').exists():
                        progress=json.loads((run/'progress.json').read_text())
                        if progress.get('pid')==proc.pid:
                            state['progress']=progress
                            state['phase']='online_training'
                    write(campaign/'status.json',state); time.sleep(20)
                if proc.returncode==0:
                    outcome=json.loads((run/'completion.json').read_text())['reason']; break
                if stopped[0]: outcome='interrupted'; break
                outcome='failed_exit_%s'%proc.returncode
        state['runs'].append(dict(seed=seed,status=outcome))
        write(campaign/'status.json',state)
        if outcome!='budget': break
    state['status']='complete' if len(state['runs'])==3 and all(r['status'] in ('budget','already_complete') for r in state['runs']) else 'needs_attention'
    write(campaign/'status.json',state)

if __name__=='__main__':main()
