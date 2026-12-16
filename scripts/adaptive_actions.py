"""Bounded action-space screen, evidence-based promotion, and independent seeds."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON=sys.executable


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def rank(score):
    keys=('success_rate','mean_max_x','mean_raw_return')
    if not all(math.isfinite(float(score[k])) for k in keys):
        raise ValueError('Non-finite development score')
    if not 0<=score['success_rate']<=1 or score['episode_count']!=15:
        raise ValueError('Invalid development evaluation protocol')
    return tuple(score[k] for k in keys)


def select_candidate(scores, reference):
    eligible={name:s for name,s in scores.items() if
              rank(s)[0]>reference['success_rate'] or
              (s['mean_max_x']>=reference['mean_max_x']+128 and
               s['mean_raw_return']>=reference['mean_raw_return'])}
    return max(eligible,key=lambda n:rank(eligible[n])) if eligible else None


class Campaign:
    def __init__(self,path):
        self.path=path.resolve();self.contract=json.loads((path/'contract.json').read_text())
        self.lock=(path/'controller.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.source=path/'source'
        if not self.source.exists():
            self.source.mkdir();shutil.copytree(ROOT/'src',self.source/'src')
            for name in self.contract['candidates']:
                shutil.copy(ROOT/'configs'/('action_'+name+'.json'),self.source/(name+'.json'))
            shutil.copy(Path(__file__),self.source/'controller_snapshot.py')
            manifest={str(p.relative_to(self.source)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in self.source.rglob('*') if p.is_file()}
            write(self.source/'manifest.json',manifest)
        manifest=json.loads((self.source/'manifest.json').read_text())
        if any(hashlib.sha256((self.source/k).read_bytes()).hexdigest()!=v for k,v in manifest.items()):
            raise RuntimeError('Frozen campaign source/configuration changed')
        self.state_path=path/'status.json'
        self.state=json.loads(self.state_path.read_text()) if self.state_path.exists() else {'phases':[],'scores':{}}
        old_pid=self.state.get('child_pid')
        if old_pid:
            command_path=Path('/proc')/str(old_pid)/'cmdline'
            if command_path.exists() and str(self.path).encode() in command_path.read_bytes():
                raise RuntimeError('Existing campaign child is still alive; do not duplicate training')
        self.state.update(supervisor_pid=os.getpid(),status='running',gpu=self.contract['gpu'],source=str(self.source))
        self.child=None;self.stop=False;self.stop_reason=None
        self.attempts={}
        history=path/'events.jsonl'
        if history.exists():
            for line in history.open():
                event=json.loads(line)
                if event.get('type')=='launch':
                    key=event['phase'];self.attempts[key]=self.attempts.get(key,0)+1
        signal.signal(signal.SIGTERM,self.signal_stop);signal.signal(signal.SIGINT,self.signal_stop)
        self.save()

    def signal_stop(self,sig,frame):
        self.stop=True;self.stop_reason='user_signal'
        if self.child and self.child.poll() is None:self.child.terminate()

    def save(self):
        self.state['heartbeat_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        write(self.state_path,self.state)

    def event(self,kind,**value):
        value=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),type=kind,**value)
        with (self.path/'events.jsonl').open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
        print(json.dumps(value,ensure_ascii=False),flush=True)

    def check_budget(self):
        if self.stop:raise RuntimeError(self.stop_reason)
        if time.time()>=self.contract['deadline_unix']:raise RuntimeError('global_24h_budget_exhausted')
        if shutil.disk_usage(self.path).free < self.contract['min_free_disk_gib']*1024**3:
            raise RuntimeError('insufficient_free_disk_for_safe_checkpoint')

    def phase(self,name,seed,target):
        key='%s_seed%d_%d'%(name,seed,target)
        for saved in self.state['phases']:
            if saved['phase']==key:return saved
        self.check_budget()
        run=self.path/name/('seed%d'%seed);run.mkdir(parents=True,exist_ok=True)
        done=run/'completion.json'
        # Recover a completed phase after the supervisor exits between receipts.
        if done.exists():
            status=json.loads(done.read_text())
            if status['reason']=='budget' and status['step']>=target:
                return self.record_phase(key,name,seed,target,run,status)
        while self.attempts.get(key,0)<=self.contract['max_process_retries']:
            self.check_budget()
            command=[PYTHON,'-u','-m','src.train','--config',str(self.source/(name+'.json')),
                     '--run-dir',str(run),'--seed',str(seed),'--total-steps',str(target)]
            if (run/'latest.pt').exists():command+=['--resume',str(run/'latest.pt')]
            elif (run/'config.json').exists():raise RuntimeError('No recoverable checkpoint: '+str(run))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=self.contract['gpu'],PYTHONDONTWRITEBYTECODE='1',
                     OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            with (run/'console.log').open('a') as log:
                proc=subprocess.Popen(command,cwd=str(self.source),env=env,stdout=log,stderr=subprocess.STDOUT)
                self.child=proc;self.attempts[key]=self.attempts.get(key,0)+1
                self.state.pop('progress',None)
                self.state.update(active_phase=key,child_pid=proc.pid,command=command,phase='initializing_or_restoring')
                self.event('launch',phase=key,pid=proc.pid,command=command,attempt=self.attempts[key])
                previous=None;last_activity=time.time();terminate_time=None
                while proc.poll() is None:
                    progress=run/'progress.json'
                    if progress.exists():
                        value=json.loads(progress.read_text())
                        if value.get('pid')==proc.pid:
                            self.state['progress']=value;self.state['phase']='online_training'
                    # Events include evaluation/checkpoints as well as gradient updates.
                    events=run/'events.jsonl'
                    activity=events.stat().st_mtime_ns if events.exists() else None
                    if activity!=previous:previous=activity;last_activity=time.time()
                    if time.time()>=self.contract['deadline_unix']:
                        self.stop=True;self.stop_reason='global_24h_budget_exhausted'
                    if shutil.disk_usage(self.path).free<self.contract['emergency_free_disk_gib']*1024**3:
                        self.stop=True;self.stop_reason='low_disk_space'
                    if time.time()-last_activity>self.contract['max_stall_seconds']:
                        self.stop=True;self.stop_reason='no_new_training_or_evaluation_events'
                    if self.stop and terminate_time is None:
                        proc.terminate();terminate_time=time.time();self.event('graceful_stop',reason=self.stop_reason,pid=proc.pid)
                    if terminate_time and time.time()-terminate_time>180:
                        proc.kill();self.event('forced_stop_own_child',pid=proc.pid,reason=self.stop_reason)
                    self.save();time.sleep(20)
                self.event('process_exit',phase=key,returncode=proc.returncode)
                self.child=None
            if self.stop:raise RuntimeError(self.stop_reason)
            if proc.returncode==0:
                status=json.loads(done.read_text())
                if status['reason']!='budget':raise RuntimeError('Training stopped: '+status['reason'])
                return self.record_phase(key,name,seed,target,run,status)
            self.event('retry_pending',phase=key,remaining=self.contract['max_process_retries']+1-self.attempts[key])
        raise RuntimeError('Retry allowance exhausted: '+key)

    def record_phase(self,key,name,seed,target,run,status):
        if status['step']<target:raise ValueError('Incomplete phase')
        endpoint=run/('budget_development_%09d.json'%status['step'])
        result=json.loads(endpoint.read_text());rank(result)
        if result['step']!=status['step']:raise ValueError('Endpoint mismatch')
        record=dict(phase=key,candidate=name,seed=seed,target_steps=target,completion=status,
                    development=result,development_file=str(endpoint),run_dir=str(run))
        self.state['phases'].append(record)
        write(self.path/(key+'_receipt.json'),record)
        self.save();self.event('phase_complete',phase=key,step=status['step'],success_rate=result['success_rate'],mean_max_x=result['mean_max_x'])
        return record

    def run(self):
        try:
            for name in self.contract['candidates']:
                result=self.phase(name,0,self.contract['screening_steps'])
                self.state['scores'][name]=result['development'];self.save()
            winner=select_candidate(self.state['scores'],self.contract['baseline_development'])
            self.state['selected_candidate']=winner;self.save()
            self.event('selection',candidate=winner,scores=self.state['scores'],
                       interpretation='Exploratory promotion on development seeds; no final evaluation used')
            if winner is None:
                self.state.update(status='completed_screen_no_promotion',next_action='Review failure trajectories before a different mechanism')
            else:
                for seed in self.contract['train_seeds']:
                    self.phase(winner,seed,self.contract['promoted_steps'])
                self.state.update(status='completed_bounded_campaign',next_action='Aggregate independent seeds and final evaluations; do not infer success from completion')
        except Exception as error:
            self.state.update(status='needs_attention',error=str(error));self.event('stopped',reason=str(error))
            # Never leave an untracked owned child after an exception in monitoring.
            if self.child and self.child.poll() is None:
                self.child.terminate()
                try:self.child.wait(timeout=180)
                except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
        finally:
            self.state.pop('child_pid',None);self.save()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',required=True)
    Campaign(Path(p.parse_args().campaign).resolve()).run()
