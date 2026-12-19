"""Independent online PPO. Final evaluation runs in a separate CPU process."""
from contextlib import closing
from pathlib import Path
import gzip
import json
import os
import shutil
import sys
import time
import numpy as np
import torch
from .r4 import progress,read,write,panel,digest
from .r4_env import WorldVector
from .r4_eval import Evaluator
from .r4_train import checkpoint,fingerprint
from .r4_results import require
from .r5_train import save,load,counts,evaluate
from .r5_env import Credit
from .r5b import rank
from .r5b_ppo import policy,LoggedWorld
from .r5b_train import train_batch
from .r6 import RUNS,config,schedule,verify_training,checked_panel

class Accounting(Credit):
    held=released=0
    def update(self,*args):
        delta=super().update(*args)
        self.held+=max(0,-delta)
        self.released+=max(0,delta)
        return delta

class R6World(LoggedWorld):
    def reset(self,*args,**kwargs):
        # A single final panel can contain 1,980 videos. Check before each new recording.
        if not self.training:
            while shutil.disk_usage(RUNS).free<7*2**30:
                time.sleep(60)
        obs=super().reset(*args,**kwargs)
        self.credit=Accounting()
        return obs

    def step(self,action):
        result=super().step(action)
        row=result[-1][-1]
        if row:
            row.update(held=self.credit.held,released=self.credit.released)
            if (row['end_reason']=='transition_review' and row['level_changes'] and
                row['level_changes'][-1][2]=='4-2' and row['level_changes'][-1][3] in ('5-1','6-1','7-1','8-1')):
                row['end_reason']='warp'
        return result

def space(path,state):
    phase=state['phase']
    while shutil.disk_usage(path).free<7*2**30:
        progress(path,state,phase='等待磁盘空间')
        time.sleep(60)
    state['phase']=phase

def run(path,plan,job,device='cuda'):
    cuda=device=='cuda'
    c=config(plan,job)
    job=c["job"]
    require(read(path/'config.json',c)==c,'配置已变更')
    write(path/'config.json',c)
    b=c['base']
    rounds=c['evaluation']['dev_rollouts']
    logs=path/'logs'
    logs.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with closing(WorldVector(c,R6World)) as vec, closing(Evaluator(c,job,R6World,policy)) as evaluator:
        torch.manual_seed(c['training_seed'])
        net=policy(job,b).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=b['lr_linear'][0],eps=b['adam_eps'])
        initial=fingerprint(net)
        if (path/'run.json').exists():
            require(read(path/'run.json')['initial']==initial,'初始化不同，停止恢复')
        else:
            write(path/'run.json',dict(seed=c['training_seed'],job=job,initial=initial,device=device,
                 gpu=os.getenv('CUDA_VISIBLE_DEVICES'),torch=str(torch.__version__),python=sys.version,numpy=np.__version__))
        state=dict(step=0,budget=b['total_steps'],rollout=0,updates=0,frames=0,episodes=0,dev=[],
                   train_seconds=0.,eval_seconds_total=0.,counts={},restarts=0,mx=0,
                   mastery=dict.fromkeys(c['train_levels'],0.),levels={},completed={},wins={},first={},
                   ema_entropy=2.,tasks=[],switch_cuts=0)
        if (path/'resume.pt').exists():
            state=load(path,net,opt,cuda)
        state['gpu']=os.getenv('R6_GPU','cpu')
        progress(path,state,phase='准备训练')
        for i in range(state['rollout']+1,b['rollouts']+1):
            if shutil.disk_usage(path).free<7*2**30 and state.get('saved')!=i-1:
                state['saved']=i-1
                save(path,net,opt,state,cuda)
            space(path,state)
            t=time.monotonic()
            rows,stats=train_batch(net,opt,vec,c,state,i,device,task_schedule=schedule)
            water=state.setdefault('water',dict(held=0,released=0,unpaid=0))
            for r in rows.values():
                if r['task']=='2-2':
                    for key in water:
                        water[key]+=r[key]
            stats.update(quota=state['quota'],water=water)
            tmp=logs/'pending.gz'
            with gzip.open(tmp,'wt',compresslevel=2) as f:
                for row in rows.values():
                    f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            tmp.replace(logs/('%05d.gz'%i))
            elapsed=time.monotonic()-t
            state['train_seconds']+=elapsed
            state['sps']=round(state['step']/state['train_seconds'],2)
            write(logs/('%05d.json'%i),dict(stats,seconds=elapsed))
            progress(path,state,phase='训练')
            if i in rounds:
                ck=checkpoint(net,path,i)
                report=evaluate(evaluator,path,state,'dev-%04d'%i,ck,False)
                checked_panel(path,c,'dev-%04d'%i,ck,False)
                key=rank(report,i)
                if not state['dev'] or key>tuple(state['best_key']):
                    state.update(best_rollout=i,best_key=key,chosen=ck)
                wins=report['counts']['argmax']
                state['dev'].append(dict(rollout=i,wins=wins,counts=counts([r for r in report['episodes'] if r['task']=='1-3'])))
                state['latest']=ck
                print(job['id'],i,'dev',wins,state['sps'],flush=True)
            if i%16==0 or i==1 or i in rounds:
                state['saved']=i
                save(path,net,opt,state,cuda)
                progress(path,state,phase='训练')
        lock=verify_training(path,c)
        require(lock['best']==state['chosen'] and lock['last']==state['latest'],'选模不符')
        write(path/'locked.json',lock)
        progress(path,state,phase='等待全组冻结')

def final(path,plan,j):
    torch.set_num_threads(1)
    c=config(plan,j)
    lock=read(path.parent/'locked.json')[j['id']]
    require(lock==read(path/'locked.json'),'冻结记录不符')
    e=c['evaluation']
    e['workers_per_job']=e['final_workers_per_job']
    state=read(path/'progress.json')
    summaries={}
    with closing(Evaluator(c,c['job'],R6World,policy)) as evaluator:
        for label,ck in lock.items():
            if label=='matched' and len(c['train_levels'])==16:
                summaries[label]={'source':'last','primary':summaries['last']['primary']}
                continue
            if label=='matched':
                e['final_tasks']=e['test_levels']
            space(path,state)
            require(digest(path/ck['file'])==ck['sha256'],'权重发生变化')
            if not (path/label/'results.json').exists():
                evaluate(evaluator,path,state,label,ck,True)
            r=checked_panel(path,c,label,ck,True)
            scores={m:sum(x[t] for t in e['primary_levels'])/(len(panel(c,True))*len(e['primary_levels']))
                    for m,x in r['counts'].items()}
            summaries[label]=dict(primary=scores,counts=r['counts'],episodes=len(r['episodes']))
            state['results']=summaries
    progress(path,state,phase='已验收')
    write(path/'completion.json',dict(locked=lock,results=summaries,finished=time.time()))

if __name__=='__main__':
    path=Path(sys.argv[1])
    plan=read(path.parent/'plan.json')
    j=next(j for j in plan['jobs'] if j['id']==path.name)
    (run if sys.argv[2]=='train' else final)(path,plan,j)
