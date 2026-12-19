"""R5B independent online job. Frozen panels are never supplied to the optimizer."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import gzip
import json
import os
import sys
import time
import numpy as np
import torch
from .ppo import gae,optimize
from .r4 import progress,read,write
from .r4_env import WorldVector
from .r4_eval import Evaluator
from .r4_train import checkpoint,collect,fingerprint
from .r5_train import save,load,counts,evaluate
from .r5b import config,require,rank,LEVELS,STRIDE
from .r5b_ppo import policy,normalize_by_level,entropy_coefficient,schedule,update_mastery,LoggedWorld

def train_batch(net,opt,vec,c,state,i,device,task_schedule=schedule):
    job,b=c['job'],c['base']
    tasks=task_schedule(c,state,i)
    if tasks!=vec.tasks:
        state['switch_cuts']+=vec.assign(tasks,i)
    state['tasks']=tasks
    obs,a,lp,rew,val,nv,term,cut,_,_,_,rows,levels,first,frames=collect(net,vec,b,device,None,state['step'])
    adv,ret=gae(rew,val,nv,term,cut,b['gamma'],b['gae_lambda'])
    lr0,lr1=b['lr_linear']
    lr=lr0+(lr1-lr0)*(i-1)/max(1,b['rollouts']-1)
    opt.param_groups[0]['lr']=lr
    ent=b['ent_coef_after'] if state['step']>=b['ent_change_step'] else b['ent_coef']
    if job['entropy']:
        ent=entropy_coefficient(ent,state['ema_entropy'])
    norm=None
    if job['normalize']:
        # collect produces [time,slot]. Group by the assignment, never by a pixel prediction or RAM.
        labels=torch.tensor([c['train_levels'].index(t) for t in tasks],device=device).repeat(b['rollout_steps'])
        norm=lambda x,j: normalize_by_level(x,labels[j],len(c['train_levels']))
    batch=[torch.as_tensor(x.reshape(len(a)*a.shape[1],*x.shape[2:]),device=device) for x in (obs,a,lp,adv,ret)]
    stats,updates=optimize(net,opt,batch,dict(b,ent_coef=ent),normalize=norm)
    state['ema_entropy']=.9*state['ema_entropy']+.1*stats['entropy']
    completed,wins=update_mastery(state,rows.values())
    focused=[r for r in rows.values() if r['task']=='1-3']
    recent=counts(focused)
    for k,v in first.items():
        state['first'].setdefault(k,v)
    for key,delta in [('counts',recent),('wins',wins),('levels',levels),('completed',completed)]:
        state[key]=dict(Counter(state[key])+Counter(delta))
    state['episodes']+=len(rows)
    state['frames']+=frames
    state['updates']+=updates
    mx=max((r['max_x'] for r in focused),default=0)
    state.update(rollout=i,step=i*b['rollout_steps']*b['num_envs'],recent=recent,mx=max(mx,state['mx']),
                 ent=ent,entropy=stats['entropy'])
    return rows,dict(stats,rollout=i,frames=frames,episodes=len(rows),counts=recent,tasks=tasks,
                     actions=np.bincount(a.ravel(),minlength=8).tolist(),lr=lr,ent=ent,mx=mx,wins=wins,
                     mastery=state['mastery'],completed=completed)

def run(path,plan,job,device='cuda'):
    cuda=device=='cuda'
    c=config(plan,job)
    require(read(path/'config.json',c)==c,'配置已变更')
    write(path/'config.json',c)
    b=c['base']
    period=c['evaluation']['dev_rollout_period']
    logs=path/'logs'
    logs.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with closing(WorldVector(c,LoggedWorld)) as vec, closing(Evaluator(c,job,LoggedWorld,policy)) as evaluator:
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
        state['gpu']=os.getenv('R5B_GPU','cpu')
        progress(path,state,phase='准备训练')
        for i in range(state['rollout']+1,b['rollouts']+1):
            t=time.monotonic()
            rows,stats=train_batch(net,opt,vec,c,state,i,device)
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
            if i%period==0:
                ck=checkpoint(net,path,i)
                report=evaluate(evaluator,path,state,'dev-%04d'%i,ck,False)
                key=rank(report,i)
                if not state['dev'] or key>tuple(state['best_key']):
                    state.update(best_rollout=i,best_key=key,chosen=ck)
                wins=report['counts']['argmax']
                state['dev'].append(dict(rollout=i,wins=wins,counts=counts([r for r in report['episodes'] if r['task']=='1-3'])))
                state['latest']=ck
                print(job['id'],i,'dev',wins,state['sps'],flush=True)
            if i%16==0 or i%period==0:
                state['saved']=i
                save(path,net,opt,state,cuda)
                progress(path,state,phase='训练')
        lock=dict(last=state['latest'],best=state['chosen'])
        require(read(path/'locked.json',lock)==lock,'冻结权重不一致')
        write(path/'locked.json',lock)
        state['fingerprint']=fingerprint(net)
        for label in ('last','best'):
            report=evaluate(evaluator,path,state,label,lock[label],True)
            state[label]=report['counts']
        progress(path,state,phase='已完成')
        write(path/'completion.json',dict(locked=lock,finished=time.time()))

if __name__=='__main__':
    p=Path(sys.argv[1])
    plan=read(p.parent/'plan.json')
    run(p,plan,next(j for j in plan['jobs'] if j['id']==p.name))
