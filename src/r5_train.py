"""Single 1-3 PPO job. A restart resumes only this job's own optimizer and weights."""
import gzip
import inspect
import json
import os
from collections import Counter
from contextlib import closing
from pathlib import Path
import sys
import time
import numpy as np
import torch
from .ppo import gae,optimize
from .r4 import digest,progress,read,write
from .r4_env import WorldVector
from .r4_eval import Evaluator
from .r4_ppo import policy
from .r4_train import checkpoint,collect,fingerprint
from .r5 import STRIDE,config,require
from .r5_env import LandingWorld

def save(path,net,opt,state,cuda):
    tmp=path/'.resume.tmp'
    with tmp.open('wb') as f:
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),state=json.dumps(state),
                        cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if cuda else None),f,pickle_protocol=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path/'resume.pt')

def load(path,net,opt,cuda):
    kw={'weights_only':True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    data=torch.load(path/'resume.pt',map_location='cpu',**kw)
    net.load_state_dict(data['net'])
    opt.load_state_dict(data['opt'])
    torch.set_rng_state(data['cpu'])
    if cuda:
        torch.cuda.set_rng_state(data['gpu'])
    state=json.loads(data['state'])
    state['restarts']+=1
    return state

def counts(rows):
    c=Counter()
    for r in rows:
        c.update(dict(episodes=1,shelf=int(r['shelf']),land=int(r['landed']),
                      land_pass=int(r['landed'] and r['beyond']),beyond=int(r['beyond']),
                      far=int(r['max_x']>=900),flags=int(r['success']),
                      early=int(any(x['decision_x']<=605 for x in r['jumps']))))
    return dict(c)

def evaluate(evaluator,path,state,label,ckpt,final):
    dest=path/label
    if dest.exists():
        tmp=path/'interrupted'
        tmp.mkdir(exist_ok=True)
        dest.rename(tmp/(label+'-'+str(time.time_ns())))
    report=evaluator.run(path,state,label,ckpt,final)
    state['eval_seconds_total']+=report['seconds']
    return report

def run(path,plan,job,device='cuda'):
    cuda=device=='cuda'
    c=config(plan,job)
    require(read(path/'config.json',c)==c, '配置已变更')
    write(path/'config.json',c)
    b=c['base'].copy()
    n=b['rollouts']
    period=c['evaluation']['dev_rollout_period']
    logs=path/'logs'
    logs.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with closing(WorldVector(c,LandingWorld)) as vec, closing(Evaluator(c,job,LandingWorld)) as evaluator:
        torch.manual_seed(c['training_seed'])
        net=policy(job,b).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=b['lr_linear'][0],eps=b['adam_eps'])
        initial=fingerprint(net)
        if (path/'run.json').exists():
            require(read(path/'run.json')['initial']==initial, '初始化不同，停止恢复')
        else:
            write(path/'run.json',dict(seed=c['training_seed'],job=job,initial=initial,device=device,
                 gpu=os.getenv('CUDA_VISIBLE_DEVICES'),torch=str(torch.__version__),python=sys.version,numpy=np.__version__))
        state=dict(step=0,budget=n*STRIDE,rollout=0,updates=0,frames=0,episodes=0,dev=[],
                   train_seconds=0.,eval_seconds_total=0.,counts={},restarts=0,mx=0,gpu=os.getenv('R5_GPU','cpu'))
        if (path/'resume.pt').exists():
            state=load(path,net,opt,cuda)
            state['gpu']=os.getenv('R5_GPU','cpu')
        progress(path,state,phase='准备训练')
        start=state['rollout']+1
        if start<=n:
            vec.assign(['1-3']*b['num_envs'],start)
        for i in range(start,n+1):
            t=time.monotonic()
            obs,a,lp,rew,val,nv,term,cut,_,_,_,rows,_,first,frames=collect(net,vec,b,device,None,state['step'])
            adv,ret=gae(rew,val,nv,term,cut,b['gamma'],b['gae_lambda'])
            lr0,lr1=b['lr_linear']
            lr=lr0+(lr1-lr0)*(i-1)/max(1,n-1)
            opt.param_groups[0]['lr']=lr
            if state['step']>=b['ent_change_step']:
                b['ent_coef']=b['ent_coef_after']
            batch=[torch.as_tensor(x.reshape(STRIDE,*x.shape[2:]),device=device) for x in (obs,a,lp,adv,ret)]
            stats,updates=optimize(net,opt,batch,b)
            del batch,obs
            recent=counts(rows.values())
            if first:
                state.setdefault('first',first['1-3'])
            state['counts']=dict(Counter(state['counts'])+Counter(recent))
            state['episodes']+=len(rows)
            state['frames']+=frames
            state['updates']+=updates
            mx=max((r['max_x'] for r in rows.values()),default=0)
            state.update(rollout=i,step=i*STRIDE,recent=recent,mx=max(mx,state['mx']))
            tmp=logs/'pending.gz'
            with gzip.open(tmp,'wt',compresslevel=2) as f:
                for row in rows.values():
                    f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            tmp.replace(logs/('%05d.gz'%i))
            elapsed=time.monotonic()-t
            state['train_seconds']+=elapsed
            state['sps']=round(state['step']/state['train_seconds'],2)
            write(logs/('%05d.json'%i),dict(stats,rollout=i,frames=frames,episodes=len(rows),counts=recent,
                   actions=np.bincount(a.ravel(),minlength=8).tolist(),seconds=elapsed,lr=lr,ent=b['ent_coef'],mx=mx))
            progress(path,state,phase='训练')
            if i%period==0:
                ck=checkpoint(net,path,i)
                report=evaluate(evaluator,path,state,'dev-%04d'%i,ck,False)
                wins=report['counts']['argmax']['1-3']
                if not state['dev'] or wins>max(d['wins'] for d in state['dev']):
                    state.update(best_rollout=i,chosen=ck)
                state['dev'].append(dict(rollout=i,wins=wins,counts=counts(report['episodes'])))
                state['latest']=ck
                print(job['id'],i,'dev',wins,state['sps'],flush=True)
            if i%32==0 or i%period==0:
                state['saved']=i
                save(path,net,opt,state,cuda)
                progress(path,state,phase='训练')
        lock=dict(last=state['latest'],best=state['chosen'])
        require(read(path/'locked.json',lock)==lock,'冻结权重不一致')
        write(path/'locked.json',lock)
        state['fingerprint']=fingerprint(net)
        for label in ('last','best'):
            result=evaluate(evaluator,path,state,label,lock[label],True)
            state[label]={mode:cnt['1-3'] for mode,cnt in result['counts'].items()}
        progress(path,state,phase='已完成')
        write(path/'completion.json',dict(locked=lock,finished=time.time()))

if __name__=='__main__':
    p=Path(sys.argv[1])
    plan=read(p.parent/'plan.json')
    run(p,plan,next(j for j in plan['jobs'] if j['id']==p.name))
