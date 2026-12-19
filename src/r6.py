"""R6 scheduling and frozen evaluation protocol. No emulator or torch imports."""
from collections import Counter
from copy import deepcopy
import random
from .r4 import ROOT, read, digest, panel
from .r4_results import require, verify_panel

RUNS=ROOT/'runs/r6'
SPEC=ROOT/'docs/R6_32.json'

def config(plan,j):
    b,e=deepcopy(plan['base']),deepcopy(plan['evaluation'])
    m=plan['methods'][j['method']]
    job=dict(id=j['id'],model='cnn',adaptive=m['curriculum']=='failure_ema',
             normalize=m['advantage']=='per_level',entropy=m['adaptive_entropy'])
    levels=j['train_levels']
    e.update(rng_tasks=e['rng_task_order'][:-1]+['continuous'],
             final_tasks=levels+e['test_levels']+['continuous'],workers_per_job=e['dev_workers_per_job'])
    smoke=plan['status']=='smoke'
    if smoke:
        b.update(rollouts=3,total_steps=24576,decision_cap_per_level=96)
        e.update(dev_rollouts=[3],dev_seed_noops=[[10000,5]],final_seed_noops=[[50000,4]],
                 final_tasks=['1-1','continuous'],test_levels=['1-1'],primary_levels=['1-1'])
    return dict(base=b,evaluation=e,continuous=e['continuous'],job=job,train_levels=levels,
                training_seed=731 if smoke else j['seed'],smoke=smoke,
                matched=3 if smoke else len(levels)*93)

def schedule(c,state,index):
    w,offset=divmod(index-1,24)
    levels=c['train_levels']
    if not offset:
        adaptive=w>0 and c['job']['adaptive']
        sizes=dict.fromkeys(levels,(48 if adaptive else 96)//len(levels))
        if adaptive:
            weights={t:(1.-state['mastery'][t])**2+.01 for t in levels}
            for _ in range(48):
                sizes[max(levels,key=lambda t:weights[t]/sizes[t])]+=1
        rng=random.Random(c['training_seed']+100003*w)
        order=list(levels)
        rng.shuffle(order)
        slots=list(range(8))
        rng.shuffle(slots)
        blocks=[t for t in order for _ in range(sizes[t])]
        # Stagger the 12-block cycles and permute physical slots each window.
        state['roster']=[[blocks[12*s+(k+5*s+w)%12] for s in slots] for k in range(12)]
        state.update(window=w,quota=sizes)
    require(state['window']==w,'轮换窗口不符')
    return state['roster'][offset//2]

def checked_panel(path,c,label,ck,final):
    r=verify_panel(path,c,label,ck,final)
    for x in r['episodes']:
        require(not x['adjustment'] and len(x['actions'])==x['decision_steps'] and
                [x['actions'].count(str(i)) for i in range(8)]==x['action_counts'],'评估奖励或动作异常')
        require(x['end_reason']!='transition_review','异常切关待复核 '+str(path/label/x['video']))
    return r

def verify_training(path,c):
    b=c['base']
    state=read(path/'progress.json')
    require(read(path/'config.json')==c and state['step']==sum(state['levels'].values())==b['total_steps']
            and state['updates']==state['step']*b['epochs']//b['batch_size'],'配置或预算不符')
    shadow=dict(mastery=dict.fromkeys(c['train_levels'],0.))
    levels=Counter()
    for i in range(1,b['rollouts']+1):
        r=read(path/'logs'/('%05d.json'%i))
        tasks=schedule(c,shadow,i)
        require(r['rollout']==i and r['tasks']==tasks,'调度不符')
        shadow['mastery']=r['mastery']
        levels.update(tasks)
    require({t:n*b['rollout_steps'] for t,n in levels.items()}==state['levels'],'分关预算不符')
    checkpoints={}
    scores={}
    for i in c['evaluation']['dev_rollouts']:
        name='round-%04d.pt'%i
        ck=checkpoints[i]=dict(rollout=i,file=name,sha256=digest(path/name))
        wins=checked_panel(path,c,'dev-%04d'%i,ck,False)['counts']['argmax'].values()
        scores[i]=(sum(wins),min(wins),-i)
    return dict(last=checkpoints[b['rollouts']],best=checkpoints[max(scores,key=scores.get)],
                matched=checkpoints[c['matched']])
