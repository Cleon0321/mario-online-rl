"""Sixteen distinct online PPO conditions. Metadata and acceptance use only stdlib."""
from pathlib import Path
from collections import Counter
from .r4 import ROOT, read, write, digest, panel, config as r4_config
from .r4_results import require, verify_panel

RUNS = ROOT/'runs'/'r5b'
STRIDE = 8192
GROUPS = 'ABCDEFGHIJKLMNOP'
PORT = 8776
LEVELS=['1-1','1-2','1-3','1-4']
NAMES=['单关原始','单关落地','四关原始','四关落地','自适应熵','自适应课程','残差 CNN','分关优势',
       '原始 · 2 帧','落地 · 2 帧','熵 + 课程','熵 + 分关优势','课程 + 分关优势',
       '课程 + 残差','四项联合','熵 + 课程 + 分关优势']

def jobs():
    return [dict(id=k,slot=i,name=NAMES[i],model='residual' if k in 'GNO' else 'cnn',
                 skip=2 if k in 'IJ' else 4, landing=k not in 'ACI',seed=11,
                 adaptive=k in 'FKMNOP',entropy=k in 'EKLOP',normalize=k in 'HLMOP',
                 single=k in 'AB') for i,k in enumerate(GROUPS)]

def make_plan(units,smoke=False):
    require(isinstance(units,int) and units>0 and (smoke or (units%8==0 and units<=4096)), '预算不符')
    return dict(id='r5b-world1-v1',smoke=smoke,units=units,jobs=jobs(),
                nominal_frames=units*STRIDE*4,protocol=digest(Path(__file__)),
                training='online-ppo',target_hours=16)

def calibrate(rates,waves):
    require(len(rates)==16 and min(rates)>0,'短测数据缺失')
    costs={j['id']:4*STRIDE/(j['skip']*r) for j,r in zip(jobs(),rates)}
    require(sorted(sum(waves,[]))==list(GROUPS),'调度分组不符')
    seconds=sum(max(costs[k] for k in wave) for wave in waves)
    # Reserve time for concurrent warmup, 8 development panels and both final evaluations.
    units=int((16-1.5*len(waves))*3600/seconds/8)*8
    return make_plan(max(8,min(4096,units)))

def config(plan,job):
    old=r4_config()
    b,e=old['base'],old['evaluation']
    m=4//job['skip']
    n=plan['units']*m
    smoke=plan['smoke']
    b.update(num_envs=8,rollout_steps=1024,rollouts=n,total_steps=n*STRIDE,
             ent_change_step=n*STRIDE//2,frame_skip=job['skip'],landing=job['landing'],
             gamma=.99**(1/m),gae_lambda=.95**(1/m),
             stall_steps_per_level=200*m,decision_cap_per_level=6000*m)
    levels=['1-3'] if job['single'] else LEVELS.copy()
    e.update(rng_tasks=e['final_tasks'],final_tasks=levels+([] if job['single'] else ['continuous']),workers_per_job=2,
             dev_rollout_period=n if smoke else n//8)
    if smoke:
        e.update(dev_seed_noops=[[10000,5]],final_seed_noops=[[50000,4]])
        b['decision_cap_per_level']=96*m
    return dict(id=plan['id'],job=job,smoke=smoke,base=b,evaluation=e,train_levels=levels,
                continuous=old['continuous'],constraints=old['constraints'],training_seed=job['seed']+(730 if smoke else 0))

def rank(report,i):
    wins=report['counts']['argmax'].values()
    return sum(wins),min(wins),-i

def verify_job(path,plan,job):
    c=config(plan,job)
    require(read(path/'config.json')==c,'组配置不符')
    state=read(path/'progress.json')
    run=read(path/'run.json')
    require(run['job']==job and run['seed']==c['training_seed'] and
            run['initial']!=state['fingerprint'], '初始化或训练记录异常')
    b,e=c['base'],c['evaluation']
    require(state['step']==b['total_steps']==sum(state['levels'].values()) and
            state['updates']==b['total_steps']*b['epochs']//b['batch_size']
            and state['frames']<=plan['nominal_frames'] and state['frames']>=state['step'], '步数或帧数不符')
    checks=[]
    total=0
    def clean(v):
        for row in v['episodes']:
            require(row['adjustment']==0 and row['decision_steps']==len(row['actions']),'评估污染或缺失')
        return len(v['episodes'])
    for i in range(e['dev_rollout_period'],b['rollouts']+1,e['dev_rollout_period']):
        name='round-%04d.pt'%i
        ck=dict(file=name,rollout=i,sha256=digest(path/name))
        v=verify_panel(path,c,'dev-%04d'%i,ck,False)
        checks.append((rank(v,i),ck))
        total+=clean(v)
    pair=dict(last=checks[-1][1],best=max(checks)[1])
    require(pair==read(path/'locked.json')==read(path/'completion.json')['locked'], '冻结记录异常')
    for label in ('best','last'):
        report=verify_panel(path,c,label,pair[label],True)
        total+=clean(report)
        require(state[label]==report['counts'],'终测成绩异常')
    require(read(path/'exit.json')==0,'异常退出')
    frames=episodes=0
    levels=Counter()
    for i in range(1,b['rollouts']+1):
        f=path/'logs'/('%05d.json'%i)
        item=read(f)
        require(item['rollout']==i and sum(item['actions'])==STRIDE and f.with_suffix('.gz').stat().st_size>20,'训练日志缺失')
        tasks=Counter(item['tasks'])
        require(set(tasks)==set(c['train_levels']) and sum(tasks.values())==8 and
                (job['adaptive'] or len(set(tasks.values()))==1),'关卡分配异常')
        levels.update({k:n*b['rollout_steps'] for k,n in tasks.items()})
        frames+=item['frames']
        episodes+=item['episodes']
    require(levels==state['levels'] and frames==state['frames'] and episodes==state['episodes'],'交互或回合数不符')
    return total

def verify(root,smoke=False):
    plan=read(root/'plan.json')
    require(plan==make_plan(plan['units'],smoke),'实验版本不符')
    total=sum(verify_job(root/j['id'],plan,j) for j in jobs())
    for model in ('cnn','residual'):
        require(len({read(root/j['id']/'run.json')['initial'] for j in jobs() if j['model']==model})==1,'配对初始化异常')
    return total

def summarize(root):
    result={}
    for j in jobs():
        s=read(root/j['id']/'progress.json')
        result[j['id']]={k:s[k] for k in ['gpu','step','frames','updates','episodes','counts','levels','wins','best_rollout','restarts','last','best']}
    write(root/'summary.json',result)
    return result
