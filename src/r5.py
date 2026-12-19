"""R5. One factor per comparison, nominal emulator frame budget paired by seed."""
from pathlib import Path
from .r4 import ROOT, read, write, digest, panel, config as r4_config
from .r4_results import require, verify_panel

RUNS = ROOT/'runs'/'r5'
STRIDE = 8192
GROUPS = 'ABCDEFGH'
PORT = 8775

def jobs():
    # Each pair of consecutive devices gets all four conditions, complementary seeds.
    return [dict(id=k, slot=i, model='cnn', skip=4 if i%4<2 else 2,
                 landing=bool(i%2), seed=11+i//4) for i,k in enumerate(GROUPS)]

def make_plan(units, smoke=False):
    require(isinstance(units,int) and units>0 and (smoke or (units%16==0 and units<=4096)), '预算不符')
    return dict(id='r5-13-v1', smoke=smoke, units=units, jobs=jobs(),
                nominal_frames=units*STRIDE*4, protocol=digest(Path(__file__)),
                training='online-ppo', target_hours=16, level='1-3')

def calibrate(rates):
    require(len(rates)==8 and min(rates)>0, '短测数据缺失')
    # Median decision throughput after warmup within each job, slowest job in frames/s.
    speed=min(r*j['skip'] for j,r in zip(jobs(),rates))
    units=int(speed*15.5*3600/(STRIDE*4*16))*16
    return make_plan(max(16,min(4096,units)))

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
    e.update(final_tasks=['1-3'],workers_per_job=2,dev_rollout_period=n if smoke else n//16,
             best_key_descending=['dev_clears','negative_rollout'])
    if smoke:
        e.update(dev_seed_noops=[[10000,5]],final_seed_noops=[[50000,4]])
    return dict(id=plan['id'],smoke=smoke,base=b,evaluation=e,train_levels=['1-3'],
                constraints=old['constraints'],training_seed=job['seed']+(730 if smoke else 0))

def dev_indices(c):
    return range(c['evaluation']['dev_rollout_period'],c['base']['rollouts']+1,c['evaluation']['dev_rollout_period'])

def verify_job(path,plan,job):
    c=config(plan,job)
    require(read(path/'config.json')==c,'组配置不符')
    state=read(path/'progress.json')
    run=read(path/'run.json')
    require(run['job']==job and run['seed']==c['training_seed'] and
            run['initial']!=state['fingerprint'], '初始化或训练记录异常')
    b=c['base']
    require(state['step']==b['total_steps'] and state['updates']==b['total_steps']*b['epochs']//b['batch_size']
            and state['frames']<=plan['nominal_frames'] and state['frames']>=state['step'], '步数或帧数不符')
    checks=[]
    for i in dev_indices(c):
        name='round-%04d.pt'%i
        ck=dict(file=name,rollout=i,sha256=digest(path/name))
        v=verify_panel(path,c,'dev-%04d'%i,ck,False)
        checks.append(((v['counts']['argmax']['1-3'],-i),ck))
    pair=dict(last=checks[-1][1],best=max(checks)[1])
    require(pair==read(path/'locked.json')==read(path/'completion.json')['locked'], '冻结记录异常')
    total=0
    for label in ('best','last'):
        report=verify_panel(path,c,label,pair[label],True)
        for r in report['episodes']:
            require(len(r['actions'])==r['decision_steps'] and r['adjustment']==0,'终测污染或缺失')
        total+=len(report['episodes'])
    require(read(path/'exit.json')==0, '异常退出')
    logs=[read(path/'logs'/('%05d.json'%i)) for i in range(1,b['rollouts']+1)]
    for i,item in enumerate(logs,1):
        require(item['rollout']==i and sum(item['actions'])==STRIDE and
                (path/'logs'/('%05d.gz'%i)).stat().st_size>20, '训练日志缺失')
    require(sum(r['frames'] for r in logs)==state['frames'] and sum(r['episodes'] for r in logs)==state['episodes'],'帧数或回合数不符')
    return total+len(checks)*len(panel(c,False))

def verify(root,smoke=False):
    plan=read(root/'plan.json')
    require(plan==make_plan(plan['units'],smoke),'实验版本不符')
    total=sum(verify_job(root/j['id'],plan,j) for j in jobs())
    for a in ('ABCD','EFGH'):
        require(len({read(root/k/'run.json')['initial'] for k in a})==1,'配对初始化异常')
    return total

def summarize(root):
    result={}
    for j in jobs():
        path=root/j['id']
        s=read(path/'progress.json')
        result[j['id']]={k:s[k] for k in ['gpu','step','frames','updates','episodes','counts','best_rollout','restarts','last','best']}
    write(root/'summary.json',result)
    return result
