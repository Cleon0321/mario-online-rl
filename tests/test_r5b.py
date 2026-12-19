from collections import Counter
import torch
import pytest
from scripts.run_r5b import assign,batches
from src.r5b import jobs,config,make_plan,calibrate,LEVELS,GROUPS,panel,rank
from src.r5b_ppo import schedule,update_mastery,normalize_by_level,policy,entropy_coefficient
from src.r5_env import Credit

def test_distinct():
    rows=jobs()
    plan=make_plan(160)
    attrs=['entropy','adaptive','normalize','skip','landing','model','single']
    assert len(set(tuple(j[q] for q in attrs) for j in rows))==16
    for j in rows:
        c=config(plan,j)
        b,e=c['base'],c['evaluation']
        assert b['total_steps']*b['frame_skip']==plan['nominal_frames']
        assert b['gamma']**(4//j['skip'])==pytest.approx(.99)
        assert b['stall_steps_per_level']*j['skip']==800
        assert b['rollouts']//e['dev_rollout_period']==8
        assert e['rng_tasks'].index('1-3')==2
        assert len(panel(c,True))==30 and len(panel(c,False))==15
        assert c['training_seed']==11
        assert ('continuous' in e['final_tasks'])==(j['id'] not in 'AB')
        assert 'continuous' not in c['train_levels']

def test_groups():
    x=torch.tensor([1.,100.,3.,400.,8.,4.,8.,2.])
    ids=torch.tensor([0,1,0,1,2,3,2,3])
    actual=normalize_by_level(x,ids)
    assert torch.allclose(actual,torch.tensor([-1.,-1.,1.,1.,0.,1.,0.,-1.]))

def test_adaptive():
    c=config(make_plan(160),jobs()[5])
    tasks=schedule(c,{},1)
    assert set(tasks)==set(LEVELS)
    s=dict(tasks=tasks,mastery=dict.fromkeys(LEVELS,0.))
    for _ in range(60):
        update_mastery(s,[dict(task=t,success=t!='1-3') for t in LEVELS])
    assert schedule(c,s,16)==tasks
    assert Counter(schedule(c,s,17))=={'1-1':1,'1-2':1,'1-3':5,'1-4':1}
    assert schedule(config(make_plan(160),jobs()[3]),s,17)==tasks
    assert entropy_coefficient(.01,.01)>entropy_coefficient(.01,1.)==.01
    assert entropy_coefficient(.01,0.)==.05

def test_devices():
    lines='0,uuid0,A100,79000,1,0\n5,uuid5,A100,80999,1,0\n7,uuid7,A100,80999,1,0'
    mapping=assign(['5','7'],lines)
    assert Counter(x[0] for x in mapping.values())=={'5':8,'7':8}
    assert len(batches(mapping))==1
    single=assign(['5','7'],lines,['uuid5'])
    assert len(batches(single))==2 and len(batches(single)[0])==8
    assert all(x[0]=='5' for x in single.values())
    with pytest.raises(ValueError):
        assign(['7'],lines.replace('uuid7,A100,80999,1,0','uuid7,A100,80000,1190,10'))
    assert calibrate([300]*16,batches(single))['units']<calibrate([300]*16,batches(mapping))['units']

def test_reward_and_net():
    c=Credit()
    assert [c.update(3,False),c.update(-1,False),c.update(0,True),c.pending]==[-3,0,3,0]
    j=jobs()[6]
    model=policy(j,config(make_plan(160),j)['base'])
    logits,value=model(torch.zeros(2,4,84,84,dtype=torch.uint8))
    assert logits.shape==(2,8) and value.shape==(2,)
    (logits.mean()+value.mean()).backward()
    assert all(p.grad is not None for p in model.parameters())

def test_rank():
    def score(wins,n):
        return rank({'counts':{'argmax':dict(zip(LEVELS,wins))}},n)
    assert score([14,14,14,14],4)>score([15,15,13,13],1)
    assert score([14,14,14,14],4)>score([14,14,14,14],5)
