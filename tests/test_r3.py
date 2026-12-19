"""R3 protocol, environment boundaries, RND isolation and opening panel."""
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from src.r3 import R3Route, configurations, aggregate, outcome
from src.r3_rnd import LocalRND
from src.warp import selection, configurations as previous
from src.mario_env_v2 import MarioEnv,episode
from src.vector_env import Vector

JOBS={cfg['r3_id']:cfg for cfg in configurations()}


def test_schedule_and_panel():
    assert len(JOBS)==32 and len([c for c in JOBS.values() if c['priority']<=3])==24
    assert [sum(j[0]==c for j in JOBS) for c in 'ABCDEFGHIJ']==[3,3,3,3,4,4,3,3,3,3]
    base=list(previous())[4]
    for key,cfg in JOBS.items():
        assert cfg['seed']==int(key[1:]) and cfg['total_steps']==2000000
        assert cfg['actions']==base['actions']+([['left','A']] if key.startswith('G') else [])
        assert bool(cfg.get('rnd'))==key.startswith('H')
        assert cfg['test_panel']==JOBS['A1']['test_panel']
    panel=JOBS['A1']['test_panel']
    assert sorted(v for r in panel for v in r[1:])==list(range(1,31))
    env=MarioEnv(JOBS['A1'],0,training=False)
    try:
        for seed,*frames in panel:
            for i,v in enumerate(frames):
                env.reset(seed,skip_reset_draws=i)
                assert env.reset_frames==v
    finally:
        env.close()
    row=dict(wins=0,raw=0,warps=15,goal_hits=0)
    assert selection(dict(row,warps=1,goal_hits=1))>selection(row)


def pos(x,y):
    return dict(world=1,stage=2,x_pos=x,y_pos=y)


def test_delayed_horizontal_and_progress():
    route=R3Route(JOBS['D1']['warp'])
    for x,y,r in [(2701,255,1),(2704,255,3),(3005,171,0)]:
        assert route.frame(1,pos(x,y),r)==0
    assert route.frame(2,pos(3002,162),-3)==3
    assert route.frame(3,pos(3004,146),2)==-2
    assert route.frame(3,pos(3002,127),-15)==0
    w=R3Route(JOBS['F1']['warp'])
    w.frame(1,pos(2705,255),0)
    rewards=[w.frame(2,pos(x,127),0) for x in (3026,2984,3026,2984,2856,2856)]
    assert sum(rewards)==384 and rewards[2:4]==[0,0]
    w.begin(3,['down'])
    assert w.pipes['4-1']['aligned']==2 and w.pipes['4-1']['press']==3
    assert w.min_x==2856
    assert w.record([[3,1,4,1]],False)['goal_hit']
    assert not w.record([[3,1,4,1]],True)['goal_hit']


def step(x,y,reward=0,world=1,flag=False):
    return np.zeros((240,256,3),np.uint8),reward,flag,False,dict(pos(x,y),world=world,stage=1 if world!=1 else 2,flag_get=flag)


@pytest.mark.parametrize('key,world,hit',[('A1',2,True),('B1',3,True),('C1',2,False),('D1',4,True),('E1',3,False),('I1',3,True),('J1',4,False)])
def test_target_and_eval(key,world,hit):
    for training in (True,False):
        env=MarioEnv(JOBS[key],3,training=training)
        try:
            env.reset()
            env._env.step=Mock(side_effect=[step(1,2,2),step(4,2,7,world),step(5,2,2,world,True)])
            _,r,t,tr,i=env.step(7)
            assert t and not tr and i['warp']['goal_hit']==hit and not i['normal_flag_get']
            assert r==((2+1000*hit)/50 if training else 11)
            ep=episode(i)
            assert outcome(ep)==str(world)+'-1' and aggregate([ep])['goal_hits']==int(hit)
        finally:
            env.close()


@pytest.mark.parametrize('key,early',[('D1',True),('E1',False)])
def test_stall_after_drop(key,early):
    env=MarioEnv(dict(JOBS[key],stall_steps=1),1,training=True)
    try:
        env.reset()
        env._env.step=Mock(side_effect=[step(2705,255)]+[step(3026,150)]*8)
        env.step(3)
        env.idle=199
        assert env.step(6)[3]==early
    finally:
        env.close()


def test_rnd():
    torch.set_num_threads(1)
    state=torch.get_rng_state().clone()
    rnd=LocalRND(JOBS['H1'],'cpu')
    assert torch.equal(state,torch.get_rng_state())
    before=[p.clone() for p in rnd.predict.parameters()]
    fixed=[p.clone() for p in rnd.target.parameters()]
    frames=np.ones((4,4,84,84),np.uint8)*100
    for _ in range(32):
        r=rnd.apply((0.,)*4,frames,(True,False,False,False),(None,)*4)
        assert r[0]>0 and r[1:]==(0.,)*3
    assert rnd.updates==1 and any(not torch.equal(x,y) for x,y in zip(before,rnd.predict.parameters()))
    assert all(torch.equal(x,y) for x,y in zip(fixed,rnd.target.parameters()))
    rnd.spent[0]=383.99
    rnd.apply((0.,)*4,frames,(True,False,False,False),(None,)*4)
    assert rnd.spent[0]==384
    terminal={'warp':{}}
    assert rnd.apply((0.,)*4,frames,(True,)*4,[terminal]*4)==(0.,)*4
    assert not any(rnd.spent) and rnd.samples==33


def test_vector_rnd_does_not_score_reset():
    vec=Vector(dict(JOBS['H1'],max_episode_steps=1))
    try:
        r,t,tr,raw,ends,final=vec.step([0]*4)
        assert all(tr) and not any(vec.rnd_active) and all(ends)
    finally:
        vec.close()
