import json
from unittest.mock import Mock
import numpy as np
import pytest
from src.plan_a import configs,verify,ORDER
from src.ppo import Policy,ppo_action_count
from src.mario_env_v2 import MarioEnv,episode
from src.evaluation import route_metrics
from src.experiment import Run,BudgetExpired


def test_factorial():
    cfgs=dict(configs(2000000000))
    assert tuple(cfgs)==ORDER
    assert len({json.dumps({k:v for k,v in cfg.items() if k not in
        {'tag','phase','flag_bonus_raw','actions','end_note'}}) for cfg in cfgs.values()})==1
    for group,count,bonus in zip(ORDER,[7,7,8,8],[100,500,100,500]):
        cfg=cfgs[group]
        assert 'after_run' not in cfg and cfg['isolated'] and cfg['save_periodic']
        assert cfg['flag_bonus_raw']==bonus
        assert verify(cfg)['actions']==count
        assert cfg['actions'][:7]==cfgs['A0']['actions']
        assert cfg['actions'][7:]==([['down']] if count==8 else [])
    with pytest.raises(ValueError):
        ppo_action_count(dict(actions=[['down']]))


def test_real_environment_actions():
    cfg=dict(configs(2000000000))['A3']
    env=MarioEnv(cfg,0,training=False)
    try:
        env.reset()
        assert env.action_space.n==Policy(4,ppo_action_count(cfg)).actor.out_features==8
        assert env.actions[-1]==['down']
        _,r,_,_,info=env.step(7)
        assert r==info['level_raw'] and not info['level_changes'] and not info['level_missing']
    finally:
        env.close()


@pytest.mark.parametrize('training',[False,True])
def test_mid_repeat_exit(training):
    cfg=dict(configs(2000000000))['A3']
    env=MarioEnv(cfg,0,training=training)
    try:
        env.reset()
        def frame(w,s,r,flag=False):
            return np.zeros((240,256,3),np.uint8),r,flag,False,dict(world=w,stage=s,flag_get=flag)
        env._env.step=Mock(side_effect=[frame(1,2,3),frame(4,1,11),frame(4,1,7,True)])
        _,r,term,trunc,i=env.step(7)
        assert term and not trunc and not i['normal_flag_get']
        assert episode(i)['level_changes']==[[1,2,4,1]] and i['level_raw']==3
        if training:
            assert i['end_reason']=='level_exit' and r==3/50 and i['frames_executed']==2
        else:
            assert i['end_reason']=='flag_get' and i['flag_get'] and r==21 and i['frames_executed']==3
        env.reset()
        env._env.step=Mock(return_value=frame(1,2,2,True))
        _,r,_,_,i=env.step(0)
        assert i['normal_flag_get'] and not i['level_changes']
        assert r==(502/50 if training else 2)
    finally:
        env.close()


def test_route_proxies():
    actions=dict(configs(2000000000))['A3']['actions']
    info=dict(level_changes=[],end_reason='game_timeout')
    assert route_metrics(info,[[3055,255,1]]*100,actions)['wall']
    trace=[[2710,255,1],[2850,95,1],[2850,95,7]]
    r=route_metrics(info,trace,actions)
    assert r['roof'] and r['drop'] and r['pipe_down'] and r['target'] is None
    assert not route_metrics(info,trace[1:],actions)['drop']
    r=route_metrics(dict(info,level_changes=[[3,1,3,1]]),trace,actions)
    assert r['target']=='3-1' and r['pipe_down']


def test_expired_during_eval():
    run=Run.__new__(Run)
    run.cfg={'stop_at':1}
    with pytest.raises(BudgetExpired):
        run.beat('test')
