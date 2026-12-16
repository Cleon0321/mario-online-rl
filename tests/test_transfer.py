import pytest
from start import trial_config
from src.evaluation import route_metrics
from scripts.run_fast import configuration


def test_independent_trials():
    cfg=trial_config('A2',2)
    assert cfg['seed']==2 and cfg['tag']=='trial_a2' and cfg['flag_bonus_raw']==500
    assert cfg['total_steps']==2000000 and cfg['lr_steps']==5000000
    assert len(cfg['actions'])==7 and cfg['test_seed0']==40000
    assert cfg['isolated'] and 'stop_at' not in cfg and 'after_run' not in cfg
    assert trial_config('A3',1)['actions'][-1]==['down']
    with pytest.raises(ValueError):
        trial_config('A2',-1)


def test_no_predecessor_on_fresh_clone():
    assert 'after_run' not in configuration('2a','fresh')
    assert configuration('1b','speed',True)['resident_replay']


def test_exterior_jump_is_not_warp():
    trace=[[2642,127,4],[2872,111,3],[3008,251,5],[3074,104,2],[3081,84,7]]
    result=route_metrics(dict(level_changes=[],end_reason='flag_get'),trace,trial_config('A3',1)['actions'])
    assert not any(result.values())
