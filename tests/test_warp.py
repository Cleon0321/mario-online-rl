"""Protocol and raw-frame checks for the independent warp study."""
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import torch

from scripts import run_multi
from src import experiment
from src.dqn_v2 import Dueling
from src.mario_env_v2 import MarioEnv, episode
from src.multi_2b import configurations as old, page, read, run_name, snapshot
from src.warp import WarpRoute, counts, configurations, destination, selection

STUDY = list(configurations())


def test_protocol():
    original = list(old())
    assert len(set(map(run_name, STUDY))) == 8
    assert not set(map(run_name, STUDY)) & set(map(run_name, original))
    for i, cfg in enumerate(STUDY):
        base = original[1 if i < 4 else 5]
        assert cfg['actions'] == base['actions'] + ([['left', 'A']] if i%4 == 3 else [])
        assert {k for k in base if cfg[k] != base[k]} <= {'tag','phase','end_note','actions'}
        assert cfg['warp']['neutral_zone'] == (i%4 >= 1)
        assert cfg['warp']['drop_raw'] == (20 if i%4 >= 2 else 0)
        assert cfg['warp']['lip_raw'] == (50 if i%4 >= 2 else 0)
        assert cfg['warp']['success_raw'] == 1000 and cfg['flag_bonus_raw'] == 100
        assert cfg['total_steps'] == 2000000 and cfg['seed'] == 0 and cfg['test_seed0'] == 40000
        assert cfg['track_level'] == [1,2] and cfg['icm'] is False


def position(x, y):
    return dict(x_pos=x,y_pos=y,world=1,stage=2)


@pytest.mark.parametrize('center',[2856,2920,2984])
def test_milestones_are_single_use_per_episode(center):
    w = WarpRoute(STUDY[2]['warp'])
    assert w.frame(1,position(2710,255),2) == 0
    assert w.frame(2,position(3026,150),0) == 20
    assert w.frame(3,position(3026,79),0) == 0
    w.begin(4,['down'])
    assert w.frame(4,position(center,127),0) == 0  # only one frame
    w.begin(5,['down'])
    assert w.frame(5,position(center+7,127),0) == 0  # lip edge
    w.begin(6,['down'])
    assert w.events['down'] is None
    assert w.frame(6,position(center+4,127),-3) == 53
    w.begin(7,['down'])
    assert w.frame(7,position(center+4,127),0) == 0
    another = 2856 if center != 2856 else 2920
    assert w.frame(8,position(another,127),0) == 0
    assert w.frame(9,position(another,127),0) == 0
    assert w.events == dict(roof=1,drop=2,lip=6,down=7)


def test_normal_exit_and_coin_room_never_arm():
    w = WarpRoute(STUDY[3]['warp'])
    for x,y in [(1650,130),(536,79),(2640,127),(2872,111),(3008,251),(2984,127),(2984,127)]:
        assert w.frame(1,position(x,y),0) == 0
    assert w.surface and not w.neutral and not any(w.events.values())


def frame(x, y, r, world=1, stage=2, flag=False, done=False):
    return np.zeros((240,256,3),np.uint8),r,flag or done,False,dict(
        x_pos=x,y_pos=y,world=world,stage=stage,flag_get=flag)


@pytest.mark.parametrize('training',[False,True])
@pytest.mark.parametrize('world',[2,3,4,5])
def test_mid_repeat_exit_keeps_native_and_no_bootstrap(training, world):
    env = MarioEnv(STUDY[0],0,training=training)
    try:
        env.reset()
        env._env.step = Mock(side_effect=[frame(100,79,2),frame(0,0,9,world,1),frame(2,79,7,world,1,True)])
        _,reward,t,tr,info = env.step(7)
        assert t and not tr and not info['normal_flag_get']
        assert info['level_raw'] == 2 and info['episode_raw_reward'] == (11 if training else 18)
        assert info['end_reason'] == ('level_exit' if training else 'flag_get')
        assert reward == ((1002 if world in (2,3,4) else 2)/50 if training else 18)
        assert counts([episode(info)])['warps'] == int(world != 5)
        env.reset()
        env._env.step = Mock(return_value=frame(3090,79,2,flag=True))
        _,reward,t,tr,info = env.step(0)
        assert info['normal_flag_get'] and reward == (102/50 if training else 2)
    finally:
        env.close()


@pytest.mark.parametrize('v,training,expected',[(0,True,2/50),(1,True,-1/50),(2,True,-1/50),(3,False,2)])
def test_frame_correction_stall_and_cap(v,training,expected):
    env = MarioEnv(dict(STUDY[v],stall_steps=1,max_episode_steps=3),0,training=training)
    try:
        env.reset()
        env._env.step = Mock(side_effect=[frame(2699,255,0),frame(2702,255,3),frame(2705,255,2),
                                          frame(2702,255,-3)] + [frame(2702,255,0)]*8)
        _,reward,_,_,info = env.step(1)
        assert reward == expected and info['level_raw'] == 2
        _,_,_,cut,info = env.step(0)
        if v == 0:
            assert cut and info['end_reason'] == 'stall'
        else:
            assert not cut
            _,_,_,cut,info = env.step(0)
            assert cut and info['end_reason'] == 'decision_time_limit'
        env.reset()
        env._env.step = Mock(side_effect=[frame(2710,255,0),frame(2707,255,-15,done=True)])
        _,reward,_,_,info = env.step(0)
        assert reward == (-65/50 if training else -15) and info['warp']['drop'] is None
        env.reset()
        env._env.step = Mock(side_effect=[frame(3026,79,0)]*4)
        assert env.step(0)[-1]['warp']['roof'] is None
    finally:
        env.close()


def test_first_change_only_and_dev_ranking():
    assert destination([[9,2,2,1]], True) is None
    assert destination([[9,2,1,3],[10,3,3,1]], False) is None
    assert destination([[9,2,4,1],[10,3,3,1]], False) == '4-1'
    assert selection(dict(wins=0,raw=0,warps=1)) > selection(dict(wins=15,raw=999,warps=0))
    assert selection(dict(wins=1,raw=1,selection_raw=2)) == (1,2)


@pytest.mark.parametrize('v,expected',[(0,1000),(1,1000),(2,1070),(3,1070)])
def test_combined_rewards_and_success_trace(v, expected):
    env = MarioEnv(STUDY[v],0,training=True)
    try:
        env.reset()
        env._env.step = Mock(side_effect=[frame(2710,255,0),frame(3026,150,0),frame(2984,127,0),
                                          frame(2984,127,0),frame(0,0,9,2,1)])
        _,first,_,_,_ = env.step(1)
        _,last,t,tr,info = env.step(7)
        assert t and not tr and (first+last)*50 == pytest.approx(expected)
        assert info['warp']['down'] == 2 and info['warp']['target'] == '2-1'
        assert info['warp']['exit_trace'] == [[1,2984,127,1],[2,0,0,7]]
    finally:
        env.close()


def test_warp_launcher_and_monitor(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7')
    monkeypatch.setenv('MARIO_JOBS_PER_GPU','1')
    monkeypatch.setattr(run_multi.subprocess,'run',lambda *a,**k:None)
    monkeypatch.setattr(run_multi.subprocess,'Popen',lambda *a,**k:SimpleNamespace(pid=111,poll=lambda:0))
    run_multi.prepare(tmp_path,configs=STUDY,session='warp')
    with pytest.raises(SystemExit):
        run_multi.prepare(tmp_path,configs=STUDY,session='warp')
    assert run_multi.supervise(tmp_path/'warp',configs=STUDY) == 0
    jobs = read(tmp_path/'warp/state.json')['jobs']
    assert list(jobs) == list(map(run_name,STUDY))
    for i,cfg in enumerate(STUDY):
        assert jobs[run_name(cfg)]['gpu'] == str(i)
        assert read(tmp_path/'warp'/(run_name(cfg)+'.json')) == cfg
    assert snapshot(tmp_path)['started'] is None
    assert 'const warp=true' in page(snapshot(tmp_path,warp=True),warp=True)


def test_cpu_w3_checkpoint_and_eval(tmp_path,monkeypatch):
    # Real simulator, CPU network, native evaluation, independent of GPU training.
    monkeypatch.setattr(experiment,'RUNS',tmp_path)
    cfg = dict(STUDY[3],dev_n=2,eval_workers=2,max_episode_steps=12)
    run = experiment.Run(cfg)
    try:
        run.prepare_evaluation()
        model = Dueling(4,9,.5)
        run.initial = 'test'
        run.step = 200000
        run.record([dict(decision_at=90,warp=dict(roof=2,drop=3,lip=6,down=7,target='2-1'),
                         level_changes=[[7,3,2,1]],flag_get=False,end_reason='level_exit',
                         max_x=3026,episode_raw_reward=2842)],{},dict(seconds=1),10,'check')
        row = run.dev(model,None)
        assert row['warps'] == row['wins'] == 0 and row['warp']['episodes'] == 2
        assert read(run.path/'dev_000200000.json')['stall_steps'] is None
        assert len(list(run.path.glob('*.mp4'))) == 2
        assert torch.load(str(run.path/'best.pt'), map_location='cpu')['config'] == cfg
        current = snapshot(tmp_path,warp=True)['rows'][3]
        assert current['first_warp'] == 90 and current['training']['warps'] == 1
        assert current['results']['dev']['warps'] == 0
    finally:
        run.close()
