from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from src.r4 import config, panel, schedule
from src.r4_env import World
from src.r4_ppo import decide, initial, Intrinsic, policy, reset_state, optimize
from src.ppo import gae


def test_equal_exposure_and_panels():
    c = config()
    for j in c['jobs']:
        plan = list(schedule(c, j))
        assert len(plan)==1024
        counts = Counter(t for row in plan for t in row)
        if j['id'] in 'BCDEFG':
            assert [counts[t]*512 for t in c['train_levels']] == [2097152]*4
        elif j['id']=='H':
            assert counts['continuous']*512 == 2097152
        else:
            assert counts == {'1-1':16384}
        for left,right in zip(plan,plan[1:]):
            assert sum(x!=y for x,y in zip(left,right))==sum((Counter(left)-Counter(right)).values())
    for final in (True,False):
        for seed,index,n in panel(c,final):
            assert np.random.default_rng(seed).integers(31,size=3)[index] == n
    assert sorted(x[2] for x in panel(c,True)) == list(range(1,31))
    dev = {x[2] for x in panel(c,False)}
    assert 0 in dev and len({x[2] for x in panel(c,True)}-dev)==18


def simulate(env, dest, flag=False, loss=False, term=False, raw=0., during=None):
    # Test only. The two event streams straddle nes-py's post-step callback.
    def info(at):
        w,s = map(int,at.split('-'))
        return dict(world=w,stage=s,flag_get=False,life=2,time=300,x_pos=40)
    pre = dict(info(during or env.at),flag_get=flag)
    after = dict(info(dest),life=1 if loss else 2)
    env._env = SimpleNamespace(step=lambda a:(np.zeros((240,256,3),np.uint8),raw,term,pre))
    env._raw_env = SimpleNamespace(unwrapped=SimpleNamespace(_get_info=lambda:after))
    return env.step(0)


@pytest.fixture
def world():
    w = World(config(),'continuous',11,True)
    w.reset()
    real = w._env
    yield w
    real.close()


def test_ordered_transition_no_double_bonus(world):
    assert simulate(world,'1-1',flag=True)[1:4]==(0,False,False)
    for t in ('1-2','1-3','1-4','2-1'):
        _,r,end,cut,(old,calls,idle,clear,row) = simulate(world,t)
        assert clear and calls==1 and idle==0 and not cut and r==10
        assert end == (t=='2-1')
    assert row['success'] and row['clears']==config()['train_levels'] and '2-1' not in row['level_steps']
    with pytest.raises(RuntimeError):
        world.step(1)


@pytest.mark.parametrize('dest',['2-1','3-1','4-1'])
def test_pipe_is_never_a_clear(world,dest):
    simulate(world,'1-2')
    _,r,end,cut,details = simulate(world,dest)
    assert r==0 and end and not cut
    assert details[-1]['end_reason']=='warp' and not details[-1]['success']


def test_life_loss_precedes_transition(world):
    _,r,end,cut,details = simulate(world,'1-2',loss=True,flag=True)
    assert r==-1 and end and not cut and details[-1]['end_reason']=='death'


def test_training_cut_and_eval(world):
    world.idle = 199
    assert simulate(world,'1-1')[2:4]==(False,True)
    world.training = False
    world._must_reset = False
    assert simulate(world,'1-1',raw=1.)[1:4]==(4.,False,False)
    assert simulate(world,'1-2',raw=2.)[1:4]==(2.,False,False)
    v = np.array([[0.],[99.]],np.float32)
    # Bootstrap actual final value 2 but never propagate advantage from next episode.
    advantages,_ = gae(np.zeros_like(v), v, np.array([[2.],[0.]]), v>0, v==0, .99,.95)
    assert np.isclose(advantages[0,0],1.98)


def test_recurrent_episode_isolation_and_burn_in():
    torch.set_num_threads(1)
    c = config()
    b = dict(c['base'],epochs=1)
    net = policy(c['jobs'][3],b)
    obs = torch.randint(0,256,(64,4,4,84,84),dtype=torch.uint8)
    state = initial(net,4,'cpu')
    ends = np.zeros((64,4),bool)
    ends[1,1] = ends[31,2] = ends[53,:] = True
    with torch.no_grad():
        y,v,_ = net.sequence(obs,state,ends)
        y2,v2,_ = decide(net,obs[2,1:2],initial(net,1,'cpu'))
        torch.testing.assert_close(y[9],y2[0],atol=1e-5,rtol=1e-4)
        assert abs(v[9]-v2[0]) < 1e-5
    states = tuple(torch.zeros(64,4,256) for _ in range(2))
    batch = [obs.flatten(0,1),torch.zeros(256,dtype=torch.long),torch.full((256,),-2.),
             torch.randn(256),torch.randn(256)]
    _,count = optimize(net,torch.optim.Adam(net.parameters()),batch,b,states,ends)
    assert count==1


@pytest.mark.parametrize('kind',['rnd','noveld'])
def test_novelty_repetitions_reset_and_cap(kind):
    torch.set_num_threads(1)
    c = config()
    c['base']['num_envs'] = 1
    model = Intrinsic(c,dict(exploration=kind),'cpu')
    obs = np.zeros((8,1,4,84,84),np.uint8)
    obs[[2,4,7],0,-1] = 255
    obs[1,0,-1,:12] = 255
    ends = np.zeros((8,1),bool)
    ends[5] = True
    rows = {(5,0):{'slot':0}}
    model.error = lambda frames: torch.ones(len(frames),requires_grad=True)
    values, stats = model.apply(obs,obs[-1],ends,ends,rows)
    if kind=='noveld':
        assert stats['repeat']==0 and list(values[:,0]) == [0,1,0,0,0,0,1,0]
    else:
        assert stats['repeat']>0 and rows[5,0]['intrinsic']==10.
        model.spent[0]=99
        assert model.apply(obs,obs[-1],ends,ends,rows)[0][:5].sum()==1.


def test_gpu_sharing_is_explicit_and_preserves_memory_and_visibility(monkeypatch, capsys):
    from scripts import run_r4 as runner
    monkeypatch.setattr(runner.platform, 'node', lambda: 'lyg0326')
    monkeypatch.setattr(runner.shutil, 'disk_usage', lambda path: SimpleNamespace(free=100*2**30))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.delenv('MARIO_R4_SHARED', raising=False)
    usage = [93, 9, 35, 0, 0, 40, 21, 0]
    free = [78511]*8
    def telemetry(*args, **kwargs):
        return '\n'.join(f'{i}, GPU-{i}, NVIDIA A100-SXM4-80GB, {free[i]}, {busy}' for i,busy in enumerate(usage))
    monkeypatch.setattr(runner.subprocess, 'check_output', telemetry)
    with pytest.raises(ValueError, match='93%'):
        runner.resources()
    monkeypatch.setenv('MARIO_R4_SHARED', '1')
    assert runner.resources() == {i: f'GPU-{i}' for i in range(8)}
    assert '93%' in capsys.readouterr().out
    free[7] = 65000
    with pytest.raises(ValueError, match='显存'):
        runner.resources()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    with pytest.raises(ValueError, match='可见范围'):
        runner.resources()
