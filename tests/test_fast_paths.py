"""The optimized paths must preserve valid n-step samples and independent evaluation."""
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dqn_v2 import ParallelReplay
from src.resident_replay import ResidentReplay
from src.evaluation import GreedyPool, serial
from src.ppo import Policy
from src.dqn_v2 import Dueling, learn
from src.dqn import model_hash
from src.vector_env import Vector


@pytest.mark.parametrize('stack,steps', [(1,1),(4,3),(4,1)])
def test_resident_and_overlap(stack,steps):
    cfg = dict(num_envs=4,replay_capacity=68,stack_size=stack,n_step=steps,gamma=.99,batch_size=64)
    original = ParallelReplay(cfg)
    optimized = ResidentReplay(cfg,'cpu')
    a,b = np.random.default_rng(71),np.random.default_rng(71)
    rng = np.random.default_rng(3)
    for i in range(60):
        frames = rng.integers(0,256,(4,1,84,84),dtype=np.uint8)
        actions = rng.integers(0,7,4)
        end = (np.arange(4)+i)%7==0
        cut = (np.arange(4)+i)%5==0
        rewards = rng.normal(size=4)
        final = [255-x if c else None for x,c in zip(frames,cut)]
        original.add_batch(frames,actions,rewards,end,cut,final)
        optimized.stage(frames,actions)
        if i>steps:
            baseline = original.sample(a,64,'cpu')
            earlier = optimized.sample(b,64,'cpu')
            for x,y in zip(baseline,earlier):
                assert x.dtype==y.dtype and torch.equal(x,y)
        optimized.finish(rewards,end,cut,final)
        assert a.bit_generator.state==b.bit_generator.state
    with pytest.raises(RuntimeError):
        optimized.finish(rewards,end,cut,final)


def test_parallel_episodes_and_recordings(tmp_path):
    torch.set_num_threads(1)
    cfg = dict(algorithm='ppo',env_id='SuperMarioBros-1-2-v0',eval_workers=2,stack_size=4,
               max_episode_steps=8,frame_skip=4,reset_noops=30,record_all=True,stall_steps=1)
    model = Policy(4,7).eval()
    beat = lambda _:None
    pool = GreedyPool(cfg,tmp_path)
    try:
        for seed in (10000,20000):
            with torch.no_grad():
                expected, names = serial(model,cfg,tmp_path,'ref',5,seed,False,beat)
            rows,actual_names = pool.evaluate(model,'batch',5,seed,beat)
            assert names==actual_names
            for ref,row in zip(expected,rows):
                assert (tmp_path/row['video']).stat().st_size>100
                assert row['end_reason']=='decision_time_limit'
                assert len(row['xy_action'])==8
                assert row==dict(ref,video=row['video'])
    finally:
        pool.close()
    assert not any(p.is_alive() for p in pool.procs)


@pytest.mark.skipif(os.environ.get('CHECK_CUDA_REPLAY')!='1', reason='requires a CUDA device')
def test_live_cuda_replay():
    """Compare identical live data and updates across ring wraps with fixed cuDNN kernels."""
    cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/gate1b_dqn.json').read_text())
    cfg.update(replay_capacity=256)
    torch.set_num_threads(1)
    env=Vector(cfg)
    before=(torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark)
    try:
        torch.manual_seed(77)
        # The installed PyTorch rejects gather's backward in strict global mode.
        # Keep the production loss and check equality of both network hashes.
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        a,b=np.random.default_rng(1),np.random.default_rng(1)
        rng=np.random.default_rng(2)
        cpu,gpu=ParallelReplay(cfg),ResidentReplay(cfg)
        left=Dueling(4,2).cuda()
        right=deepcopy(left)
        pairs=[(net,deepcopy(net).requires_grad_(False),torch.optim.Adam(
            net.parameters(),lr=cfg['lr'],eps=cfg['adam_eps'])) for net in (left,right)]
        initial=model_hash(left)
        for i in range(208):
            acts=rng.integers(2,size=4)
            frames=env.obs[:,-1:].copy()
            env.step_async(acts)
            gpu.stage(frames,acts)
            if i>=16:
                early=gpu.sample(a,64,'cuda')
            r,t,tr,_,_,final=env.step_wait()
            cpu.add_batch(frames,acts,r,t,tr,final)
            gpu.finish(r,t,tr,final)
            if i>=16:
                full=cpu.sample(b,64,'cuda')
                for x,y in zip(full,early):
                    assert x.dtype==y.dtype and torch.equal(x,y)
                if i%8==0:
                    for params,batch in zip(pairs,(full,early)):
                        learn(*params,batch,cfg)
        assert a.bit_generator.state==b.bit_generator.state
        assert initial!=model_hash(left)==model_hash(right)
        assert model_hash(pairs[0][1])==model_hash(pairs[1][1])
    finally:
        torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark=before
        env.close()
