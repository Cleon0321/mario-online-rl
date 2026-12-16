import numpy as np
import torch
from src.dqn import QNetwork, Replay, learn, model_hash, td_target


def test_terminal_and_time_limit_bootstrap():
    values = td_target(torch.tensor([1., 1.]), torch.tensor([True, False]),
                       torch.tensor([10., 10.]), .99)
    assert torch.allclose(values, torch.tensor([1., 10.9]))


def test_replay_wrap_and_restore():
    replay = Replay(3)
    for i in range(5):
        replay.add(np.full((4,84,84), i, np.uint8), i, float(i),
                   np.full((4,84,84), i+1, np.uint8), i % 2 == 0)
    restored = Replay(3); restored.load_state_dict(replay.state_dict())
    a = replay.sample(64, np.random.default_rng(7), 'cpu')
    b = restored.sample(64, np.random.default_rng(7), 'cpu')
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    obs, actions, rewards, nxt, done = a
    assert set(actions.tolist()) == {2,3,4}
    assert torch.equal(nxt, obs+1)
    assert torch.equal(actions, rewards.long())


def test_bellman_update_and_frozen_target():
    torch.set_num_threads(2); torch.manual_seed(3)
    online, target = QNetwork(), QNetwork()
    target.load_state_dict(online.state_dict()); target.requires_grad_(False)
    before, target_before = model_hash(online), model_hash(target)
    batch = (torch.randint(0,256,(8,4,84,84),dtype=torch.uint8),
             torch.arange(8)%7, torch.ones(8),
             torch.randint(0,256,(8,4,84,84),dtype=torch.uint8),
             torch.zeros(8,dtype=torch.bool))
    result = learn(online,target,torch.optim.Adam(online.parameters(),lr=1e-4),batch,.99,10.)
    assert result['grad_norm'] > 0
    assert before != model_hash(online)
    assert target_before == model_hash(target)
    assert all(p.grad is None for p in target.parameters())
