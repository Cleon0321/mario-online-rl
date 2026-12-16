"""Online one-step DQN. No demonstration or supervised action-label path."""
import hashlib
import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, actions=7):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, actions))

    def forward(self, x):
        return self.layers(x.float() / 255.0)


def model_hash(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Replay:
    """Uniform replay of this run's live interactions; no imported experience."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.pos = self.size = 0
        self.obs = np.empty((capacity, 4, 84, 84), dtype=np.uint8)
        self.next_obs = np.empty_like(self.obs)
        self.actions = np.empty(capacity, np.int64)
        self.rewards = np.empty(capacity, np.float32)
        self.terminals = np.empty(capacity, np.bool_)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.actions[i], self.rewards[i], self.terminals[i] = action, reward, terminated
        self.pos = (i + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, rng, device):
        indices = rng.integers(self.size, size=batch_size)
        return tuple(torch.as_tensor(a[indices], device=device) for a in
                     (self.obs, self.actions, self.rewards, self.next_obs, self.terminals))

    def state_dict(self):
        return dict(capacity=self.capacity, pos=self.pos, size=self.size,
                    **{k: getattr(self, k)[:self.size] for k in
                       ('obs', 'next_obs', 'actions', 'rewards', 'terminals')})

    def load_state_dict(self, state):
        assert self.capacity == state['capacity']
        self.size, self.pos = state['size'], state['pos']
        for k in ('obs', 'next_obs', 'actions', 'rewards', 'terminals'):
            getattr(self, k)[:self.size] = state[k]


def td_target(rewards, terminals, next_values, gamma):
    # External time limits retain bootstrap; only environment terminal cuts it.
    return rewards + gamma * (~terminals).float() * next_values


def learn(online, target, optimizer, batch, gamma, grad_clip):
    obs, actions, rewards, next_obs, terminals = batch
    q = online(obs).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        y = td_target(rewards, terminals, target(next_obs).max(1).values, gamma)
    loss = nn.functional.smooth_l1_loss(q, y)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite TD loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(online.parameters(), grad_clip)
    if not torch.isfinite(norm):
        raise FloatingPointError('Non-finite gradient')
    optimizer.step()
    return dict(loss=loss.item(), q_mean=q.detach().mean().item(),
                target_mean=y.mean().item(), td_abs=(q.detach()-y).abs().mean().item(),
                grad_norm=norm.item())
