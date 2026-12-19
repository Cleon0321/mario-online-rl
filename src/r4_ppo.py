"""Pixel policies, sequence minibatches and frozen-rollout intrinsic rewards."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from . import ppo, r3_rnd


class Memory(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.body = ppo.encoder(4)
        h = b['recurrent']['hidden']
        self.lstm = nn.LSTM(512, h)
        self.actor = nn.Linear(h, len(b['actions']))
        self.critic = nn.Linear(h, 1)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, .01 if m is self.actor else 1. if m is self.critic else 2**.5)
                nn.init.zeros_(m.bias)

    def sequence(self, obs, state, ends):
        """[time, env, ...]. Reset AFTER an episode's last action, including time cuts."""
        t, n = obs.shape[:2]
        x = self.body(obs.flatten(0, 1).float()/255).reshape(t, n, -1)
        parts, start = [], 0
        for end in np.flatnonzero(ends.any(axis=1)).tolist() + [t]:
            stop = min(t, end+1)
            if stop > start:
                out, state = self.lstm(x[start:stop], state)
                parts.append(out)
            if end < t:
                state = reset_state(state, ends[end])
            start = stop
        y = torch.cat(parts).flatten(0, 1)
        return self.actor(y), self.critic(y).squeeze(-1), state


def policy(job, b):
    if job['model'] == 'cnn':
        return ppo.Policy(4, ppo.ppo_action_count(b))
    if job['model'] == 'cnn_lstm':
        return Memory(b)
    raise ValueError(job)


def initial(net, n, device):
    if isinstance(net, Memory):
        return tuple(torch.zeros(1, n, net.lstm.hidden_size, device=device) for _ in range(2))


def reset_state(state, ends):
    if state is not None:
        keep = torch.as_tensor(~ends, device=state[0].device)[None, :, None]
        return tuple(x*keep for x in state)


def decide(net, x, state):
    if state is None:
        return (*net(x), None)
    y, state = net.lstm(net.body(x.float()/255).unsqueeze(0), state)
    return net.actor(y[0]), net.critic(y[0]).squeeze(-1), state


def optimize(net, opt, batch, b, states, ends):
    if states is None:
        return ppo.optimize(net, opt, batch, b)
    obs, a, old, adv, ret = batch
    t, n = ends.shape
    spec = b['recurrent']
    length, count = spec['sequence_steps'], spec['sequences_per_minibatch']
    burn = min(length, spec['burn_in_max'])
    assert t % length == 0 and length*count == b['batch_size'] and t*n % b['batch_size'] == 0
    # Batch indices are shuffled whole sequences. No burn-in losses.
    stats = []
    for _ in range(b['epochs']):
        for group in torch.randperm(t*n//length).split(count):
            ids = group.numpy()
            start, slot = (ids//n)*length, ids % n
            times = start + np.arange(length)[:, None]
            j = torch.as_tensor((times*n + slot).ravel(), device=obs.device)
            with torch.no_grad():
                prior = np.maximum(start-burn, 0)
                state = tuple(x[prior, slot].unsqueeze(0) for x in states)
                active = np.flatnonzero(start > 0)
                if len(active) and burn:
                    bt = prior[active] + np.arange(burn)[:, None]
                    bs = slot[active]
                    hist = obs[torch.as_tensor(bt*n+bs, device=obs.device)]
                    _, _, warm = net.sequence(hist, tuple(x[:, active] for x in state), ends[bt, bs])
                    for x, y in zip(state, warm):
                        x[:, active] = y
            logits, values, _ = net.sequence(obs[j].reshape(length, count, 4, 84, 84), state, ends[times, slot])
            dist = Categorical(logits=logits, validate_args=False)
            logratio = dist.log_prob(a[j])-old[j]
            ratio = logratio.exp()
            clipped = ratio.clamp(1-b['clip'], 1+b['clip'])
            z = (adv[j]-adv[j].mean())/(adv[j].std(unbiased=False)+1e-8)
            pg = -torch.minimum(z*ratio, z*clipped).mean()
            vf = .5*(ret[j]-values).square().mean()
            entropy = dist.entropy().mean()
            opt.zero_grad(set_to_none=True)
            (pg+b['vf_coef']*vf-b['ent_coef']*entropy).backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), b['grad_clip'], error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                stats.append(torch.stack((pg, vf, entropy, (ratio-1-logratio).mean(),
                                          (ratio != clipped).float().mean(), norm)))
    scores = torch.stack(stats).mean(0).tolist()
    if not np.isfinite(scores).all():
        raise FloatingPointError('nonfinite PPO statistics')
    return dict(zip(('policy_loss','value_loss','entropy','approx_kl','clipfrac','grad_norm'), scores)), len(stats)


def key(frame):
    return (cv2.resize(frame, (21, 21), interpolation=cv2.INTER_AREA)//16).tobytes()


class Intrinsic:
    def __init__(self, cfg, job, device):
        self.kind = job['exploration']
        assert self.kind in ('noveld', 'rnd')
        self.device, self.s = device, cfg['curiosity']
        seed = self.s['predictor_seed_offset']+cfg['training_seed']
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.target = r3_rnd.encoder(False).requires_grad_(False).eval().to(device)
            self.predict = r3_rnd.encoder(True).to(device)
        self.rng = np.random.default_rng(seed)
        self.opt = torch.optim.Adam(self.predict.parameters(), lr=self.s['predictor_lr'])
        self.samples, self.error_sum = 0, 0.
        n = cfg['base']['num_envs']
        self.spent = np.zeros(n)
        self.visited = [set() for _ in range(n)]

    def error(self, frames):
        x = frames[:, None].float()/255
        return (self.predict(x)-self.target(x)).square().mean(1)

    def apply(self, obs, last, ends, idle, rows):
        # Shift in time only, never across slots. Auto-reset screens are excluded.
        frames = np.concatenate([obs[:, :, -1], last[None, :, -1]])
        frames[:, :, :12] = 0
        valid = np.flatnonzero(~ends.ravel())
        amount = np.zeros(ends.shape, np.float32)
        if not len(valid):
            for row in rows.values():
                row['intrinsic'] = float(self.spent[row['slot']])
                self.spent[row['slot']] = 0.
                self.visited[row['slot']].clear()
            return amount, {}
        batch = self.s['batch_size']
        x = torch.as_tensor(frames.reshape(-1, 84, 84), device=self.device)
        with torch.no_grad():
            errors = torch.cat([self.error(z) for z in x.split(batch)]).cpu().numpy().reshape(frames.shape[:2])
        new = errors[1:].ravel()[valid]
        mean = self.error_sum/self.samples if self.samples else float(new.mean())
        norm = np.clip(errors/max(mean, self.s['scale_floor']), 0, self.s['norm_clip'])
        self.error_sum += new.sum(dtype=np.float64).item()
        self.samples += len(new)
        if not np.isfinite(self.error_sum):
            raise FloatingPointError('RND')
        repeat = stale = 0.
        for i, j in np.ndindex(ends.shape):
            seen = self.visited[j]
            if ends[i, j]:
                rows[i, j]['intrinsic'] = float(self.spent[j])
                self.spent[j] = 0.
                seen.clear()
                continue
            if not seen:
                seen.add(key(frames[i, j]))
            k = key(frames[i+1, j])
            bonus = float(norm[i+1, j])
            if self.kind == 'noveld':
                bonus = 0. if k in seen else max(0., bonus-self.s['noveld_alpha']*norm[i, j])
            bonus = min(bonus*self.s['raw_multiplier'], self.s['cap_raw_per_episode']-self.spent[j])
            amount[i, j] = bonus
            self.spent[j] += bonus
            repeat += bonus if k in seen else 0.
            stale += bonus if idle[i, j] >= 100 else 0.
            seen.add(k)
        # One independent shuffle, after all rewards have been computed.
        ids = torch.as_tensor(self.rng.permutation(valid)+ends.shape[1], device=self.device)
        for idx in ids.split(batch):
            self.opt.zero_grad(set_to_none=True)
            loss = self.error(x[idx]).mean()
            loss.backward()
            self.opt.step()
        return amount, dict(intrinsic=float(amount.sum()), repeat=float(repeat), idle100=float(stale),
                            rnd_denominator=mean, rnd_mse=float(new.mean()), rnd_loss=loss.item())
