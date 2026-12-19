"""One independent online run. Only dev checkpoints enter frozen evaluation."""
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch

from .ppo import gae
from .r4 import digest, progress, read, schedule, write
from .r4_env import WorldVector
from .r4_eval import Evaluator
from .r4_ppo import Intrinsic, decide, initial, optimize, policy, reset_state


def fingerprint(net):
    sha = hashlib.sha256()
    for x in net.parameters():
        sha.update(x.detach().cpu().numpy().tobytes())
    return sha.hexdigest()


@torch.no_grad()
def collect(net, vec, b, device, state, step):
    t, n = b['rollout_steps'], b['num_envs']
    obs = np.empty((t, *vec.obs.shape), np.uint8)
    a = np.empty((t, n), np.int64)
    rew, old, values = [np.empty((t, n), np.float32) for _ in range(3)]
    term, cut = [np.empty((t, n), bool) for _ in range(2)]
    idle = np.zeros((t, n), np.int32)
    states = None if state is None else tuple(torch.empty((t, n, x.size(-1)), device=device) for x in state)
    cuts, rows, levels, first = [], {}, Counter(), {}
    frames = 0
    for i in range(t):
        obs[i] = vec.obs
        if states is not None:
            for x, y in zip(states, state):
                x[i] = y[0]
        logits, value, post = decide(net, torch.as_tensor(obs[i], device=device), state)
        logp = logits.log_softmax(-1)
        act = torch.multinomial(logp.exp(), 1)
        a[i], values[i], old[i] = torch.cat([act.float(), value[:,None], logp.gather(1, act)], 1).cpu().numpy().T
        rew[i], term[i], cut[i], details, finals = vec.step(a[i])
        for j, (level, calls, stall, clear, row) in enumerate(details):
            frames += calls
            levels[level] += 1
            idle[i,j] = stall
            if clear:
                first.setdefault(level, step+i*n+j+1)
            if row:
                rows[i,j] = dict(row, slot=j, step=step+i*n+j+1)
            if cut[i,j]:
                memory = None if post is None else tuple(x[:,j:j+1].clone() for x in post)
                cuts.append((i, j, finals[j], memory))
        state = reset_state(post, term[i] | cut[i])
    nv = np.empty_like(values)
    nv[:-1] = values[1:]
    # Also bootstraps the last pre-curriculum observations before reassigning slots.
    nv[-1] = decide(net, torch.as_tensor(vec.obs, device=device), state)[1].cpu().numpy()
    for k in range(0, len(cuts), 256):
        ii, jj, xs, memories = zip(*cuts[k:k+256])
        h = None if state is None else tuple(torch.cat(z, 1) for z in zip(*memories))
        nv[list(ii), list(jj)] = decide(net, torch.as_tensor(np.stack(xs), device=device), h)[1].cpu().numpy()
    return (obs, a, old, rew, values, nv, term, cut, idle, states, state, rows, levels, first, frames)


def checkpoint(net, path, index):
    dest = path / ('round-%04d.pt' % index)
    temp = dest.with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k,v in net.state_dict().items()}, str(temp), pickle_protocol=2)
    temp.replace(dest)
    return dict(file=dest.name, sha256=digest(dest), rollout=index)


def append(file, rows):
    with file.open('a') as f:
        for x in rows:
            f.write(json.dumps(x, allow_nan=False)+'\n')


def train(path, cfg, job, device='cuda'):
    b, e = cfg['base'].copy(), cfg['evaluation']
    stride = b['num_envs']*b['rollout_steps']
    assert b['total_steps'] == stride*b['rollouts']
    plan = list(schedule(cfg, job))
    assert len(plan) == b['rollouts']
    status = dict(id=job['id'], step=0, budget=b['total_steps'], updates=0, frames=0, dev=[],
                  levels=Counter(), first={}, ends=Counter(), cuts=0, train_seconds=0., dev_seconds=0.,
                  intrinsic=0., repeat=0., idle100=0., capped=0, episodes=0)
    progress(path, status, phase='初始化')
    torch.set_num_threads(1)
    with closing(WorldVector(cfg)) as vec, closing(Evaluator(cfg, job)) as evaluator:
        torch.manual_seed(cfg['training_seed'])
        net = policy(job, b).to(device)
        init = fingerprint(net)
        write(path/'run.json', dict(job=job, seed=cfg['training_seed'], initial_hash=init, host=platform.node(),
                                    python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                                    gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), device=device,
                                    name=torch.cuda.get_device_name(0) if device=='cuda' else 'cpu'))
        opt = torch.optim.Adam(net.parameters(), lr=b['lr_linear'][0], eps=b['adam_eps'])
        bonus = Intrinsic(cfg, job, device) if job['exploration'] != 'none' else None
        state = initial(net, b['num_envs'], device)
        best, score = None, None
        for index, tasks in enumerate(plan, 1):
            start = time.monotonic()
            if tasks != vec.tasks:
                # Only C ever switches a live slot. It has no memory or intrinsic state.
                assert index == 1 or (state is None and bonus is None)
                status['cuts'] += vec.assign(tasks, index)
            (obs, act, old, reward, values, nv, term, cut, idle, states, state,
             rows, levels, first, frames) = collect(net, vec, b, device, state, status['step'])
            ends = term | cut
            extra = {}
            if bonus:
                amount, extra = bonus.apply(obs, vec.obs, ends, idle, rows)
                reward += amount/b['reward_scale']
                for name in ('intrinsic','repeat','idle100'):
                    status[name] += extra.get(name, 0.)
                status['capped'] += sum(r['intrinsic'] >= cfg['curiosity']['cap_raw_per_episode']-1e-6 for r in rows.values())
            adv, ret = gae(reward, values, nv, term, cut, b['gamma'], b['gae_lambda'])
            batch = [torch.as_tensor(x.reshape(stride,*x.shape[2:]), device=device) for x in (obs, act, old, adv, ret)]
            lr0, lr1 = b['lr_linear']
            lr = lr0+(lr1-lr0)*(index-1)/max(1, b['rollouts']-1)
            opt.param_groups[0]['lr'] = lr
            if status['step'] >= b['ent_change_step']:
                b['ent_coef'] = b['ent_coef_after']
            metrics, updates = optimize(net, opt, batch, b, states, ends)
            del batch, states
            duration = time.monotonic()-start
            status['updates'] += updates
            status['train_seconds'] += duration
            status['frames'] += frames
            status['episodes'] += len(rows)
            status['levels'].update(levels)
            status['ends'].update(r['end_reason'] for r in rows.values())
            for level, at in first.items():
                status['first'].setdefault(level, at)
            status.update(rollout=index, step=index*stride, sps=round(index*stride/status['train_seconds'], 1))
            status['train_left_s'] = round((b['total_steps']-status['step'])/status['sps'])
            append(path/'episodes.jsonl', rows.values())
            append(path/'metrics.jsonl', [dict(metrics, **extra, rollout=index, step=index*stride, lr=lr,
                    ent_coef=b['ent_coef'], seconds=duration, actions=np.bincount(act.ravel(), minlength=8).tolist(),
                    updates=updates, frames=frames, levels=levels, schedule=tasks, schedule_cuts=status['cuts'])])
            progress(path, status, phase='训练')
            if index % e['dev_rollout_period'] == 0:
                last = checkpoint(net, path, index)
                report = evaluator.run(path, status, 'dev-%04d'%index, last, False)
                counts = report['counts']['argmax']
                key = (sum(counts.values()), min(counts.values()), -index)
                if score is None or key > score:
                    score, best = key, last
                status['dev_seconds'] += report['seconds']
                status['dev'].append(dict(rollout=index, counts=counts))
                progress(path, status, phase='训练', best_rollout=best['rollout'])
                print(job['id'], index, counts, status['sps'], flush=True)
        assert status['updates'] == b['total_steps']*b['epochs']//b['batch_size']
        assert last['rollout'] == b['rollouts'] and init != fingerprint(net)
        write(path/'trained.json', dict(last=last, best=best))
        progress(path, status, phase='等待八组锁定')


def evaluate(path, cfg, job, lock):
    if read(path/'trained.json') != lock:
        raise ValueError('model lock mismatch')
    status = read(path/'progress.json')
    torch.set_num_threads(1)
    with closing(Evaluator(cfg, job)) as evaluator:
        for label in cfg['evaluation']['weights']:
            report = evaluator.run(path, status, label, lock[label], True)
            progress(path, status, **{label:report['counts']})
    progress(path, status, phase='完成')
    write(path/'completion.json', dict(locked=lock, finished=time.time()))


if __name__ == '__main__':
    path = Path(sys.argv[1])
    root = path.parent
    cfg = read(root/'config.json')
    job = next(x for x in cfg['jobs'] if x['id']==path.name)
    if sys.argv[2] == 'train':
        train(path, cfg, job)
    elif sys.argv[2] == 'final':
        evaluate(path, cfg, job, read(root/'locked.json')[path.name])
    else:
        raise ValueError(sys.argv[2])
