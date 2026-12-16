"""Replay already measured development checkpoints. Never update a model or the live run."""
import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from collections import Counter
from pathlib import Path
import sys
import time
import warnings

import imageio.v2 as imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dqn import model_hash
from src.dqn_v2 import Dueling
from src.mario_env_v2 import MarioEnv, episode
from src.ppo import Policy,ppo_action_count

env = None
model = None


def initialize(cfg, policy):
    global env, model
    torch.set_num_threads(1)
    model = policy
    env = MarioEnv(cfg, 10000, training=False)


def reset_at(env, index, seed0=10000):
    """Match the nth draw of the seeded reset stream, without using recorded observations."""
    seed = seed0 + index // 3
    env._env.seed(seed)
    env._rng = np.random.default_rng(seed)
    for _ in range(index % 3):
        env._rng.integers(env.reset_noops + 1)
    return seed, env.reset()


@torch.no_grad()
def greedy(task, infer=None):
    index, video, is_ppo = task
    seed, obs = reset_at(env, index)
    acts = []
    total = 0.
    writer = None
    if index == 0:
        writer = imageio.get_writer(video, fps=60/env.frame_skip, codec='libx264', macro_block_size=1)
        writer.append_data(env.rgb_frame())
    try:
        while True:
            if infer is None:
                scores = model(torch.from_numpy(obs[None]))
                a = int((scores[0] if is_ppo else scores).argmax().item())
            else:
                a = infer(obs)
            acts.append(a)
            obs, r, terminal, truncated, info = env.step(a)
            total += r
            if writer:
                writer.append_data(env.rgb_frame())
            if terminal or truncated:
                break
    finally:
        if writer:
            writer.close()
    assert total == info['episode_raw_reward'] and info['end_reason'] != 'stall'
    return dict(seed=seed, episode=index % 3, raw_return=total, action_counts=dict(Counter(map(str,acts))),
                last_actions=acts[-20:], **episode(info))


def emulator(conn, cfg):
    """Run the environment on CPU, sending only the current pixel stack to the parent."""
    initialize(cfg, None)

    def infer(obs):
        conn.send(obs)
        return conn.recv()

    try:
        while True:
            task = conn.recv()
            if task is None:
                break
            conn.send(greedy(task, infer))
    finally:
        env.close()
        conn.close()


class GPUWorkers:
    """Fork once before CUDA setup. Keep the same single-stack GPU forward as Run.evaluate."""
    def __init__(self, cfg, n):
        ctx = mp.get_context('fork')
        self.workers = {}
        self.cfg = cfg
        for _ in range(n):
            parent, child = ctx.Pipe()
            worker = ctx.Process(target=emulator, args=(child, cfg), daemon=True)
            worker.start()
            child.close()
            self.workers[parent] = worker
        torch.backends.cudnn.benchmark = True

    @torch.no_grad()
    def evaluate(self, policy, tasks, batched=False):
        rows = [None] * len(tasks)
        queue = iter(tasks)
        active = {}

        def submit(conn):
            task = next(queue, None)
            if task is not None:
                active[conn] = task[0]
                conn.send(task)

        for conn in self.workers:
            submit(conn)
        while active:
            ready = list(active) if batched else wait(active, timeout=60)
            if not ready:
                raise TimeoutError('emulator did not respond')
            group = []
            for conn in ready:
                if batched and not conn.poll(60):
                    raise TimeoutError('emulator did not respond')
                msg = conn.recv()
                if isinstance(msg, dict):
                    rows[active.pop(conn)] = msg
                    submit(conn)
                elif batched:
                    group.append((conn, msg))
                else:
                    out = policy(torch.as_tensor(msg[None], device='cuda'))
                    scores = out[0][0] if self.cfg['algorithm']=='ppo' else out[0]
                    conn.send(int(scores.argmax().item()))
            if group:
                frames = np.stack([obs for _, obs in group])
                out = policy(torch.as_tensor(frames, device='cuda'))
                scores = out[0] if self.cfg['algorithm']=='ppo' else out
                for (conn, _), action in zip(group, scores.argmax(1).tolist()):
                    conn.send(action)
        return rows

    def close(self):
        for conn in self.workers:
            try:
                conn.send(None)
            except OSError:
                pass
            conn.close()
        for worker in self.workers.values():
            worker.join(2)
            if worker.is_alive():
                worker.terminate()
                worker.join()


def reference(folder, step):
    label = 'dev_%09d' % step
    result = json.loads((folder/(label+'.json')).read_text())
    previous = None
    with (folder/'events.jsonl').open() as stream:
        for line in stream:
            e = json.loads(line)
            if e['type']=='evaluation' and e['label']==label:
                assert previous['type']=='update' and previous['step']==step
                return result, e['time'] - previous['time']
            previous=e
    raise ValueError('no historical assessment: '+label)


def compare(rows, ref):
    assert len(rows)==len(ref['episodes'])
    return {str(i+1):[k for k in r if r[k]!=old[k]] for i,(r,old) in
            enumerate(zip(rows,ref['episodes'])) if r!=old}


def read_model(folder, step):
    ckpt = torch.load(str(folder/('policy_%09d.pt'%step)),map_location='cpu')
    cfg = ckpt['config']
    net = (Policy(cfg['stack_size'],ppo_action_count(cfg)) if cfg['algorithm']=='ppo'
           else Dueling(cfg['stack_size'],len(cfg['actions']),cfg.get('sigma_init') if cfg.get('noisy_net') else None))
    net.load_state_dict(ckpt['model'])
    assert model_hash(net)==ckpt['model_hash'] and step==ckpt['step']
    return net.eval(),cfg


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('steps',type=int,nargs='+')
    parser.add_argument('--algo',choices=['ppo','dqn'],default='ppo')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=15)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--batched',action='store_true',help='Group active GPU requests, changing forward batch size')
    args=parser.parse_args()
    if args.batched and args.device != 'cuda':
        parser.error('--batched requires --device cuda')
    if args.workers < 1 or len(set(args.steps)) != len(args.steps):
        parser.error('use positive workers and distinct checkpoints')
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    warnings.simplefilter('ignore',DeprecationWarning)
    folder=ROOT/'runs'/('exp_gate1a_ppo_seed0' if args.algo=='ppo' else 'exp_gate1b_dqn_seed0')
    gpu = None
    try:
        if args.device == 'cuda':
            cfg = json.loads((folder/'config.json').read_text())
            gpu = GPUWorkers(cfg, args.workers)
        benchmark(args, folder, gpu)
    finally:
        if gpu:
            gpu.close()


def benchmark(args, folder, gpu):
    for step in args.steps:
        policy,cfg=read_model(folder,step)
        ref,historical=reference(folder,step)
        assert ref['model_hash']==model_hash(policy) and ref['mode']=='argmax'
        video=str(args.out/('%09d.mp4'%step))
        tasks = [(i,video,args.algo=='ppo') for i in range(ref['summary']['n'])]
        if gpu:
            assert cfg == gpu.cfg
            policy.cuda()
        start=time.perf_counter()
        if gpu:
            rows = gpu.evaluate(policy, tasks, args.batched)
        else:
            with mp.get_context('fork').Pool(args.workers,initialize,(cfg,policy)) as workers:
                rows=workers.map(greedy,tasks,chunksize=1)
        duration=time.perf_counter()-start
        assert model_hash(policy) == ref['model_hash']
        diff=compare(rows,ref)
        report=dict(step=step,workers=args.workers,hash=ref['model_hash'],historical_s=historical,
                    elapsed_s=duration,device=args.device,differences=diff,n=len(rows),
                    wins=sum(e['flag_get'] for e in rows),expected_wins=ref['summary']['wins'])
        if args.batched:
            report['batched'] = True
        print(json.dumps(report),flush=True)
        (args.out/('%09d.json'%step)).write_text(json.dumps(dict(report,episodes=rows),indent=2))


if __name__=='__main__':
    main()
