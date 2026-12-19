"""Independent native-reward episodes. Only pixel stacks cross the inference boundary."""
from collections import Counter
import multiprocessing as mp
import traceback

import imageio.v2 as imageio
import numpy as np
import torch

from .mario_env_v2 import MarioEnv, episode


def route_hint(info,trace):
    """Review aid for 1-2 recordings only. Never a policy input or a win signal."""
    if info.get('level_changes') or info.get('level_missing'):
        return 'level_review'
    if info['flag_get']:
        return 'flag_get'
    if len(trace)>=100 and info['end_reason']=='game_timeout':
        tail=trace[-100:]
        xs=[p[0] for p in tail]
        if max(xs)-min(xs)<32:
            if info['max_x']>=3000 or sum(p[1]>=210 for p in tail)>=75:
                return 'roof_or_warp_review'
            return 'stall_review'
    return info['end_reason']


def route_metrics(info,trace,actions):
    """Conservative video triage proxies. Destination and pipe entry need review."""
    changes=info['level_changes']
    before=trace[:changes[0][0]-1] if changes else trace
    # Only underground coordinates belong to the warp area. Above-ground jumps
    # after the side pipe otherwise trigger false positives near the flag.
    exit_index=next((k for k in range(1,len(before))
                     if 2550<before[k-1][0]<2720 and 2800<before[k][0]<2900
                     and before[k-1][1]<200 and before[k][0]-before[k-1][0]>180),None)
    if exit_index is not None:
        before=before[:exit_index]
    roof=drop=pipe_down=False
    previous=None
    for x,y,a in before:
        # The recorded position follows the action. Use the prior observation for down.
        if drop and previous and 2800<=previous[0]<=3080 and 65<=previous[1]<=140:
            pipe_down |= actions[a]==['down']
        roof |= x>=2700 and y>=245
        drop |= roof and 2800<=x<=3080 and 65<=y<=165
        previous=(x,y)
    if exit_index is None and changes and drop and previous and 2800<=previous[0]<=3080 and 65<=previous[1]<=140:
        pipe_down |= actions[trace[changes[0][0]-1][2]]==['down']
    tail=before[-100:]
    wall=(exit_index is None and not changes and info['end_reason']=='game_timeout' and len(tail)==100
          and min(t[0] for t in tail)>=3000 and np.ptp([t[0] for t in tail])<32
          and sum(t[1]>=210 for t in tail)>=75)
    target=next(('%d-%d'%(w,s) for _,_,w,s in changes if w in (2,3,4) and s==1),None)
    return dict(roof=roof,drop=drop,pipe_down=pipe_down,wall=bool(wall),target=target)


def play(env, cfg, path, index, label, seed0, choose, parallel=False):
    seed, offset = seed0 + index//3, index%3
    panel=cfg.get('test_panel') if label in ('last','best') else None
    if panel:
        seed=panel[index//3][0]
    if parallel:
        obs = env.reset(seed, skip_reset_draws=offset)
    else:
        obs = env.reset(seed if offset==0 else None)
    if panel and env.reset_frames!=panel[index//3][offset+1]:
        raise ValueError('R3 test opening does not match the locked panel')
    clip = label+'.mp4' if index==0 else '%s_ep%02d.mp4'%(label,index+1)
    record_all = cfg.get('record_all',False)
    rec = None
    acts, trace = [], []
    capture = cfg.get("course") and label=="last" and index==0
    if cfg.get("course"):
        coins=int(env._raw_env.unwrapped._get_info()["coins"])
        collected=0
        samples=[]
    total = 0.
    try:
        if index==0 or record_all:
            options = {'ffmpeg_params':['-threads','2']} if parallel and record_all else {}
            rec = imageio.get_writer(str(path/clip), fps=60/cfg['frame_skip'],
                                     codec='libx264', macro_block_size=1, **options)
            rec.append_data(env.rgb_frame())
        while True:
            action = choose(obs)
            if capture and len(acts) in (0, 10, 25, 40, 60, 100, 150, 200, 250, 350, 450, 600):
                samples.append((len(acts),obs.copy(),action))
            acts.append(action)
            obs, reward, terminal, truncated, info = env.step(action)
            total += reward
            if cfg.get("course"):
                now=int(info["coins"])
                collected+=(now-coins)%100
                coins=now
            if record_all:
                trace.append([int(info['x_pos']),int(info['y_pos']),action])
            if rec:
                rec.append_data(env.rgb_frame())
            if terminal or truncated:
                break
    finally:
        if rec:
            rec.close()
    assert info['end_reason']!='stall' and total==info['episode_raw_reward']
    row = dict(seed=seed, episode=offset, raw_return=total, action_counts=Counter(acts),
               last_actions=acts[-20:], **episode(info))
    if cfg.get("course"):
        row.update(coins=collected, game_time_left=int(info["time"]))
        if capture:
            steps,states,targets=zip(*samples)
            np.savez_compressed(path/"inputs.npz",steps=steps,states=states,actions=targets)
    if record_all:
        row.update(video=clip, route_hint=route_hint(info,trace), xy_action=trace)
        if cfg.get('track_level'):
            row['route']=route_metrics(info,trace,env.actions)
    return row


def scores(model, cfg, pixels):
    device = next(model.parameters()).device
    output = model(torch.as_tensor(pixels, device=device))
    return output[0] if cfg['algorithm']=='ppo' else output


def serial(model, cfg, path, label, n, seed0, sample, beat):
    # Sample evaluation consumes one continuous RNG stream in original episode order.
    rng = np.random.default_rng(seed0+123456)
    env = MarioEnv(cfg,seed0,training=False)
    rows = []

    def choose(obs):
        logits = scores(model,cfg,obs[None])[0]
        beat('独立评估 · %s · 第 %d/%d 局'%(label,len(rows)+1,n))
        if sample:
            return int(rng.choice(len(logits),p=logits.softmax(-1).cpu().numpy()))
        return int(logits.argmax().item())

    try:
        for i in range(n):
            rows.append(play(env,cfg,path,i,label,seed0,choose))
        return rows,env.actions
    finally:
        env.close()


def _worker(conn, slot, cfg, path):
    env = None
    def choose(obs):
        slot[:] = obs
        conn.send(None)
        action = conn.recv()
        if action is None:
            raise EOFError()
        return action

    try:
        torch.set_num_threads(1)
        env = MarioEnv(cfg,10000,training=False)
        conn.send(env.actions)
        while True:
            task = conn.recv()
            if task is None:
                break
            conn.send(play(env,cfg,path,*task,choose,parallel=True))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send(traceback.format_exc())
    finally:
        if env:
            env.close()
        conn.close()


class GreedyPool:
    """Long-lived CPU emulators, started before CUDA. One GPU forward per active batch."""
    def __init__(self, cfg, path):
        if torch.cuda.is_initialized():
            raise RuntimeError('start evaluation workers before initializing CUDA')
        self.cfg = cfg
        ctx = mp.get_context('fork')
        n = cfg['eval_workers']
        shape = (n,cfg['stack_size'],84,84)
        self.buffer = ctx.RawArray('B',int(np.prod(shape)))
        self.obs = np.frombuffer(self.buffer,dtype=np.uint8).reshape(shape)
        self.procs, self.conns = [], []
        try:
            for slot in self.obs:
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker,args=(child,slot,cfg,path),daemon=True)
                proc.start()
                child.close()
                self.procs.append(proc)
                self.conns.append(parent)
            for conn in self.conns:
                self.actions = self._receive(conn)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _receive(conn):
        if not conn.poll(90):
            raise TimeoutError('evaluation worker did not respond')
        value = conn.recv()
        if isinstance(value,str):
            raise RuntimeError(value)
        return value

    @torch.no_grad()
    def evaluate(self, model, label, n, seed0, beat):
        rows = [None]*n
        remaining = iter(range(n))
        running = {}
        done = 0

        def submit(slot):
            index = next(remaining,None)
            if index is not None:
                running[slot] = index
                self.conns[slot].send((index,label,seed0))

        for slot in range(len(self.conns)):
            submit(slot)
        while running:
            ready = []
            for slot in list(running):
                result = self._receive(self.conns[slot])
                if result is None:
                    ready.append(slot)
                else:
                    rows[running.pop(slot)] = result
                    done += 1
                    submit(slot)
            if ready:
                actions = scores(model,self.cfg,self.obs[ready]).argmax(1).tolist()
                for slot,action in zip(ready,actions):
                    self.conns[slot].send(action)
            beat('并行独立评估 · %s · 已完成 %d/%d 局'%(label,done,n))
        return rows,self.actions

    def close(self):
        for conn in self.conns:
            try:
                conn.send(None)
            except OSError:
                pass
            conn.close()
        for proc in self.procs:
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
                proc.join()
