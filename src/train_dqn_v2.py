"""Online DQN with either epsilon-greedy exploration or noisy dueling heads."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import numpy as np
import torch
from .experiment import Run,seed_all
from .mario_env_v2 import MarioEnv,episode
from .dqn_v2 import Dueling,Replay,ParallelReplay,learn
from .resident_replay import ResidentReplay
from .vector_env import Vector


def exploration(cfg):
    if not cfg.get('noisy_net'):
        return None
    if 'epsilon_steps' in cfg or 'epsilon_end' in cfg:
        raise ValueError('NoisyNet must not use epsilon exploration')
    if cfg.get('num_envs',1)<=1 or cfg['num_envs']!=cfg['train_every']:
        raise ValueError('NoisyNet requires one vector step per update')
    if not isinstance(cfg['actions'],list) or cfg.get('sigma_init',0)<=0:
        raise ValueError('expected explicit actions and a positive sigma_init')
    return cfg['sigma_init']


@torch.no_grad()
def noisy_actions(net,obs):
    # The four actors share one new exploration draw per vector step,
    # including replay prefill. No random action override.
    net.reset_noise()
    return net(torch.as_tensor(obs,device=next(net.parameters()).device)).argmax(1).cpu().numpy()


def train(cfg):
    if cfg['algorithm']!='dqn' or cfg['icm']:
        raise ValueError('expected plain DQN exploration')
    sigma=exploration(cfg)
    job=Run(cfg)
    env=None
    try:
        job.prepare_evaluation()
        n=cfg.get('num_envs',1)
        overlap=cfg.get('overlap_steps',False)
        resident=cfg.get('resident_replay',False)
        if (resident or overlap) and n<=1:
            raise ValueError('optimized DQN requires multiple environments')
        if n>1:
            if n!=cfg['train_every'] or any(v%n for v in (cfg['total_steps'],cfg['learning_starts'],500)):
                raise ValueError('misaligned batched DQN schedule')
            env=Vector(cfg)
        seed_all(cfg)
        rng=np.random.default_rng(cfg['seed'])
        if n==1:
            env=MarioEnv(cfg,cfg['seed'],training=True)
        n_actions=len(cfg['actions']) if n>1 else len(env.actions)
        net=Dueling(cfg['stack_size'],n_actions,sigma).cuda()
        target=deepcopy(net).requires_grad_(False).train(net.noisy)
        opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],eps=cfg['adam_eps'])
        job.init(net)
        novelty=None
        if cfg.get('rnd'):
            from .r3_rnd import LocalRND
            novelty=LocalRND(cfg)
        if n>1:
            replay=ResidentReplay(cfg) if resident else ParallelReplay(cfg)
        else:
            replay=Replay(cfg['replay_capacity'],cfg['stack_size'],cfg['n_step'],cfg['gamma'])
            obs=env.reset()
        if net.noisy or resident:
            job.live.pulse(device=torch.cuda.get_device_name(),exploration='NoisyNet' if net.noisy else 'ε-greedy',
                           warmup=cfg['learning_starts'],interval=cfg['eval_every'],
                           replay_capacity=replay.capacity)
        eps=[]
        scores=[]
        warm=cfg['learning_starts']
        elapsed=0.
        last=time.monotonic()
        next_eval=cfg['eval_every']
        for step in range(n,cfg['total_steps']+1,n):
            update=step>warm and (step-warm)%cfg['train_every']==0
            epsilon=0. if net.noisy else max(cfg['epsilon_end'],1-(1-cfg['epsilon_end'])*(step-1)/cfg['epsilon_steps'])
            if n>1:
                # Only the last frame is stored. Copy it before workers rewrite shared memory.
                frames=env.obs[:,-1:].copy()
                actions=noisy_actions(net,env.obs) if net.noisy else rng.integers(n_actions,size=n)
                if step>warm and not net.noisy:
                    epsilons=np.maximum(cfg['epsilon_end'],1-(1-cfg['epsilon_end'])*(step-n+np.arange(n))/cfg['epsilon_steps'])
                    greedy=rng.random(n)>=epsilons
                    if greedy.any():
                        with torch.no_grad():
                            choices=net(torch.as_tensor(env.obs,device='cuda')).argmax(1).cpu().numpy()
                            actions[greedy]=choices[greedy]
                env.step_async(actions)
                replay.stage(frames,actions)
                # The newest reward cannot occur in this update. Keep the same
                # decisions, RNG draws and n-step indices as the synchronous path.
                if update and overlap:
                    scores.append(learn(net,target,opt,replay.sample(rng,cfg['batch_size'],'cuda'),cfg))
                    job.updates+=1
                r,t,tr,raw,ended,final=env.step_wait()
                if novelty is not None:
                    r=novelty.apply(r,env.obs,env.rnd_active,ended)
                replay.finish(r,t,tr,final)
                job.actions.update(actions.tolist())
                job.frames+=sum(raw)
                for offset,e in enumerate(ended,1):
                    if e:
                        if cfg.get('track_level'):
                            e['decision_at']=step-n+offset
                        eps.append(e)
            else:
                if step<=warm or rng.random()<epsilon:
                    a=int(rng.integers(n_actions))
                else:
                    with torch.no_grad():
                        a=int(net(torch.as_tensor(obs[None],device='cuda')).argmax().item())
                nxt,r,t,tr,info=env.step(a)
                replay.add(obs,a,r,t,tr,nxt)
                job.actions[a]+=1
                job.frames+=info['frames_executed']
                if t or tr:
                    eps.append(episode(info))
                    obs=env.reset()
                else:
                    obs=nxt
            job.step=step
            if update and not overlap:
                scores.append(learn(net,target,opt,replay.sample(rng,cfg['batch_size'],'cuda'),cfg))
                job.updates+=1
            if step%500==0 or step==cfg['total_steps'] or step==warm:
                torch.cuda.synchronize()
                dt=time.monotonic()-last
                stats={'epsilon':1. if step<=warm and not net.noisy else epsilon}
                if novelty is not None:
                    stats.update(rnd_samples=novelty.samples,rnd_updates=novelty.updates,
                                 rnd_loss=novelty.loss,rnd_total_raw=novelty.total)
                if net.noisy:
                    stats['sigma_abs']=net.adv.weight_sigma.detach().abs().mean().item()
                if net.noisy or resident:
                    job.live.data.update(gpu_mib=round(torch.cuda.memory_allocated()/2**20,1),
                                         gpu_peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                                         replay_bytes=replay.memory_bytes())
                if scores:
                    means=torch.stack(scores).mean(0).tolist()
                    if not np.isfinite(means).all():
                        raise FloatingPointError('DQN statistics')
                    stats.update(zip(('q_mean','target_mean','td_loss','grad_norm'),means))
                    scores.clear()
                if step>warm:
                    elapsed+=dt
                details=('Q %.3f · TD 损失 %.4f · ε %.4f'%(stats['q_mean'],stats['td_loss'],epsilon)
                         if 'q_mean' in stats else '在线随机预填 · 尚未更新参数')
                if net.noisy:
                    details=('Q %.3f · TD 损失 %.4f · NoisyNet'%(stats['q_mean'],stats['td_loss'])
                             if 'q_mean' in stats else 'NoisyNet 探索 · 预填回放池')
                job.record(eps,stats,dict(seconds=dt),(step-warm)/elapsed if elapsed else step/(time.monotonic()-job.started),details)
                eps.clear()
                if step>=next_eval or step==cfg['total_steps']:
                    job.dev(net,opt)
                    next_eval+=cfg['eval_every']
                last=time.monotonic()
        assert job.step==sum(job.actions.values())==cfg['total_steps']
        job.complete(net,dict(timed_steps=job.step-warm,timed_updates=job.updates,seconds=elapsed,
                              decisions_per_second=(job.step-warm)/elapsed,
                              replay_capacity=replay.capacity,replay_bytes=replay.memory_bytes(),
                              resident_replay=resident,overlap_steps=overlap,
                              replay_gpu_bytes=replay.table.numel()*replay.table.element_size() if resident else 0,
                              peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    except BaseException as exc:
        job.live.finish('异常',repr(exc))
        raise
    finally:
        if env:
            env.close()
        job.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('config',type=Path)
    train(json.loads(parser.parse_args().config.read_text()))
