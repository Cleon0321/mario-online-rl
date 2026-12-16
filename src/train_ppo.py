"""PPO launch. No load path for previous policies or interaction buffers."""
import argparse
import json
from pathlib import Path
import time
import torch
from .experiment import Run,seed_all,BudgetExpired
from .vector_env import Vector
from .actors import Actors
from .ppo import Policy,collect,optimize,ppo_action_count
from .ppo_queue import wait_for_ppo


def rollout_plan(cfg):
    """Use exact evaluation boundaries when requested, avoiding tiny trailing batches."""
    n=cfg['num_envs']
    limit=n*cfg['rollout_steps']
    step=0
    while step<cfg['total_steps']:
        stop=cfg['total_steps']
        if cfg.get('align_eval'):
            assert cfg['eval_every']%n==0
            stop=min(stop,(step//cfg['eval_every']+1)*cfg['eval_every'])
        remaining=stop-step
        current=min(limit,remaining)
        if cfg.get('align_eval') and limit<remaining<limit+limit//2:
            current=(remaining//(2*n))*n
        yield current
        step+=current


def entropy_weight(cfg,step):
    if 'ent_change_step' in cfg and step>=cfg['ent_change_step']:
        return cfg['ent_coef_after']
    return cfg['ent_coef']


def last_lr_start(cfg):
    if cfg.get('align_eval'):
        return sum(list(rollout_plan(dict(cfg,total_steps=cfg['lr_steps'])))[:-1])
    batch=cfg['num_envs']*cfg['rollout_steps']
    return ((cfg['lr_steps']-1)//batch)*batch


def train(cfg):
    if cfg['algorithm']!='ppo' or cfg['icm']:
        raise ValueError('expected pixel-only PPO baseline')
    n_actions=ppo_action_count(cfg)
    batch_n=cfg['num_envs']*cfg['rollout_steps']
    assert cfg['total_steps']%cfg['num_envs']==0 and cfg['total_steps']>batch_n
    job=Run(cfg)
    vec=None
    finalizing=False
    try:
        if cfg.get('after_run'):
            wait_for_ppo(job)
        job.prepare_evaluation()
        vec=(Actors if cfg.get('local_actors') else Vector)(cfg)
        seed_all(cfg)
        model=Policy(cfg['stack_size'],n_actions).cuda()
        opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],eps=1e-5)
        job.init(model)
        sampling=training=0.
        measured=timed_updates=0
        next_eval=cfg['eval_every']
        plan=list(rollout_plan(cfg))
        last_start=last_lr_start(cfg)
        for i,current in enumerate(plan):
            steps=current//cfg['num_envs']
            lr=cfg['lr']+(cfg['lr_end']-cfg['lr'])*min(1,job.step/max(1,last_start))
            opt.param_groups[0]['lr']=lr
            def pulse(done):
                job.beat(('预热 · ' if i==0 else '')+'16 环境在线采样 · 第 %d 轮'%(i+1),job.step+done)
            start=time.monotonic()
            if cfg.get('local_actors'):
                batch,eps,frames,counts=vec.collect(model,pulse,'cuda',steps)
            else:
                batch,eps,frames,counts=collect(model,vec,dict(cfg,rollout_steps=steps),pulse,'cuda')
            assert len(batch[0])==current==int(counts.sum())
            for e in eps:
                if 'rollout_offset' in e:
                    e['decision_at']=job.step+e.pop('rollout_offset')
            torch.cuda.synchronize()
            middle=time.monotonic()
            job.beat('PPO 参数更新',job.step+current)
            ent=entropy_weight(cfg,job.step)
            stats,updates=optimize(model,opt,batch,dict(cfg,ent_coef=ent))
            stats['ent_coef']=ent
            torch.cuda.synchronize()
            end=time.monotonic()
            if i>0:
                sampling+=middle-start
                training+=end-middle
                measured+=current
                timed_updates+=updates
            job.step+=current
            job.frames+=frames
            job.updates+=updates
            job.actions.update({j:int(v) for j,v in enumerate(counts)})
            stats['lr']=lr
            job.record(eps,stats,dict(sampling=middle-start,optimization=end-middle),
                       measured/(sampling+training) if i else batch_n/(end-start),
                       'KL %.5f · 策略熵 %.3f · 学习率 %.6f'%(stats['approx_kl'],stats['entropy'],lr))
            if job.step>=next_eval or job.step==cfg['total_steps']:
                job.dev(model,opt)
                next_eval+=cfg['eval_every']
        assert job.step==cfg['total_steps']
        finalizing=True
        job.complete(model,dict(timed_steps=measured,timed_updates=timed_updates,seconds=sampling+training,
                                 sampling_seconds=sampling,optimization_seconds=training,
                                 decisions_per_second=measured/(sampling+training)))
    except BudgetExpired:
        if not finalizing:
            if job.updates:
                job.checkpoint(model,opt)
            job.live.pulse(step=job.step,updates=job.updates,train_flags=job.flags)
        job.live.finish('预算截止','未完成 · 截止时保留最近完整更新与已完成评估')
    except BaseException as exc:
        job.live.finish('异常',repr(exc))
        raise
    finally:
        if vec:
            vec.close()
        job.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('config',type=Path)
    train(json.loads(parser.parse_args().config.read_text()))
