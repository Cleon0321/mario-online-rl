"""Synchronous PPO with barrier only once per rollout. The learner stays on CUDA."""
import multiprocessing as mp
import numpy as np
import torch
from .mario_env_v2 import MarioEnv,episode
from .ppo import Policy,gae,ppo_action_count


@torch.no_grad()
def actor(conn,index,cfg,policy,obs_buffer,progress):
    torch.set_num_threads(1)
    seed=int(np.random.SeedSequence([cfg['seed'],index,71]).generate_state(1)[0])
    generator=torch.Generator().manual_seed(seed+1)
    env=MarioEnv(cfg,seed,training=True)
    obs=env.reset()
    size=cfg['rollout_steps']
    storage=np.frombuffer(obs_buffer,dtype=np.uint8).reshape(cfg['num_envs'],size,*obs.shape)[index]
    try:
        conn.send(True)
        while True:
            size=conn.recv()
            if not size:
                break
            actions=np.empty(size,np.int64)
            logp,rewards,values=(np.empty(size,np.float32) for _ in range(3))
            terminal,trunc=(np.empty(size,bool) for _ in range(2))
            episodes=[]
            frames=0
            cuts={}
            for i in range(size):
                storage[i]=obs
                logits,v=policy(torch.from_numpy(obs[None]))
                lp=logits[0].log_softmax(-1)
                a=int(torch.multinomial(lp.exp(),1,generator=generator))
                actions[i]=a
                logp[i]=lp[a].item()
                values[i]=v.item()
                obs,rewards[i],terminal[i],trunc[i],info=env.step(a)
                frames+=info['frames_executed']
                if trunc[i]:
                    cuts[i]=policy(torch.from_numpy(obs[None]))[1].item()
                if terminal[i] or trunc[i]:
                    episodes.append(episode(info))
                    if cfg.get('track_level'):
                        episodes[-1]['rollout_offset']=i*cfg['num_envs']+index+1
                    obs=env.reset()
                progress[index]=i+1
            nv=np.roll(values,-1)
            nv[-1]=policy(torch.from_numpy(obs[None]))[1].item()
            for i,v in cuts.items():
                nv[i]=v
            advantage,ret=gae(rewards,values,nv,terminal,trunc,cfg['gamma'],cfg['gae_lambda'])
            conn.send(((actions,logp,advantage,ret),episodes,frames))
    finally:
        conn.close()
        env.close()


class Actors:
    def __init__(self,cfg):
        ctx=mp.get_context('fork')
        torch.set_num_threads(1)
        self.policy=Policy(cfg['stack_size'],ppo_action_count(cfg)).share_memory().eval()
        n=cfg['num_envs']
        self.shape=(n*cfg['rollout_steps'],cfg['stack_size'],84,84)
        self.limit=cfg['rollout_steps']
        self.buf=ctx.RawArray('B',int(np.prod(self.shape)))
        self.progress=ctx.RawArray('i',n)
        self.obs=np.frombuffer(self.buf,dtype=np.uint8).reshape(self.shape)
        self.conns=[]
        self.workers=[]
        for i in range(n):
            parent,child=ctx.Pipe()
            proc=ctx.Process(target=actor,args=(child,i,cfg,self.policy,self.buf,self.progress),daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.workers.append(proc)
        for c in self.conns:
            if not c.poll(60) or not c.recv():
                raise RuntimeError('worker startup')

    @torch.no_grad()
    def collect(self,policy,beat,device,steps=None):
        # All workers idle until these parameters match the current learner.
        steps=self.limit if steps is None else steps
        if not 1<=steps<=self.limit:
            raise ValueError('invalid rollout length')
        self.policy.load_state_dict(policy.state_dict())
        for i,c in enumerate(self.conns):
            self.progress[i]=0
            c.send(steps)
        rows=[]
        for i,c in enumerate(self.conns):
            while not c.poll(.5):
                if not self.workers[i].is_alive():
                    raise RuntimeError('dead sampling worker')
                beat(sum(self.progress))
            rows.append(c.recv())
        fields=[np.concatenate(x) for x in zip(*(row[0] for row in rows))]
        episodes=[e for row in rows for e in row[1]]
        obs=self.obs.reshape(len(rows),self.limit,*self.shape[1:])[:,:steps]
        batch=[torch.as_tensor(x,device=device) for x in [obs.reshape(-1,*self.shape[1:])]+fields]
        return batch,episodes,sum(r[2] for r in rows),np.bincount(fields[0],minlength=self.policy.actor.out_features)

    def close(self):
        for c in self.conns:
            try:
                c.send(False)
            except OSError:
                pass
        for p in self.workers:
            p.join(3)
            if p.is_alive():
                p.terminate()
        for c in self.conns:
            c.close()
