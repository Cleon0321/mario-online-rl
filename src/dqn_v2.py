"""Double + dueling, n-step targets and online-only uint8 circular replay."""
import numpy as np
import torch
from torch import nn
from .ppo import encoder


class NoisyLinear(nn.Linear):
    """Learnable mean and scale with factorized Gaussian parameter noise."""
    def __init__(self,inputs,outputs,sigma_init):
        super().__init__(inputs,outputs)
        if not np.isfinite(sigma_init) or sigma_init<=0:
            raise ValueError('noisy sigma_init must be positive')
        self.weight_sigma=nn.Parameter(torch.full_like(self.weight,sigma_init/inputs**.5))
        self.bias_sigma=nn.Parameter(torch.full_like(self.bias,sigma_init/outputs**.5))
        # The draws are temporary exploration state. They never enter checkpoint hashes.
        self.register_buffer('dw',torch.empty_like(self.weight),persistent=False)
        self.register_buffer('db',torch.empty_like(self.bias),persistent=False)
        self.reset_noise()

    @torch.no_grad()
    def reset_noise(self):
        normal=self.weight.new_empty(self.in_features+self.out_features).normal_()
        x,y=(normal.sign()*normal.abs().sqrt()).split([self.in_features,self.out_features])
        self.dw.copy_(torch.outer(y,x))
        self.db.copy_(y)

    def forward(self,x):
        if not self.training:
            return super().forward(x)
        return nn.functional.linear(x,self.weight+self.weight_sigma*self.dw,
                                     self.bias+self.bias_sigma*self.db)


class Dueling(nn.Module):
    def __init__(self,channels,n,sigma_init=None):
        super().__init__()
        self.body=encoder(channels)
        self.noisy=sigma_init is not None
        def head(outputs):
            return NoisyLinear(512,outputs,sigma_init) if self.noisy else nn.Linear(512,outputs)
        self.value=head(1)
        self.adv=head(n)

    def reset_noise(self):
        if self.noisy:
            self.value.reset_noise()
            self.adv.reset_noise()

    def forward(self,x):
        z=self.body(x.float()/255.)
        a=self.adv(z)
        return self.value(z)+a-a.mean(1,keepdim=True)


class Replay:
    """Store each current frame once. Only time cuts need an extra final image."""
    def __init__(self,capacity,stack=4,n=3,gamma=.99,frame_ids=None):
        self.capacity,self.stack,self.n,self.gamma=capacity,stack,n,gamma
        self.indexed=frame_ids is not None
        self.frames=frame_ids if self.indexed else np.empty((capacity,84,84),np.uint8)
        self.start=np.empty(capacity,np.int64)
        self.action=np.empty(capacity,np.uint8)
        self.reward=np.empty(capacity,np.float32)
        self.term=np.empty(capacity,bool)
        self.trunc=np.empty(capacity,bool)
        self.cuts={}
        self.count=self.begin=0

    def add(self,obs,action,r,t,tr,next_obs):
        self.stage(obs,action)
        self.finish(r,t,tr,next_obs)

    def stage(self,obs,action):
        # The latest frame is eligible for bootstrapping, but its reward is
        # outside every valid n-step window until the next frame arrives.
        j=self.count%self.capacity
        self.cuts.pop(j,None)
        if not self.indexed:
            self.frames[j]=obs[-1]
        self.start[j]=self.begin
        self.action[j]=action
        self.count+=1

    def finish(self,r,t,tr,next_obs):
        j=(self.count-1)%self.capacity
        self.reward[j]=r
        self.term[j]=t
        self.trunc[j]=tr
        if tr and not t:
            self.cuts[j]=next_obs[-1].copy()
        if t or tr:
            self.begin=self.count

    def bounds(self):
        # Avoid overwritten histories and reserve the newest n frames for lookahead.
        return (0 if self.count<=self.capacity else self.count-self.capacity+self.stack-1,self.count-self.n)

    def stacks(self,ids):
        pos=ids[:,None]+np.arange(1-self.stack,1)
        start=self.start[ids%self.capacity,None]
        return self.frames[np.maximum(pos,start)%self.capacity]

    def gather(self,ids):
        ids=np.asarray(ids,dtype=np.int64)
        lo,hi=self.bounds()
        if ids.min()<lo or ids.max()>=hi:
            raise IndexError('incomplete or overwritten transition')
        j=ids%self.capacity
        step=(ids[:,None]+np.arange(self.n))%self.capacity
        ends=self.term[step]|self.trunc[step]
        k=np.where(ends.any(1),ends.argmax(1)+1,self.n)
        end=(ids+k-1)%self.capacity
        weights=(np.arange(self.n)<k[:,None])*(self.gamma**np.arange(self.n))
        rewards=(self.reward[step]*weights).sum(1).astype(np.float32)
        bootstrap=((~self.term[end])*self.gamma**k).astype(np.float32)
        after=self.stacks(ids+k)
        after[self.term[end]]=0
        cut=np.flatnonzero(self.trunc[end]&~self.term[end])
        if len(cut):
            after[cut,:-1]=self.stacks(ids[cut]+k[cut]-1)[:,1:]
            if self.indexed:
                # Negative keys refer to the actual final observation on time cuts.
                after[cut,-1]=-self.frames[end[cut]]
            else:
                after[cut,-1]=np.stack([self.cuts[e] for e in end[cut]])
        return self.stacks(ids),self.action[j].astype(np.int64),rewards,after,bootstrap

    def sample(self,rng,batch,device):
        ids=rng.integers(*self.bounds(),size=batch)
        return [torch.as_tensor(x,device=device) for x in self.gather(ids)]

    def memory_bytes(self):
        return sum(v.nbytes for v in vars(self).values() if isinstance(v,np.ndarray))+sum(v.nbytes for v in self.cuts.values())


class ParallelReplay:
    """Each synchronous actor has its own timeline. Draw uniformly over all valid transitions."""
    def __init__(self,cfg,*,indexed=False):
        n=cfg['num_envs']
        if cfg['replay_capacity']%n:
            raise ValueError('unequal replay capacities')
        self.capacity=cfg['replay_capacity']
        if cfg['n_step']<1:
            raise ValueError('n_step must be positive')
        self.buffers=[Replay(self.capacity//n,cfg['stack_size'],cfg['n_step'],cfg['gamma'],
                             np.arange(i+1,self.capacity+1,n,dtype=np.int32)[:,None,None] if indexed else None)
                      for i in range(n)]
        self.pending=False

    def add_batch(self,frames,actions,rewards,terminal,cut,final):
        self.stage(frames,actions)
        self.finish(rewards,terminal,cut,final)

    def stage(self,frames,actions):
        if self.pending:
            raise RuntimeError('previous transition has not finished')
        self.pending=True
        for i,buffer in enumerate(self.buffers):
            buffer.stage(frames[i],actions[i])

    def finish(self,rewards,terminal,cut,final):
        if not self.pending:
            raise RuntimeError('missing current observations')
        for i,buffer in enumerate(self.buffers):
            buffer.finish(rewards[i],terminal[i],cut[i],final[i])
        self.pending=False

    def draw(self,rng,batch):
        lo,hi=self.buffers[0].bounds()
        assert all(buffer.bounds()==(lo,hi) for buffer in self.buffers)
        groups=rng.integers(len(self.buffers),size=batch)
        ids=rng.integers(lo,hi,size=batch)
        parts=[b.gather(ids[groups==i]) for i,b in enumerate(self.buffers) if (groups==i).any()]
        return [np.concatenate(items) for items in zip(*parts)]

    def sample(self,rng,batch,device):
        return [torch.as_tensor(items,device=device) for items in self.draw(rng,batch)]

    def memory_bytes(self):
        return sum(b.memory_bytes() for b in self.buffers)


def learn(model,target,opt,batch,cfg):
    obs,a,r,next_obs,discount=batch
    if cfg.get('noisy_net'):
        # One online draw for both Q(s,a) and next-action selection, independent
        # target draw for Double DQN. Evaluation uses means only.
        if not (model.noisy and target.noisy and model.training and target.training):
            raise ValueError('NoisyNet training needs two noise-enabled networks')
        model.reset_noise()
        target.reset_noise()
    q=model(obs).gather(1,a[:,None]).squeeze(1)
    with torch.no_grad():
        choice=model(next_obs).argmax(1)
        y=r+discount*target(next_obs).gather(1,choice[:,None]).squeeze(1)
    loss=nn.functional.smooth_l1_loss(q,y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        for dst,src in zip(target.parameters(),model.parameters()):
            dst.lerp_(src,cfg['tau'])
        return torch.stack([q.mean(),y.mean(),loss,norm])
