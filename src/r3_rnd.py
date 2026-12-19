"""Local pixel novelty. Bonuses are computed once at collection time, before replay."""
import math
import numpy as np
import torch
from torch import nn


def encoder(predict):
    layers=[nn.Conv2d(1,16,8,4), nn.ReLU(), nn.Conv2d(16,32,4,2), nn.ReLU(), nn.Flatten()]
    if predict:
        layers.extend([nn.Linear(32*9*9,256),nn.ReLU(),nn.Linear(256,64)])
    else:
        layers.append(nn.Linear(32*9*9,64))
    return nn.Sequential(*layers)


class LocalRND:
    def __init__(self,cfg,device='cuda'):
        self.device=device
        self.spec=cfg['rnd']
        self.scale=cfg['reward_scale']
        # Initialize on CPU without consuming the policy or CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(73000+cfg['seed'])
            self.target=encoder(False).requires_grad_(False).eval().to(device)
            self.predict=encoder(True).to(device)
        self.opt=torch.optim.Adam(self.predict.parameters(),lr=self.spec['lr'])
        self.spent=[0.]*cfg['num_envs']
        self.batch=[]
        self.ema=None
        self.updates=0
        self.samples=0
        self.total=0.
        self.loss=0.

    def error(self,x):
        return (self.predict(x)-self.target(x)).square().mean(dim=1)

    def apply(self,rewards,obs,active,ended):
        values=list(rewards)
        for i,episode in enumerate(ended):
            if episode is not None:
                episode['warp']['rnd_raw']=self.spent[i]
                self.spent[i]=0.
                continue
            if not active[i]:
                continue
            # Vector will overwrite shared frames on its next asynchronous step.
            frame=torch.as_tensor(np.copy(obs[i,-1:]),device=self.device).unsqueeze(0).float()/255
            with torch.no_grad():
                error=self.error(frame).item()
            if not math.isfinite(error):
                raise FloatingPointError('nonfinite RND prediction error')
            ratio=1. if self.ema is None else error/max(self.ema,1e-8)
            self.ema=error if self.ema is None else .99*self.ema+.01*error
            amount=min(self.spec['coefficient_raw']*min(3.,ratio),
                       max(0.,self.spec['cap_raw_per_episode']-self.spent[i]))
            self.spent[i]+=amount
            self.total+=amount
            values[i]+=amount/self.scale
            self.samples+=1
            self.batch.append(frame)
            if len(self.batch)==self.spec['batch_size']:
                self.opt.zero_grad(set_to_none=True)
                loss=self.error(torch.cat(self.batch)).mean()
                loss.backward()
                self.opt.step()
                self.loss=loss.item()
                self.updates+=1
                self.batch.clear()
        return tuple(values)
