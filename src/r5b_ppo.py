"""R5B. PPO control variants. All logits and values depend on grayscale pixels alone."""
from collections import Counter
import torch
from torch import nn
from .r4_ppo import policy as baseline
from .r5_env import LandingWorld
from .r4_env import level

class Block(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.Sequential(nn.ReLU(),nn.Conv2d(n,n,3,padding=1),
                                  nn.ReLU(),nn.Conv2d(n,n,3,padding=1))

    def forward(self,x):
        return x+self.layers(x)

class ResidualPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for i,(a,b) in enumerate(((4,16),(16,32),(32,32))):
            layers.extend([nn.Conv2d(a,b,3,stride=2 if i==0 else 1,padding=1),
                           nn.MaxPool2d(3,2,1),Block(b),Block(b)])
        self.body=nn.Sequential(*layers,nn.ReLU(),nn.Flatten(),nn.Linear(32*6*6,512),nn.ReLU())
        self.actor=nn.Linear(512,8)
        self.critic=nn.Linear(512,1)
        for layer in self.modules():
            if isinstance(layer,(nn.Linear,nn.Conv2d)):
                nn.init.orthogonal_(layer.weight,.01 if layer is self.actor else 1. if layer is self.critic else 2**.5)
                nn.init.zeros_(layer.bias)

    def forward(self,x):
        z=self.body(x.float()/255)
        return self.actor(z),self.critic(z).squeeze(-1)

def policy(job,b):
    return ResidualPolicy() if job['model']=='residual' else baseline(job,b)

def normalize_by_level(advantages,labels,num_levels=4):
    # Only scheduler slot identity is used. No level is available to the policy.
    mask=(labels[:,None]==torch.arange(num_levels,device=labels.device)).to(advantages.dtype)
    count=mask.sum(0).clamp_min(1)
    mean=(mask*advantages[:,None]).sum(0)/count
    centered=advantages-mean[labels]
    std=((mask*centered.square()[:,None]).sum(0)/count).sqrt()
    return centered/(std[labels]+1e-8)

def entropy_coefficient(base,ema):
    # Increase regularization as the mean policy entropy falls below 1 nat.
    return base+min(.04,max(0.,(1.-ema)*.05))

def schedule(c,state,index):
    levels=c['train_levels']
    n=c['base']['num_envs']
    if len(levels)==1:
        return levels*n
    if not c['job']['adaptive'] or index<=16:
        return [t for t in levels for _ in range(n//4)]
    if (index-1)%16:
        return state['tasks']
    # Guarantee one slot per level. Allocate the remainder using smoothed failure rates.
    weights={t:(1.-state['mastery'][t])**2+.01 for t in levels}
    sizes=dict.fromkeys(levels,1)
    for _ in range(n-4):
        t=max(levels,key=lambda k:weights[k]/sizes[k])
        sizes[t]+=1
    target=list(state['tasks'])
    for i,t in enumerate(target):
        if sizes[t]:
            sizes[t]-=1
        else:
            target[i]=None
    extra=iter(t for t in levels for _ in range(sizes[t]))
    return [t or next(extra) for t in target]

def update_mastery(state,rows):
    completed=Counter(r['task'] for r in rows)
    wins=Counter(r['task'] for r in rows if r['success'])
    for t,n in completed.items():
        state['mastery'][t]=.9*state['mastery'][t]+.1*wins[t]/n
    return completed,wins

class LoggedWorld(LandingWorld):
    """Only label the shelf in 1-3. Never use diagnostic coordinates to issue rewards."""
    def track(self,a):
        if self.at=='1-3':
            return super().track(a)
        result=self.native_step(a)
        info=result[-1]
        x=int(info['x_pos'])
        same=level(info)==self.at
        live=int(self.game._y_viewport)==1 and not result[2]
        ground=live and int(self.game.ram[0x1d])==0
        if self.defer and same:
            self.adjustment+=self.credit.update(x-self.x,ground,bool(info['flag_get']))
        self.x=x
        self.y=int(info['y_pos'])
        return result

    def step(self,action):
        old=self.at
        result=super().step(action)
        if old!=self.at:
            self.x=int(self.game._x_position)
            self.y=int(self.game._y_position)
            self.dx=0
        return result
