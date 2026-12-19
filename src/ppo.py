"""Clipped on-policy learning from uint8 screen stacks."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def ppo_action_count(cfg):
    from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
    actions=cfg.get('actions','simple')
    if actions=='simple':
        actions=SIMPLE_MOVEMENT
    if actions not in (SIMPLE_MOVEMENT,SIMPLE_MOVEMENT+[['down']]):
        raise ValueError('expected SIMPLE_MOVEMENT with optional down at index 7')
    return len(actions)


def encoder(channels):
    return nn.Sequential(nn.Conv2d(channels,32,8,4),nn.ReLU(),nn.Conv2d(32,64,4,2),
                         nn.ReLU(),nn.Conv2d(64,64,3,1),nn.ReLU(),nn.Flatten(),
                         nn.Linear(3136,512),nn.ReLU())


class Policy(nn.Module):
    def __init__(self,channels,n):
        super().__init__()
        self.body=encoder(channels)
        self.actor=nn.Linear(512,n)
        self.critic=nn.Linear(512,1)
        for m in self.modules():
            if isinstance(m,(nn.Conv2d,nn.Linear)):
                nn.init.orthogonal_(m.weight,0.01 if m is self.actor else 1. if m is self.critic else 2**.5)
                nn.init.zeros_(m.bias)

    def forward(self,x):
        z=self.body(x.float()/255.)
        return self.actor(z),self.critic(z).squeeze(-1)


def gae(rewards,values,next_values,terminal,truncated,gamma,lam):
    """next_values includes the true last stack on external time cuts."""
    deltas=rewards+gamma*next_values*(~terminal)-values
    adv=np.empty_like(deltas)
    carry=0.
    for i in reversed(range(len(deltas))):
        carry=deltas[i]+gamma*lam*carry*~(terminal[i]|truncated[i])
        adv[i]=carry
    return adv,adv+values


@torch.no_grad()
def collect(policy,vec,cfg,beat,device):
    T,N=cfg['rollout_steps'],cfg['num_envs']
    obs=np.empty((T,*vec.obs.shape),np.uint8)
    acts=np.empty((T,N),np.int64)
    rew,logp,values=(np.empty((T,N),np.float32) for _ in range(3))
    term,trunc=(np.empty((T,N),bool) for _ in range(2))
    cuts=[]
    episodes=[]
    frames=0
    for i in range(T):
        obs[i]=vec.obs
        logits,value=policy(torch.as_tensor(obs[i],device=device))
        log_probs=torch.log_softmax(logits,-1)
        action=torch.multinomial(log_probs.exp(),1)
        batch=torch.cat((action.float(),value[:,None],log_probs.gather(1,action)),1).cpu().numpy()
        acts[i],values[i],logp[i]=batch.T
        rew[i],term[i],trunc[i],raw,eps,final=vec.step(acts[i])
        frames+=sum(raw)
        episodes.extend(e for e in eps if e)
        cuts.extend((i,j,final[j]) for j in np.flatnonzero(trunc[i]))
        if (i+1)%32==0:
            beat((i+1)*N)
    nv=np.empty_like(values)
    nv[:-1]=values[1:]
    nv[-1]=policy(torch.as_tensor(vec.obs,device=device))[1].cpu().numpy()
    for k in range(0,len(cuts),256):
        idx,jdx,xs=zip(*cuts[k:k+256])
        nv[list(idx),list(jdx)]=policy(torch.as_tensor(np.stack(xs),device=device))[1].cpu().numpy()
    adv,ret=gae(rew,values,nv,term,trunc,cfg['gamma'],cfg['gae_lambda'])
    batch=[torch.as_tensor(x.reshape(T*N,*x.shape[2:]),device=device) for x in (obs,acts,logp,adv,ret)]
    return batch,episodes,frames,np.bincount(acts.ravel(),minlength=policy.actor.out_features)


def optimize(policy,opt,batch,cfg,normalize=None):
    obs,a,old,adv,ret=batch
    stats=[]
    for _ in range(cfg['epochs']):
        for j in torch.randperm(len(obs),device=obs.device).split(cfg['batch_size']):
            logits,value=policy(obs[j])
            dist=Categorical(logits=logits,validate_args=False)
            logratio=dist.log_prob(a[j])-old[j]
            ratio=logratio.exp()
            if normalize is None:
                advantage=(adv[j]-adv[j].mean())/(adv[j].std(unbiased=False)+1e-8)
            else:
                advantage=normalize(adv[j],j)
            clipped=ratio.clamp(1-cfg['clip'],1+cfg['clip'])
            pg=-torch.minimum(ratio*advantage,clipped*advantage).mean()
            vf=0.5*(ret[j]-value).square().mean()
            ent=dist.entropy().mean()
            loss=pg+cfg['vf_coef']*vf-cfg['ent_coef']*ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(policy.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                stats.append(torch.stack((pg,vf,ent,(ratio-1-logratio).mean(),
                    (ratio!=clipped).float().mean(),norm)))
    scores=torch.stack(stats).mean(0).tolist()
    if not np.isfinite(scores).all():
        raise FloatingPointError('PPO statistics')
    return dict(zip(('policy_loss','value_loss','entropy','approx_kl','clipfrac','grad_norm'),scores)),len(stats)
