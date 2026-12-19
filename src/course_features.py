"""DQN training perturbations only. Evaluation always uses the original environment."""
import numpy as np
from .mario_env_v2 import MarioEnv

class CourseEnv(MarioEnv):
    def __init__(self,cfg,seed,*,training):
        super().__init__(cfg,seed,training=training)
        self.sticky=cfg['sticky_prob']
        self.noise=np.random.default_rng([seed,405])
        self.coin=cfg['coin_bonus']
        self.sparse=cfg['sparse']

    def reset(self,*args,**kwargs):
        obs=super().reset(*args,**kwargs)
        self.coins=int(self._raw_env.unwrapped._get_info()['coins'])
        self.last=None
        return obs

    def step(self,action):
        executed=action
        if self.training and self.sticky and self.last is not None and self.noise.random()<self.sticky:
            executed=self.last
        self.last=action
        obs,r,t,tr,info=super().step(executed)
        if self.training:
            if self.sparse:
                r=(15 if info['flag_get'] else -15 if info['end_reason']=='death' else 0)/self.reward_scale
            elif self.coin:
                now=int(info['coins'])
                r+=self.coin*((now-self.coins)%100)/self.reward_scale
                self.coins=now
        return obs,r,t,tr,info
