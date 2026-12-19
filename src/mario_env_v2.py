"""Visual observations only. Reward shaping and stagnation cutoff live on the training side."""
from collections import deque
import numpy as np
import gym
from .mario_env import MarioEnv as Original, _preprocess
from .warp import WarpRoute


def unpack(result):
    """Borrow framebuffer only until the next NES call."""
    if len(result)==5:
        return result
    image,r,done,info=result
    cut=bool(info.get('TimeLimit.truncated',False))
    return image,float(r),bool(done) and not cut,cut,info


class MarioEnv(Original):
    def __init__(self, cfg, seed, *, training):
        size=cfg.get('stack_size',4)
        if size not in (1,4):
            raise ValueError('stack_size')
        super().__init__(dict(cfg,stack_size=4,reward_scale=cfg.get('reward_scale',50)),seed)
        self.training=training
        self.stack_size=size
        self._stack=deque(maxlen=size)
        self.observation_space=gym.spaces.Box(0,255,shape=(size,84,84),dtype=np.uint8)
        self.pool=cfg.get('max_pool',False)
        self.stall_steps=cfg.get('stall_steps') if training else None
        self.bonus=cfg.get('flag_bonus_raw',100)
        self.extra=cfg.get('extra_death_penalty_raw',0)
        self.target=tuple(cfg.get('track_level',()))
        self.warp_spec=cfg.get('warp')
        if self.warp_spec and self.target!=(1,2):
            raise ValueError('warp study requires track_level=[1,2]')

    def reset(self,seed=None,*,skip_reset_draws=0):
        if seed is not None:
            self._rng=np.random.default_rng(seed)
            self._env.seed(int(seed))
        # Parallel evaluation recreates the serial reset stream for each seed.
        for _ in range(skip_reset_draws):
            self._rng.integers(self.reset_noops+1)
        self.idle=0
        result=self._env.reset()
        frame,info=result if isinstance(result,tuple) else (result,{})
        self.reset_frames=int(self._rng.integers(self.reset_noops+1))
        for _ in range(self.reset_frames):
            frame,_,end,cut,info=unpack(self._raw_env.step(0))
            if end or cut:
                raise RuntimeError('Unexpected end during reset')
        self._rgb=frame.copy()
        self._stack.clear()
        self._stack.extend([_preprocess(self._rgb)]*self.stack_size)
        self.episode_steps=self.episode_frames=0
        self.episode_raw_reward=0.
        self.location=self.target
        self.level_changes=[]
        self.level_missing=False
        self.level_raw=0.
        if self.warp_spec and 'goal' in self.warp_spec:
            from .r3 import R3Route
            self.warp=R3Route(self.warp_spec)
        else:
            self.warp=WarpRoute(self.warp_spec) if self.warp_spec else None
        if self.warp and self.training:
            self.warp_trace=deque(maxlen=128)
        self.max_x=int(info.get('x_pos',0))
        self._life=info.get('life')
        self._must_reset=False
        self.last_reset_info=dict(info,reset_frames=self.reset_frames,max_x=self.max_x)
        return np.stack(self._stack)

    def step(self,action):
        if self._must_reset:
            raise RuntimeError('reset required')
        if not self.action_space.contains(action):
            raise ValueError('action')
        raw=0.
        allowed=0.
        exit_level=False
        previous=None
        before=self.max_x
        correction=0.
        if self.warp and not self.level_changes:
            self.warp.begin(self.episode_steps+1,self.actions[action])
        for i in range(self.frame_skip):
            frame,r,term,trunc,info=unpack(self._env.step(int(action)))
            raw+=r
            if self.target:
                if info.get('world') is None or info.get('stage') is None:
                    self.level_missing=True
                else:
                    location=(int(info['world']),int(info['stage']))
                    if location!=self.location:
                        self.level_changes.append([self.episode_steps+1,i+1,*location])
                        self.location=location
                if self.training and self.level_changes:
                    # Never bootstrap into another stage or learn its rewards.
                    exit_level=True
                    term,trunc=True,False
                    break
            if not self.level_changes:
                allowed+=r
                if self.warp:
                    correction+=self.warp.frame(self.episode_steps+1,info,r)
            self.max_x=max(self.max_x,int(info.get('x_pos',0)))
            life=info.get('life')
            if info.get('flag_get') or (life is not None and self._life is not None and life<self._life):
                term,trunc=True,False
            self._life=life
            if term or trunc or i+1==self.frame_skip:
                break
            if self.pool:
                previous=frame.copy()
        self._rgb=frame=frame.copy()
        self._stack.append(_preprocess(np.maximum(previous,frame) if self.pool and previous is not None else frame))
        self.episode_steps+=1
        self.episode_frames+=i+1
        self.episode_raw_reward+=raw
        self.idle=0 if self.max_x>before else self.idle+1
        stall=self.stall_steps
        if stall and self.warp and self.warp.events['drop']:
            stall=self.warp_spec.get('stall_after_drop',stall)
        if exit_level:
            reason='level_exit'
        elif term:
            reason='flag_get' if info.get('flag_get') else ('game_timeout' if info.get('time',1)<=0 else 'death')
        elif trunc:
            reason='environment_time_limit'
        elif self.episode_steps>=self.max_episode_steps:
            reason,trunc='decision_time_limit',True
        elif stall and self.idle>=stall and not (self.warp and self.warp.neutral):
            reason,trunc='stall',True
        else:
            reason='running'
        self._must_reset=term or trunc
        info.update(raw_reward=raw,max_x=self.max_x,flag_get=bool(info.get('flag_get')),decision_steps=self.episode_steps,
                    frames_executed=i+1,episode_frames=self.episode_frames,reset_frames=self.reset_frames,
                    episode_raw_reward=self.episode_raw_reward,end_reason=reason)
        normal=info['flag_get'] and not self.level_changes and not self.level_missing
        if self.target:
            self.level_raw+=allowed
            info.update(normal_flag_get=normal,level_raw=self.level_raw,level_missing=self.level_missing,
                        level_changes=self.level_changes.copy())
        addition=self.bonus if normal else self.extra if reason=='death' else 0.
        if self.warp:
            info['warp']=self.warp.record(self.level_changes,self.level_missing)
            if self.training and self.warp.events['roof']:
                self.warp_trace.append([self.episode_steps,int(info['x_pos']),int(info['y_pos']),int(action)])
            if exit_level and info['warp']['target']:
                if info['warp'].get('goal_hit',True):
                    correction+=self.warp_spec['success_raw']
                info['warp']['exit_trace']=list(self.warp_trace)
        reward=(allowed+addition+correction)/self.reward_scale if self.training else raw
        return np.stack(self._stack),reward,term,trunc,info


def episode(info):
    row={k:info[k] for k in ('max_x','decision_steps','episode_frames','reset_frames','end_reason','flag_get',
                            'episode_raw_reward')}
    if 'normal_flag_get' in info:
        for key in ('normal_flag_get','level_raw','level_missing','level_changes'):
            row[key]=info[key]
    if 'warp' in info:
        row['warp']=info['warp']
    return row
