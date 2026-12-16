"""Pixel-only Mario environment for online interaction.

The installed Gym 0.25 / nes-py API emits four step values. This wrapper
normalizes termination, preserves time-limit bootstrapping, and never chooses
policy actions. Native reward is summed over repeated frames then scaled.
"""
from collections import deque

import cv2
import gym
import gym_super_mario_bros
import numpy as np
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY, SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace


def _option(config, key, default):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def _step_result(result):
    """Convert either Gym step API without treating truncation as death."""
    if len(result) == 5:
        frame, reward, terminated, truncated, info = result
    else:
        frame, reward, done, info = result
        truncated = bool(info.get('TimeLimit.truncated', False))
        terminated = bool(done) and not truncated
    # nes-py's observation is a view into mutable C++ emulator storage.
    return np.array(frame, dtype=np.uint8, copy=True), float(reward), bool(terminated), bool(truncated), dict(info)


def _preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)


class MarioEnv:
    """``reset() -> uint8[4,84,84]``; ``step() -> obs,r,t,tr,info``.

    ``frames_executed`` counts raw environment step calls, not decision steps.
    Reset NOOP calls are reported separately as ``reset_frames`` and excluded
    from learned transitions and returns. ``rgb_frame()`` returns an owned copy
    of the latest RGB observation for recording. No RAM is a policy input.
    """

    def __init__(self, config, seed):
        self.seed = int(seed)
        self.env_id = _option(config, 'env_id', 'SuperMarioBros-1-1-v0')
        self.frame_skip = int(_option(config, 'frame_skip', 4))
        self.stack_size = int(_option(config, 'stack_size', 4))
        self.reward_scale = float(_option(config, 'reward_scale', 10.0))
        self.max_episode_steps = int(_option(config, 'max_episode_steps', 6000))
        self.reset_noops = int(_option(config, 'reset_noops', 30))
        if self.frame_skip < 1 or self.stack_size != 4 or self.max_episode_steps < 1:
            raise ValueError('Require frame_skip >= 1, stack_size = 4, max_episode_steps >= 1')
        if self.reward_scale <= 0 or not np.isfinite(self.reward_scale) or self.reset_noops < 0:
            raise ValueError('Require finite positive reward_scale and reset_noops >= 0')
        actions = _option(config, 'actions', 'simple')
        if isinstance(actions, str):
            choices = {'simple': SIMPLE_MOVEMENT, 'right_only': RIGHT_ONLY, 'complex': COMPLEX_MOVEMENT}
            if actions not in choices:
                raise ValueError('Unknown action set: ' + actions)
            actions = choices[actions]
        if not actions or any(not isinstance(a, (list, tuple)) for a in actions):
            raise ValueError('actions must be a supported name or a nonempty list of button lists')
        self.actions = [list(action) for action in actions]
        self._raw_env = gym_super_mario_bros.make(self.env_id, disable_env_checker=True)
        self._env = JoypadSpace(self._raw_env, self.actions)
        self._env.seed(self.seed)
        self.action_space = self._env.action_space
        self.action_space.seed(self.seed)
        self.observation_space = gym.spaces.Box(0, 255, shape=(4, 84, 84), dtype=np.uint8)
        self._rng = np.random.default_rng(self.seed)
        self._stack = deque(maxlen=self.stack_size)
        self._rgb = None
        self._must_reset = True
        self.last_reset_info = {}

    def reset(self):
        result = self._env.reset()
        frame, info = result if isinstance(result, tuple) else (result, {})
        self._rgb = np.array(frame, dtype=np.uint8, copy=True)
        self.reset_frames = int(self._rng.integers(self.reset_noops + 1))
        # 0 is the native NES button bitmap for NOOP, even if the configured
        # discrete action set omits NOOP. All ordinary policy actions use Joypad.
        for _ in range(self.reset_frames):
            frame, _, terminated, truncated, info = _step_result(self._raw_env.step(0))
            self._rgb = frame
            if terminated or truncated:
                raise RuntimeError('Reset NOOP sequence ended the episode; reduce reset_noops')
        initial = _preprocess(self._rgb)
        self._stack.clear()
        self._stack.extend(initial.copy() for _ in range(self.stack_size))
        self.episode_steps = 0
        self.episode_frames = 0
        self.episode_raw_reward = 0.0
        self.max_x = int(info.get('x_pos', 0))
        self._life = info.get('life')
        self._must_reset = False
        self.last_reset_info = dict(info, reset_frames=self.reset_frames, max_x=self.max_x)
        return np.stack(self._stack)

    def step(self, action):
        if self._must_reset:
            raise RuntimeError('Call reset() before stepping a new or finished episode')
        if not self.action_space.contains(action):
            raise ValueError('Action outside configured action space: ' + str(action))
        recent = deque(maxlen=2)
        raw_reward = 0.0
        terminated = truncated = False
        died = False
        for frame_index in range(self.frame_skip):
            frame, reward, terminated, truncated, info = _step_result(self._env.step(int(action)))
            recent.append(frame)
            self._rgb = frame
            raw_reward += reward
            self.max_x = max(self.max_x, int(info.get('x_pos', 0)))
            life = info.get('life')
            died = self._life is not None and life is not None and life < self._life
            self._life = life
            if died or bool(info.get('flag_get', False)):
                terminated = True
                truncated = False
            if terminated or truncated:
                break
        frames_executed = frame_index + 1
        self.episode_steps += 1
        self.episode_frames += frames_executed
        self.episode_raw_reward += raw_reward
        if not terminated and self.episode_steps >= self.max_episode_steps:
            truncated = True
        self._stack.append(_preprocess(np.maximum(recent[0], recent[-1])))
        flag_get = bool(info.get('flag_get', False))
        if flag_get:
            end_reason = 'flag_get'
        elif terminated:
            end_reason = 'game_timeout' if int(info.get('time', 1)) <= 0 else 'death'
        elif truncated:
            end_reason = 'decision_time_limit' if self.episode_steps >= self.max_episode_steps else 'environment_time_limit'
        else:
            end_reason = 'running'
        self._must_reset = terminated or truncated
        info.update(raw_reward=raw_reward, frames_executed=frames_executed,
                    max_x=self.max_x, flag_get=flag_get, end_reason=end_reason,
                    reset_frames=self.reset_frames, decision_steps=self.episode_steps,
                    episode_frames=self.episode_frames, episode_raw_reward=self.episode_raw_reward)
        return np.stack(self._stack), raw_reward / self.reward_scale, terminated, truncated, info

    def rgb_frame(self):
        if self._rgb is None:
            raise RuntimeError('Call reset() before requesting an RGB frame')
        return self._rgb.copy()

    def close(self):
        self._env.close()
        self._must_reset = True
