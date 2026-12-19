"""Independent starts and ordered, single-life World 1 episodes."""
from collections import Counter
import multiprocessing as mp
import numpy as np

from .mario_env import _preprocess
from .mario_env_v2 import MarioEnv, unpack
from .vector_env import Vector


def level(info):
    if info.get('world') is not None and info.get('stage') is not None:
        return '%d-%d' % (info['world'], info['stage'])


class World(MarioEnv):
    def __init__(self, cfg, task, seed, training):
        self.task = task
        self.b = b = cfg['base']
        self.route = cfg['continuous']['ordered_path'] if task == 'continuous' else [task]
        env_id = cfg['continuous']['environment'] if task == 'continuous' else 'SuperMarioBros-'+task+'-v0'
        super().__init__(dict(b, env_id=env_id, reset_noops=b['reset_noops_inclusive'][1]),
                         seed, training=training)

    def reset(self, seed=None, *, skip_reset_draws=0):
        obs = super().reset(seed, skip_reset_draws=skip_reset_draws)
        start = self._raw_env.unwrapped._get_info()
        if level(start) != self.route[0]:
            raise ValueError('Unexpected start position '+str(start))
        self._life = int(start['life'])
        self.at = self.route[0]
        self.level_steps = 0
        self.steps = Counter()
        self.counts = [0] * len(self.actions)
        self.maxima = {self.at: int(start['x_pos'])}
        self.flags, self.clears = [], []
        return obs

    def step(self, action):
        if self._must_reset:
            raise RuntimeError('reset required')
        self.counts[action] += 1
        self.episode_steps += 1
        self.level_steps += 1
        old = self.at
        self.steps[old] += 1
        raw, reason = 0., 'running'
        before = self.maxima[old]
        for i in range(1, self.frame_skip+1):
            frame, r, terminal, cut, info = unpack(self._env.step(int(action)))
            raw += r
            # nes-py reports info BEFORE _did_step can skip transitions/death.
            # The screen belongs to the state AFTER that callback.
            post = self._raw_env.unwrapped._get_info()
            locs = (level(info), level(post))
            times = [int(x['time']) for x in (info, post)]
            lives = [int(x['life']) for x in (info, post)]
            for x in (info, post):
                if level(x) == old:
                    pos = int(x['x_pos'])
                    if 0 <= pos < 65535:
                        self.maxima[old] = max(self.maxima[old], pos)
                    if x['flag_get'] and old not in self.flags:
                        self.flags.append(old)
            if min(lives) < self._life or 255 in lives or (terminal and old not in self.flags):
                reason = 'game_timeout' if min(times) <= 0 else 'death'
            elif cut:
                reason = 'environment_time_limit'
            elif None in locs or locs[0] not in (old, locs[1]):
                reason = 'transition_review'
            elif locs[1] != old:
                dest = locs[1]
                self.level_changes.append([self.episode_steps, i, old, dest])
                if old == '1-2' and dest in ('2-1', '3-1', '4-1'):
                    reason = 'warp'
                elif self.task != 'continuous' or terminal or dest != self.route[len(self.clears)+1]:
                    reason = 'transition_review'
                else:
                    self.clears.append(old)
                    self.at = dest
                    self.maxima[dest] = int(post['x_pos'])
                    self.idle = self.level_steps = 0
                    if dest == self.route[-1]:
                        reason = 'world_clear'
                break
            elif old in self.flags and self.task != 'continuous':
                self.clears.append(old)
                reason = 'flag_get'
            elif terminal:
                reason = 'native_end'
            elif min(times) <= 0 and old not in self.flags:
                reason = 'game_timeout'
            self._life = lives[-1]
            if reason != 'running':
                break

        self._rgb = frame.copy()
        self._stack.append(_preprocess(frame))
        self.episode_frames += i
        self.episode_raw_reward += raw
        if self.at == old and reason == 'running':
            self.idle = 0 if self.maxima[old] > before else self.idle+1
            if self.level_steps >= self.b['decision_cap_per_level']:
                reason = 'decision_time_limit'
            elif self.training and self.idle >= self.b['stall_steps_per_level'] and old not in self.flags:
                reason = 'stall'
        self._must_reset = reason != 'running'
        trunc = reason in ('stall', 'environment_time_limit', 'decision_time_limit')
        cleared = old in self.clears
        extra = (self.b['normal_clear_bonus_raw'] if cleared else
                 self.b['extra_death_penalty_raw'] if reason == 'death' else 0)
        reward = (raw+extra)/self.reward_scale if self.training else raw
        row = None
        if self._must_reset:
            row = dict(task=self.task, reset_frames=self.reset_frames, raw_return=self.episode_raw_reward,
                       decision_steps=self.episode_steps, frames=self.episode_frames, action_counts=self.counts,
                       level_changes=self.level_changes, level_steps=dict(self.steps), flag_get=bool(self.flags),
                       flags=self.flags, clears=self.clears, max_x=max(self.maxima.values()), maxima=self.maxima,
                       end_reason=reason, success=reason in ('flag_get', 'world_clear'))
        return np.stack(self._stack), reward, self._must_reset and not trunc, trunc, (old, i, self.idle, cleared, row)


def _worker(conn, buf, shape, cfg, slot, world=World):
    out = np.frombuffer(buf, np.uint8).reshape(shape)[slot]
    env = None
    try:
        while True:
            cmd = conn.recv()
            if cmd is None:
                break
            if isinstance(cmd, tuple):
                task, index = cmd
                cut = env is not None and env.episode_steps > 0
                if env is not None:
                    env.close()
                seed = np.random.SeedSequence([cfg['training_seed'], slot, 71, index])
                env = world(cfg, task, int(seed.generate_state(1)[0]), True)
                out[:] = env.reset()
                conn.send(cut)
                continue
            obs, reward, end, cut, details = env.step(cmd)
            out[:] = env.reset() if end or cut else obs
            conn.send((reward, end, cut, details, obs if cut else None))
    finally:
        if env is not None:
            env.close()
        conn.close()


class WorldVector(Vector):
    def __init__(self, cfg, world=World):
        ctx = mp.get_context('fork')
        n = cfg['base']['num_envs']
        shape = (n, 4, 84, 84)
        self.buf = ctx.RawArray('B', int(np.prod(shape)))
        self.obs = np.frombuffer(self.buf, np.uint8).reshape(shape)
        self.conns, self.procs = [], []
        self.tasks = [None] * n
        for slot in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, self.buf, shape, cfg, slot, world), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def assign(self, tasks, index):
        changed = [i for i, task in enumerate(tasks) if task != self.tasks[i]]
        for i in changed:
            self.conns[i].send((tasks[i], index))
        self.tasks = tasks
        return sum(self.conns[i].recv() for i in changed)

    def step_wait(self):
        return list(zip(*(c.recv() for c in self.conns)))
