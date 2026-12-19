"""1-2 warp study. No state from this module is passed to the policy."""
from collections import Counter
from copy import deepcopy
from .multi_2b import configurations as previous_configs

TARGETS = ('2-1', '3-1', '4-1')
MILESTONES = ('roof', 'drop', 'lip', 'down')
DESIGNS = ('切关奖励', '再取消区内水平奖惩与停滞早停', '再加首次下落和对准奖励', '再增加左+A')


def configurations():
    previous = list(previous_configs())
    for i in range(8):
        cfg = deepcopy(previous[1 if i < 4 else 5])  # A1 with the same exploration method
        v = i % 4
        if v == 3:
            cfg['actions'].append(['left', 'A'])
        phase = '1-2 跳关 · W%d · %s' % (v, 'NoisyNet' if i < 4 else 'ε-greedy')
        cfg.update(tag='warp_%s_w%d' % ('noise' if i < 4 else 'eps', v),
                   phase=phase, end_note=phase + ' · 完成训练与终测',
                   warp=dict(variant='W%d' % v, success_raw=1000,
                             neutral_zone=v >= 1, drop_raw=20 if v >= 2 else 0,
                             lip_raw=50 if v >= 2 else 0, centers=[2984, 2920, 2856],
                             radius=5, lip_y=127))
        yield cfg


def destination(changes, missing):
    if not changes or missing:
        return None
    first = '%d-%d' % tuple(changes[0][2:])
    return first if first in TARGETS else None


class WarpRoute:
    """Track raw frames up to the first level transition. Coordinates are proxies."""
    def __init__(self, spec):
        self.spec = spec
        self.previous = None
        self.surface = False
        self.on_lip = False
        self.events = dict.fromkeys(MILESTONES)

    @property
    def neutral(self):
        return self.spec['neutral_zone'] and self.events['roof'] is not None

    def begin(self, decision, buttons):
        # Attribute down to the position before acting, including on the exit step.
        if self.on_lip and buttons == ['down'] and self.events['down'] is None:
            self.events['down'] = decision

    def frame(self, decision, info, reward):
        """Return training correction in raw units. Do not edit native returns."""
        prev = self.previous
        self.on_lip = False
        if (info.get('world'), info.get('stage')) != (1, 2) or any(
                info.get(k) is None for k in ('x_pos', 'y_pos')):
            self.previous = None
            return 0
        x, y = self.previous = int(info['x_pos']), int(info['y_pos'])
        # The normal horizontal pipe jumps past the entry to the roof. The
        # above-ground staircase overlaps the warp room's x and y ranges.
        if prev and 2550 < prev[0] < 2720 and prev[1] < 200 and 2800 < x < 2900 and x-prev[0] > 180:
            self.surface = True
        if self.surface:
            return 0
        e = self.events
        if e['roof'] is None:
            if 2700 <= x < 2800 and y >= 245:
                e['roof'] = decision
            else:
                return 0
        correction = 0
        if self.neutral and prev:
            # gym-super-mario-bros clips deaths to -15 and ignores |dx| > 5.
            # Work per NES step before frame-skip summation.
            dx = x - prev[0]
            if abs(dx) <= 5 and reward > -15:
                correction -= dx
        if e['drop'] is None and 2800 <= x <= 3080 and 65 <= y <= 165:
            e['drop'] = decision
            correction += self.spec['drop_raw']
        # Two consecutive heights exclude transient crossings during descent.
        if e['drop'] and prev and y == prev[1] == self.spec['lip_y']:
            self.on_lip = any(abs(x-center) <= self.spec['radius'] for center in self.spec['centers'])
            if self.on_lip and e['lip'] is None:
                e['lip'] = decision
                correction += self.spec['lip_raw']
        return correction

    def record(self, changes, missing):
        return dict(self.events, target=destination(changes, missing))


def counts(episodes):
    rows = [e['warp'] for e in episodes]
    result = Counter({k: sum(r[k] is not None for r in rows) for k in MILESTONES})
    result.update({k: sum(r['target'] == k for r in rows) for k in TARGETS})
    result['warps'] = sum(result[k] for k in TARGETS)
    result['episodes'] = len(rows)
    return result


def selection(row):
    key = (row['wins'], row.get('selection_raw', row['raw']))
    if 'goal_hits' in row:
        return (row['goal_hits'],) + key
    return (row['warps'],) + key if 'warps' in row else key
