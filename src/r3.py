"""R3 protocol, training-only shaping and per-pipe telemetry. No policy inputs."""
from collections import Counter
from copy import deepcopy
import hashlib
import json

from .live import ROOT
from .warp import WarpRoute, TARGETS

PLAN = ROOT / 'docs' / 'warp_r3_15h.json'
TITLES = dict(A='任意管 · 原始位移', B='任意管 · 下落后取消位移分',
              C='4 号 · 原始位移', D='4 号 · 下落后取消位移分',
              E='4 号 · 延长探索', F='4 号 · 接近奖励', G='4 号 · 接近奖励与左+A',
              H='4 号 · 局部 RND', I='3 号 · 延长探索', J='3 号 · 接近奖励')
PIPE_EVENTS = ('near', 'top', 'aligned', 'press')


def protocol():
    return json.loads(PLAN.read_text(encoding='utf-8'))


def configurations():
    plan = protocol()
    digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    area = plan['area']
    for wave in plan['queue']:
        for key in wave['ids']:
            group, seed = key[0], int(key[1:])
            cfg = deepcopy(plan['base'])
            item = plan['conditions'][group]
            if item['append_left_A']:
                cfg['actions'].append(['left','A'])
            cfg.update(seed=seed, tag='r3_'+group.lower(), r3_id=key, priority=wave['priority'],
                       phase='R3 · '+key+' · '+TITLES[group], end_note='训练与独立终测完成',
                       plan_sha256=digest, test_panel=plan['evaluation']['final_seed_noops'],
                       test_seed0=plan['evaluation']['final_seed_noops'][0][0],
                       warp=dict(item, variant=group, success_raw=plan['goal']['bonus_raw'],
                                 neutral_zone=False, drop_raw=0, lip_raw=0,
                                 centers=[area['lip_x_by_destination'][t] for t in TARGETS],
                                 lip_y=area['lip_y'], radius=area['proxy_radius']))
            if item['auxiliary']=='rnd':
                cfg['rnd']=plan['after_drop']['rnd']
            yield cfg


def goal_hit(goal, target):
    return target in TARGETS and goal in ('any',target)


def outcome(e):
    if e['level_missing']:
        return 'other_or_unverified'
    if e['level_changes']:
        return e['warp']['target'] or 'other_or_unverified'
    if e['normal_flag_get']:
        return 'normal_flag'
    return {'death':'death_before_change','game_timeout':'timeout_before_change',
            'decision_time_limit':'timeout_before_change','environment_time_limit':'timeout_before_change'
           }.get(e['end_reason'],'other_or_unverified')


def aggregate(episodes):
    c=Counter()
    for e in episodes:
        w=e['warp']
        c[outcome(e)]+=1
        c['goal_hits']+=int(w['goal_hit'])
        c['stall']+=int(e['end_reason']=='stall')
        c['progress_raw']+=w['progress_raw']
        c['rnd_raw']+=w.get('rnd_raw',0.)
        c['native_raw']+=e.get('level_raw',0.)
        c['crossing_down']+=int(w['target'] is not None and w['crossing_down'])
        for target,detail in w['pipes'].items():
            for event in PIPE_EVENTS:
                c[event+'_'+target]+=int(detail[event] is not None)
    return c


class R3Route(WarpRoute):
    def __init__(self,spec):
        super().__init__(spec)
        self.peak=0
        self.min_x=None
        self.button_down=False
        self.pipes={t:dict(near=None,top=None,aligned=None,press=None,distance=None) for t in TARGETS}
        self.goal_x=dict(zip(TARGETS,spec['centers'])).get(spec['goal'])

    def begin(self,decision,buttons):
        super().begin(decision,buttons)
        self.button_down=buttons==['down']
        if self.button_down and self.on_lip:
            for target,x in zip(TARGETS,self.spec['centers']):
                pipe=self.pipes[target]
                if abs(self.previous[0]-x)<=self.spec['radius'] and pipe['press'] is None:
                    pipe['press']=decision

    def frame(self,decision,info,reward):
        previous=self.previous
        # Keep the R2 route detector. Its earlier neutral zone and bonuses are disabled.
        super().frame(decision,info,reward)
        if self.surface or not self.events['drop'] or not self.previous or reward<=-15:
            return 0
        x,y=self.previous
        dx=x-previous[0] if previous else 0
        correction=-dx if self.spec['neutral_after_drop'] and abs(dx)<=5 else 0
        self.min_x=x if self.min_x is None else min(self.min_x,x)
        height=self.spec['lip_y']
        for target,center in zip(TARGETS,self.spec['centers']):
            pipe=self.pipes[target]
            gap=abs(x-center)
            distance=gap+abs(y-height)
            if pipe['distance'] is None or distance<pipe['distance']:
                pipe['distance']=distance
            if gap<=16 and pipe['near'] is None:
                pipe['near']=decision
            if gap<=16 and previous and previous[1]==y==height and pipe['top'] is None:
                pipe['top']=decision
            if self.on_lip and gap<=self.spec['radius'] and pipe['aligned'] is None:
                pipe['aligned']=decision
        if self.spec['auxiliary']=='progress':
            score=max(0,192-abs(x-self.goal_x)-abs(y-height))
            if score>self.peak:
                correction+=2*(score-self.peak)
                self.peak=score
        return correction

    def record(self,changes,missing):
        row=super().record(changes,missing)
        row.update(goal_hit=goal_hit(self.spec['goal'],row['target']),progress_raw=2*self.peak,
                   min_x_after_drop=self.min_x,pipes=self.pipes,crossing_down=self.button_down)
        return row
