"""Course supplement. Configurations and audit tools work without torch."""
from .r4 import ROOT, read, write, digest

RUNS = ROOT/'runs'
PORT = 8778
SIMPLE = [['NOOP'], ['right'], ['right','A'], ['right','B'], ['right','A','B'], ['A'], ['left']]
TWO = SIMPLE[1:3]
COMPLEX = SIMPLE + [['left','A'], ['left','B'], ['left','A','B'], ['down'], ['up']]
NAMES = dict(zip('ABCDEFGHIJKLMNOPQR', [
    '7 动作 · 单帧', '7 动作 · 四帧', '2 动作 · 单帧', '2 动作 · 四帧',
    'D · v1 降采样', '12 动作 · 四帧', 'D · 粘性动作 25%', 'D · 原生奖励',
    'D · 金币 +10', 'D · 稀疏奖励', 'D · 末两帧取最大', 'D · 重复 2 帧',
    'D · v2 像素简化', 'D · v3 矩形简化',
    'A0 · +100 · 种子 1', 'A2 · +500 · 种子 1', 'A0 · +100 · 种子 2', 'A2 · +500 · 种子 2']))
# Spread CPU-heavy PPO tasks over the queue. Keep the paired controls first.
ORDER = 'ABCDOPEFGHQRIJKLMN'
SMOKE = 'ADO'

def config(key, smoke=False):
    ppo = key in 'OPQR'
    c = read(ROOT / ('configs/gate2a_ppo.json' if ppo else 'configs/gate1b_dqn.json'))
    c.pop('monitor_group', None)
    c.pop('after_run', None)
    if ppo:
        c.update(seed=1 if key in 'OP' else 2, actions=SIMPLE, flag_bonus_raw=100 if key in 'OQ' else 500,
                 total_steps=2000000, track_level=[1,2], test_seed0=40000)
    else:
        c.update(actions=SIMPLE if key in 'AB' else COMPLEX if key=='F' else TWO,
                 stack_size=1 if key in 'AC' else 4, frame_skip=2 if key=='L' else 4,
                 max_pool=key=='K', resident_replay=True, overlap_steps=True, eval_every=250000,
                 env_id='SuperMarioBros-1-1-v'+{'E':'1','M':'2','N':'3'}.get(key,'0'),
                 flag_bonus_raw=0 if key in 'HJ' else 100, coin_bonus=10 if key=='I' else 0,
                 sticky_prob=0.25 if key=='G' else 0., sparse=key=='J', test_seed0=20000)
    c.update(course=key, isolated=True, record_all=ppo, eval_workers=3, save_periodic=False,
             tag=('checkcourse_' if smoke else 'course_')+key,
             phase=key+' · '+NAMES[key], end_note='独立测试已结束，等待 CAM 校验')
    if smoke:
        steps=4096 if ppo else 1500
        c.update(seed=731, total_steps=steps, eval_every=steps, dev_n=3, test_n=3, max_episode_steps=64)
        if ppo:
            c.update(rollout_steps=128)
        else:
            c.update(learning_starts=1000, replay_capacity=4000)
    return c

def folder(key, smoke=False):
    c=config(key,smoke)
    return RUNS/('exp_%s_seed%d'%(c['tag'],c['seed']))
