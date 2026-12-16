"""Locked 1-2 factorial design and preflight checks."""
import json
import math
from pathlib import Path
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'configs/gate2a_ppo.json'
ORDER=('A0','A2','A1','A3')


def configs(deadline):
    base=json.loads(BASE.read_text())
    for field in ('monitor_group','after_run'):
        base.pop(field,None)
    base.update(total_steps=2_000_000,lr_steps=5_000_000,isolated=True,save_periodic=True,
                eval_workers=15,test_seed0=40000,track_level=[1,2],stop_at=deadline-90)
    for name in ORDER:
        actions=SIMPLE_MOVEMENT+([['down']] if name in ('A1','A3') else [])
        bonus=500 if name in ('A2','A3') else 100
        yield name,dict(base,tag='plan_'+name.lower(),actions=actions,flag_bonus_raw=bonus,
                        phase='方案一 · %s · 1-2 · %d 动作 · +%d'%(name,len(actions),bonus),
                        end_note=name+' 已结束 · 200 万步及独立评估完成')


def smoke(deadline):
    return dict(dict(configs(deadline))['A3'],tag='plan_check8',total_steps=16384,
                phase='八动作管线短测',end_note='流程短测，不计入对照',eval_every=16384,
                max_episode_steps=48,dev_n=2,test_n=2,eval_workers=2)


def verify(cfg):
    from .train_ppo import rollout_plan,last_lr_start,entropy_weight
    from .ppo import ppo_action_count
    original=json.loads(BASE.read_text())
    reference=list(rollout_plan(original))
    plan=list(rollout_plan(cfg))
    assert cfg['env_id']=='SuperMarioBros-1-2-v0' and cfg['seed']==0 and not cfg['icm']
    assert cfg['record_all'] and cfg['sample_eval'] and cfg['dev_n']==15 and cfg['test_n']==30
    assert cfg['eval_every']==500000 and cfg['eval_workers']==15 and cfg['test_seed0']==40000
    assert plan==reference[:248] and sum(plan)==2_000_000
    end=last_lr_start(cfg)
    assert end==sum(reference[:-1])
    step=updates=0
    for batch in plan:
        assert entropy_weight(cfg,step)==.02
        lr=cfg['lr']+(cfg['lr_end']-cfg['lr'])*step/end
        updates+=math.ceil(batch/cfg['batch_size'])*cfg['epochs']
        step+=batch
    assert updates==31264
    return dict(actions=ppo_action_count(cfg),epochs=len(plan),last_lr=lr,updates=updates,lr_end_step=end)
