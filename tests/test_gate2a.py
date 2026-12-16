import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from src.ppo_queue import predecessor,wait_for_ppo
from src.train_ppo import rollout_plan,entropy_weight
from src.experiment import route_hint
from src.mario_env_v2 import MarioEnv


def config():
    return json.loads((Path(__file__).resolve().parents[1]/'configs/gate2a_ppo.json').read_text())


def test_queued_until_completed(tmp_path,monkeypatch):
    cfg=config()
    root=tmp_path/cfg['after_run']
    root.mkdir()
    (root/'config.json').write_text(json.dumps(dict(algorithm='ppo',env_id='SuperMarioBros-1-1-v0',total_steps=3000000)))
    state=dict(status='运行中',step=3000000,total=3000000,note='最终评估中',pid=os.getpid(),time=1)
    (root/'progress.json').write_text(json.dumps(state))
    assert not predecessor(root)[0]
    done=root/'completion.json'
    def finish(_):
        done.write_text(json.dumps(dict(state,status='已完成')))
    monkeypatch.setattr('src.ppo_queue.time.sleep',finish)
    job=SimpleNamespace(cfg=cfg,live=Mock())
    wait_for_ppo(job,root=tmp_path)
    assert [c.kwargs['status'] for c in job.live.pulse.call_args_list]==['排队中','运行中']
    assert [c.args[0] for c in job.live.log.call_args_list]==['queued','released']
    for result in [dict(state,status='异常'),dict(state,status='已完成',step=2000000)]:
        done.write_text(json.dumps(result))
        with pytest.raises(RuntimeError):
            predecessor(root)
    done.unlink()
    (root/'progress.json').write_text(json.dumps(dict(state,pid=999999999)))
    with pytest.raises(RuntimeError):
        predecessor(root)


def test_plan_and_coefficients():
    cfg=config()
    seen=0
    boundaries=[]
    for size in rollout_plan(cfg):
        assert size%16==0 and 4096<=size<=8192
        assert entropy_weight(cfg,seen)==(.02 if seen<2000000 else .01)
        seen+=size
        if seen%500000==0:
            boundaries.append(seen)
    assert seen==5000000
    assert boundaries==list(range(500000,5000001,500000))
    cfg.update(total_steps=3000000,align_eval=False)
    assert list(rollout_plan(cfg))==[8192]*366+[1728]


def test_level_and_eval_isolation():
    cfg=config()
    env=MarioEnv(cfg,seed=42,training=False)
    try:
        obs=env.reset()
        assert env.stall_steps is None and obs.shape==(4,84,84)
        _,r,_,_,info=env.step(0)
        assert (info['world'],info['stage'])==(1,2)
        assert r==info['raw_reward'] and 'y_pos' in info
    finally:
        env.close()


def test_high_stall_is_only_a_hint():
    trace=[[3200,212,3]]*150
    info=dict(max_x=3200,end_reason='game_timeout',flag_get=False)
    assert route_hint(info,trace)=='roof_or_warp_review'
    assert route_hint(dict(info,flag_get=True,end_reason='flag_get'),trace)=='flag_get'
