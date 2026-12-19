from pathlib import Path
import pytest
from scripts.run_r5 import assign
from src.r5 import config,make_plan,jobs,calibrate
from src.r5_env import Credit,LandingWorld

def test_pairs():
    plan=calibrate([400,400,500,500]*2)
    assert 15.2<plan['nominal_frames']/1000/3600<=15.5
    for j in jobs():
        c=config(plan,j)
        b=c['base']
        assert b['total_steps']*b['frame_skip']==plan['nominal_frames']
        assert b['gamma']**(4//j['skip'])==pytest.approx(.99)
        assert b['stall_steps_per_level']*j['skip']==800
        assert b['rollouts']//c['evaluation']['dev_rollout_period']==16
        assert c['train_levels']==['1-3']
        assert c['training_seed']==11+j['slot']//4

def test_placement():
    lines='0,uuid0,A100,79000,1,0\n5,uuid5,A100,80999,1,0\n7,uuid7,A100,80999,1,0'
    mapping=assign(['5','7'],lines)
    assert [s[0] for s in mapping.values()]==list('57757557')
    assert all(x[0]=='5' for x in assign(['5','7'],lines,['uuid5']).values())
    with pytest.raises(ValueError):
        assign(['7'],lines.replace('uuid7,A100,80999,1,0','uuid7,A100,80000,1190,10'))

def test_air_credit():
    c=Credit()
    assert c.update(3,True)==0
    assert c.update(3,False)==-3
    assert c.update(-2,False)==0
    assert c.update(2,False)==-2
    assert c.update(0,False)==0
    assert c.update(0,True)==5
    assert c.update(0,True)==0
    assert c.update(30,False)==0
    assert c.update(2,False)==-2
    assert c.update(0,False,True)==2
    assert c.update(1,False)==-1
    assert Credit().update(0,True)==0

def test_diagnostics_do_not_steer():
    from types import SimpleNamespace
    # Recorded coordinates used as sensor fixtures only, never sent to a model.
    w=LandingWorld.__new__(LandingWorld)
    w.game=SimpleNamespace(_y_viewport=1,ram={29:1})
    w.training=True
    w.defer=True
    w.shelf=True
    w.stable=0
    w.landed=w.beyond=False
    w.credit=Credit()
    w.x=w.before=595
    w.y=159
    w.dx=3
    w.episode_steps=61
    w.adjustment=0
    w.events=[]
    w.trace=[]
    w.flight=None
    for x,y,ground in [(598,165,0),(601,169,0),(604,169,0),(607,166,0),
                       (610,159,1),(630,223,1),(633,223,1),(636,223,1),(639,223,1)]:
        w.game.ram[29]=1-ground
        w.native_step=lambda a:(None,1,False,dict(x_pos=x,y_pos=y,flag_get=False))
        w.track(4)
        if x==604:
            assert w.credit.pending==9
    assert w.landed and w.adjustment==0
    assert w.events[0]['end']==[610,159]
