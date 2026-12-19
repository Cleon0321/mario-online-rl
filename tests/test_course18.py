from src.course import config, ORDER, NAMES, TWO, SIMPLE
from scripts import course_run
import os

def test_course_matrix():
    assert sorted(ORDER)==sorted(NAMES) and len(ORDER)==18
    assert sum(config(k)['total_steps'] for k in ORDER)==50_000_000
    for k in 'ABCD':
        c=config(k)
        assert c['actions']==(SIMPLE if k in 'AB' else TWO)
        assert c['stack_size']==(1 if k in 'AC' else 4)
    for k1,k2,seed in [('O','P',1),('Q','R',2)]:
        a,b=config(k1),config(k2)
        assert a['seed']==b['seed']==seed
        assert a['flag_bonus_raw']==100 and b['flag_bonus_raw']==500
        assert {k for k in a if a[k]!=b[k]}=={'course','tag','phase','flag_bonus_raw'}
    for k in 'ADO':
        assert config(k,True)['tag']!=config(k)['tag']

def test_course_gpu_selection(monkeypatch):
    pid=str(os.getpid())
    def query(kind,fields):
        if kind=='gpu':
            return [['5','GPU-a','A100','76000','4'],['7','GPU-b','A100','78000','2']]
        return [['GPU-a',pid]]
    monkeypatch.setattr(course_run,'query',query)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    assert course_run.resources(['5','7'],{})[0]=={'7':'GPU-b'}
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-a')
    assert not course_run.resources(['5','7'],{})[0]
    assert course_run.resources(['5','7'],{pid:'5'})[0]=={'5':'GPU-a'}

def test_course_scalar_file(tmp_path):
    from src.tb_writer import ScalarWriter
    import pytest
    tb=pytest.importorskip('tensorboard.backend.event_processing.event_accumulator')
    w=ScalarWriter(tmp_path)
    w.add_scalar('train/td_loss',0.125,3000000)
    w.close()
    event=tb.EventAccumulator(str(tmp_path)).Reload().Scalars('train/td_loss')[0]
    assert (event.step,event.value)==(3000000,0.125)

def test_course_coin_and_sparse_do_not_modify_eval():
    from src.course_features import CourseEnv
    from src.mario_env_v2 import MarioEnv
    import numpy as np
    for key in 'GIJ':
        cfg=config(key)
        a,b=CourseEnv(cfg,0,training=False),MarioEnv(cfg,0,training=False)
        try:
            a.reset()
            b.reset()
            for i in range(8):
                x,r,*_=a.step(i%2)
                y,s,*_=b.step(i%2)
                assert r==s and np.array_equal(x,y)
        finally:
            a.close()
            b.close()
