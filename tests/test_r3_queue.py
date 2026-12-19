"""Exercise scheduler selection and recovery without allocating a GPU."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import run_r3 as queue
from src.r3_results import snapshot,verify
from src.live import atomic,dump


def test_priority_deadline():
    s=queue.initial(1000,list('01234567'))
    assert len(queue.pending(s,1000))==32
    assert queue.pending(s,1000)[8:10]==['I1','J1']
    assert queue.pending(s,s['latest_start']) and not queue.pending(s,s['latest_start']+.1)
    s['jobs']['G1'].update(status='完成',started=1000,finished=1000+225*60)
    assert not queue.pending(s,s['latest_start']-60)
    assert s['cutoff']+45*60==s['deadline']==1000+15*3600


def test_queue_refill_and_partial_failures(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'RUNS',tmp_path)
    monkeypatch.setattr(queue,'BASE',tmp_path/'r3')
    monkeypatch.setattr(queue,'STATE',queue.BASE/'state.json')
    queue.BASE.mkdir()
    ids=list('01234567')
    s=queue.initial(queue.time.time(),ids)
    calls=[]
    def issue(s,key,gpu):
        j=s['jobs'][key]
        j.update(name='exp_r3_'+key,status='运行中',started=queue.time.time(),gpu=gpu)
        calls.append((key,gpu))
        return SimpleNamespace(poll=lambda:1,returncode=1),{}
    monkeypatch.setattr(queue,'issue',issue)
    monkeypatch.setattr(queue.time,'sleep',lambda _:None)
    monkeypatch.setattr(queue.shutil,'disk_usage',lambda _:SimpleNamespace(free=200*2**30))
    queue.supervise(s,ids)
    assert len(calls)==32 and calls[8]==('I1','0') and calls[31]==('F4','7')
    assert s['phase']=='结束'
    assert all(j['status']=='失败' for j in s['jobs'].values())
    queue.STATE.write_text('')
    assert len(snapshot(tmp_path)['rows'])==32
    assert (queue.BASE/'results.csv').is_file()
    assert not json.loads((queue.BASE/'paired.json').read_text())['F_minus_E_4_1_out_of_30']


def test_manager_protects_results(tmp_path,monkeypatch):
    s=queue.initial(queue.time.time(),list('01234567'))
    s['jobs']['A1'].update(status='完成',name='exp_r3_a_seed1',started=100,finished=10200)
    s['jobs']['B1'].update(status='运行中',name='exp_r3_b_seed1')
    monkeypatch.setattr(queue,'ROOT',tmp_path)
    restored=queue.restore(s,list('01234567'))
    assert restored['jobs']['A1']['status']=='完成'
    j=restored['jobs']['B1']
    assert j['status']=='排队' and j['attempts'][0]['name']=='exp_r3_b_seed1'
    assert len(queue.pending(s,queue.time.time()))==31
    assert restored['deadline']==s['started']+900*60


def test_no_partial_acceptance(tmp_path):
    atomic(tmp_path/'completion.json','')
    with pytest.raises(ValueError):
        verify(tmp_path,queue.CONFIGS['A1'])
    atomic(tmp_path/'completion.json',dump(dict(status='已完成',step=500000)))
    with pytest.raises(ValueError):
        verify(tmp_path,queue.CONFIGS['A1'])
