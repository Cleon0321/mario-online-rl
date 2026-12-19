"""Synthetic panels, no emulator or GPU involved."""
import io

import pytest
from scripts import r5b_incremental as relay
from src.r4 import panel, read, write, digest
from src.r5b import config, make_plan


def mock_job(root, plan, job):
    folder = root/job['id']
    (folder/'logs').mkdir(parents=True)
    c = config(plan, job)
    b, e = c['base'], c['evaluation']
    n = b['rollouts']
    write(folder/'config.json', c)
    write(folder/'run.json', dict(job=job, seed=11, initial='initial'))
    tasks = c['train_levels']
    for i in range(1, n+1):
        f = folder/'logs'/('%05d.json'%i)
        write(f, dict(rollout=i, actions=[8192], tasks=tasks*(8//len(tasks)), frames=8192, episodes=0))
        f.with_suffix('.gz').write_bytes(b'x'*40)
    def assessment(label, ck, final):
        dest = folder/label
        dest.mkdir()
        modes = e['final_modes'] if final else e['dev_modes']
        levels = e['final_tasks'] if final else tasks
        counts = {m:dict.fromkeys(levels,0) for m in modes}
        episodes = []
        for mode in modes:
            for task in levels:
                for seed,offset,noop in panel(c,final):
                    name = '%s-%s-%d-%d.mp4'%(mode,task,seed,offset)
                    (dest/name).write_bytes(b'x'*101)
                    episodes.append(dict(mode=mode,task=task,seed=seed,offset=offset,reset_frames=noop,
                                         video=name,action_counts=[1]+[0]*7,decision_steps=1,level_steps={task:1},
                                         end_reason='death',success=False,adjustment=0,actions='0'))
        write(dest/'results.json',dict(checkpoint=ck,episodes=episodes,counts=counts))
        return counts
    keys = []
    for i in range(n//8,n+1,n//8):
        ck = folder/('round-%04d.pt'%i)
        ck.write_bytes(b'checkpoint')
        keys.append(dict(rollout=i,file=ck.name,sha256=digest(ck)))
        assessment('dev-%04d'%i,keys[-1],False)
    lock = dict(last=keys[-1],best=keys[0])
    write(folder/'locked.json',lock)
    write(folder/'completion.json',dict(locked=lock,finished=1))
    write(folder/'exit.json',0)
    (folder/'resume.pt').write_bytes(b'excluded')
    write(folder/'progress.json',dict(step=n*8192,levels=dict.fromkeys(tasks,n*8192//len(tasks)),
        updates=n*128,frames=n*8192,fingerprint='final',episodes=0,gpu='mock',counts={},wins={},
        best_rollout=keys[0]['rollout'],restarts=0,last=assessment('last',lock['last'],True),
        best=assessment('best',lock['best'],True)))


def test_incremental(tmp_path,monkeypatch):
    monkeypatch.setattr(relay,'RUNS',tmp_path/'sender')
    monkeypatch.setattr(relay,'IMPORTS',tmp_path/'receiver')
    root = relay.RUNS/'formal'
    root.mkdir(parents=True)
    plan = make_plan(8)
    write(root/'plan.json',plan)
    for job in plan['jobs']:
        if job['id'] not in 'IJ':
            mock_job(root,plan,job)
    dest = relay.IMPORTS/('r5b-incremental-'+relay.batch(plan))
    def snapshot(wait=False):
        stream = io.BytesIO()
        relay.send(stream,set(relay.known_tokens()),wait)
        return stream.getvalue()
    first = snapshot()
    with pytest.raises(ValueError):
        relay.receive(io.BytesIO(first[:len(first)//2]))
    assert 0<len(list(relay.known_tokens()))<14
    retry = snapshot()
    assert len(retry)<len(first)
    relay.receive(io.BytesIO(retry))
    assert len(list(relay.known_tokens()))==14 and not (dest/'verified.json').exists()
    assert not list(dest.rglob('resume.pt')) and not (dest/'I').exists()
    for k in 'IJ':
        mock_job(root,plan,relay.JOBS[k])
    write(root/'done.json',dict(episodes=15600,finished=2))
    last = snapshot(True)
    assert len(last)<len(first)//4
    with pytest.raises(ValueError,match='SHA-256'):
        relay.receive(io.BytesIO(last.replace(b'x'*101,b'y'*101,1)))
    assert len(list(relay.known_tokens()))==14
    relay.receive(io.BytesIO(last))
    assert read(dest/'verified.json')['episodes']==15600
    assert len(snapshot())<10000
    relay.receive(io.BytesIO(snapshot()))


def test_unsafe_path(tmp_path):
    with pytest.raises(ValueError, match='文件条目异常'):
        relay.save_group(io.BytesIO(b'x'),tmp_path,make_plan(8),
                         dict(job='A',token='mock',files=[['../unsafe',1]]))
