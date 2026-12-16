"""Check historical evidence using only the Python standard library."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import math

ROOT=Path(__file__).resolve().parents[1]/'results'


def rows(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def check():
    runs={r['run']:r for r in rows('runs.csv')}
    by_label=defaultdict(list)
    episodes=rows('episodes.csv')
    for e in episodes:
        by_label[e['run'],e['label']].append(e)
    evaluations=rows('evaluations.csv')
    assert len(runs)==7 and len(evaluations)==len(by_label)==168 and len(episodes)==2910
    for v in evaluations:
        run=runs[v['run']]
        assert run['initial_hash']!=run['final_hash']
        batch=by_label.pop((v['run'],v['label']))
        assert len(batch)==int(v['n']) and sum(int(e['win']) for e in batch)==int(v['wins'])
        for key in ('max_x','raw_return'):
            avg=sum(float(e[key]) for e in batch)/len(batch)
            assert math.isclose(float(v[key]),avg,abs_tol=1e-6)
        if v['label'].startswith('last'):
            assert v['model_hash']==run['final_hash']
            assert int(run['steps'])==int(v['step'])
        if v['label']=='last':
            print(v['run'],v['wins']+'/'+v['n'])
    audit=rows('route_audit.csv')
    assert len(audit)==960
    index={(e['run'],e['label'],e['episode']):e for e in episodes}
    seen=set()
    for a in audit:
        key=('exp_plan_'+a['group'].lower()+'_seed0',a['label'],a['episode'])
        assert key not in seen and a['win']==index[key]['win']
        seen.add(key)
        if a['archived_clip']:
            assert (ROOT/a['archived_clip']).is_file()
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,path=line.split('  ',1)
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    print('OK: 7 runs, 168 evaluations, 2910 episodes, 960 route checks, file digests')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Do not use python -O for archive verification')
    check()
