"""Read atomic Gate 2B snapshots. No access to arbitrary paths or shell commands."""
import hashlib
import json
import re
import time

from .live import ROOT,RUNS,dump


def root_id(root):
    return hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]


def snapshot(root=RUNS):
    formal=root/'exp_gate2b_dqn_seed0'/'progress.json'
    checks=[p for p in root.glob('exp_check2b_*_seed0/progress.json')
            if re.fullmatch(r'exp_check2b_[0-9]+_seed0',p.parent.name)]
    check=max(checks,key=lambda p:p.stat().st_mtime,default=None)
    data={'time':time.time(),'formal':None,'smoke':None,'root_id':root_id(root)}
    for name,path in (('formal',formal),('smoke',check)):
        if not path or not path.is_file():
            continue
        d=json.loads(path.read_text())
        if d.get('name')!=path.parent.name:
            continue
        keys=('step','x','raw','td_loss','q_mean')
        history=d.get('history',[])
        # Downsample only for transport to the browser. Keep the latest full point.
        stride=max(1,(len(history)+199)//200)
        d['history']=[{k:r.get(k) for k in keys} for r in history[::stride]+
                      (history[-1:] if history and (len(history)-1)%stride else [])]
        d.pop('evaluation',None)
        data[name]=d
    return data


def page(frozen=None):
    template=(ROOT/'scripts/gate2b.html').read_text()
    return template.replace('/*SNAPSHOT*/null',dump(frozen).replace('<',r'\u003c'))
