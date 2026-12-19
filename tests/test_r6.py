from collections import Counter
import json
import torch
from src.r6 import schedule,config,SPEC,read,panel
from src.r5b_ppo import normalize_by_level
from src.r6_train import Accounting

def test_factorial():
    p=read(SPEC)
    assert len(set(j['id'] for j in p['jobs']))==32
    assert len({tuple(sorted(m.items())) for m in p['methods'].values()})==8
    episodes=Counter()
    for i in range(8):
        js=[j for j in p['jobs'] if j['gpu']==i]
        assert sorted(len(j['train_levels']) for j in js)==[4,8,12,16]
        for j in js:
            c=config(p,j)
            e=c['evaluation']
            n=len(c['train_levels'])
            assert e['rng_tasks'][-1]=='continuous'
            assert not set(c['train_levels']).intersection(e['test_levels'])
            assert set(e['test_levels'])==set(e['primary_levels'])|set(e['variant_to_source'])
            assert c['matched'] in e['dev_rollouts'] and c['matched']*8192//n==761856
            episodes['train_decisions']+=c['base']['total_steps']
            episodes['dev_episodes']+=len(panel(c,False))*n*len(e['dev_rollouts'])
            episodes['final_episodes']+=len(panel(c,True))*len(e['final_tasks'])*4
            if n<16:
                episodes['matched_extra_episodes']+=len(panel(c,True))*len(e['test_levels'])*2
    episodes['all_episodes']=sum(v for k,v in episodes.items() if k.endswith('episodes'))
    assert episodes==p['totals']

def test_full_windows_and_resume():
    p=read(SPEC)
    for j in p['jobs']:
        c=config(p,j)
        levels=c['train_levels']
        state=dict(mastery={t:float(t!='1-1') for t in levels})
        total=Counter()
        for w in range(62):
            used=Counter()
            for k in range(24):
                idx=24*w+k+1
                tasks=schedule(c,state,idx)
                if k%2:
                    assert tasks==prev
                if k==11:
                    resumed=json.loads(json.dumps(state))
                    resumed['mastery']={}
                    assert tasks==schedule(c,resumed,idx)
                prev=tasks
                used.update(tasks)
            assert used=={t:2*n for t,n in state['quota'].items()}
            assert min(used.values())>=96//len(levels)
            if not c['job']['adaptive'] or w==0:
                assert set(used.values())=={192//len(levels)}
            total.update(used)
        assert sum(total.values())*1024==12189696

def test_r6_labels_and_credit():
    x=torch.tensor([4.,1.,6.,3.,2.])
    assert normalize_by_level(x,torch.tensor([15,8,15,8,5]),16).tolist()==[-1,-1,1,1,0]
    cc=Accounting()
    for dx,ground in [(2,False),(3,False),(1,True),(4,False)]:
        cc.update(dx,ground)
    assert (cc.held,cc.released,cc.pending)==(9,5,4)
