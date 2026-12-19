"""Run from repo root with python3 -m scripts.analyze_r6. No environment interactions."""
from collections import Counter, defaultdict
from statistics import median
import csv
from src.r4 import read, digest, write
from src.r6 import RUNS, config, verify_training, checked_panel, require

root=RUNS/'formal'
out=RUNS.parent/'analysis/r6'
plan=read(root/'plan.json')
ev=plan['evaluation']
test=ev['test_levels']
main=ev['primary_levels']
variants=ev['variant_to_source']
w1=plan['jobs'][0]['train_levels'][:4]
methods=sorted(plan['methods'])
sizes=[4,8,12,16]

def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def collect():
    complete=read(root/'complete.json')
    locked=read(root/'locked.json')
    raw,train,dev,notable=[],[],[],[]
    initial=set()
    audit=Counter()
    for j in plan['jobs']:
        k=j['id']
        path=root/k
        c=config(plan,j)
        n=len(c['train_levels'])
        s=read(path/'progress.json')
        initial.add(read(path/'run.json')['initial'])
        require(read(path/'train.exit.json')==read(path/'final.exit.json')==0,k)
        require(read(path/'completion.json')==complete['groups'][k],k)
        lock=verify_training(path,c)
        require(lock==locked[k]==complete['groups'][k]['locked'],k)
        audit.update(steps=s['step'],updates=s['updates'],frames=s['frames'],restarts=s['restarts'],
                     best_equals_last=int(lock['best']==lock['last']),groups=1)
        for t in j['train_levels']:
            train.append(dict(job=k,task=t,steps=s['levels'][t],episodes=s['completed'].get(t,0),
                              wins=s['wins'].get(t,0),unpaid=s['water']['unpaid'] if t=='2-2' else '',
                              held=s['water']['held'] if t=='2-2' else ''))
        for d in s['dev']:
            i=d['rollout']
            actual=read(path/('dev-%04d'%i)/'results.json')['counts']['argmax']
            require(actual==d['wins'],k)
            audit['dev']+=n*15
            dev.append(dict(job=k,rollout=i,matched=int(i==c['matched']),wins=sum(actual.values()),
                            w1=sum(actual[t] for t in w1),episodes=n*15))
        for label in ['last','best','matched']:
            if label=='matched':
                if n==16:
                    require(complete['groups'][k]['results'][label]['source']=='last',k)
                    continue
                c['evaluation']['final_tasks']=test
            r=checked_panel(path,c,label,lock[label],True)
            require(r['counts']==complete['groups'][k]['results'][label]['counts'],k)
            audit[label]+=len(r['episodes'])
            for x in r['episodes']:
                t=x['task']
                row=dict(job=k,label=label,mode=x['mode'],task=t,seed=x['seed'],offset=x['offset'],
                         noop=x['reset_frames'],win=int(x['success']),x=x['max_x'],reason=x['end_reason'],
                         raw=x['raw_return'],decisions=x['decision_steps'],clears=len(x['clears']),
                         last100_horizontal=sum(x['actions'][-100:].count(a) for a in '12346'))
                raw.append(row)
                if x['end_reason']=='warp' or (t in test and x['success']) or x['max_x']>=60000:
                    notable.append(dict(row,video=str((path/label/x['video']).relative_to(root))))
        print(k,flush=True)
    require(len(initial)==1 and len(raw)==complete['final_episodes']==126720 and
            audit['dev']==38400 and audit['steps']==390070272,'total')
    save('episodes',raw)
    save('train',train)
    save('dev',dev)
    save('notable',notable)
    write(out/'audit.json',dict(audit,initial=list(initial)[0],plan_sha256=digest(root/'plan.json')))
    return raw

def summarize(raw):
    by=defaultdict(list)
    for x in raw:
        for label in ([x['label'],'matched'] if x['label']=='last' and x['job'].endswith('16')
                      and x['task'] in test else [x['label']]):
            by[x['job'],label,x['mode'],x['task']].append(x)
    levels=[]; models=[]; diff=[]; effects=[]
    for (k,l,m,t),rows in sorted(by.items()):
        require(len(rows)==30,k)
        ends=Counter(x['reason'] for x in rows)
        levels.append(dict(job=k,label=l,mode=m,task=t,wins=sum(x['win'] for x in rows),
                           deaths=ends['death'],timeouts=ends['game_timeout'],warp=ends['warp'],
                           median_x=median(x['x'] for x in rows),suspect_x=sum(x['x']>=60000 for x in rows)))
    for l in ['last','best','matched']:
        for m in ev['final_modes']:
            metrics={}
            for j in plan['jobs']:
                k=j['id']
                def wins(ts):
                    return sum(x['win'] for t in ts for x in by[k,l,m,t])
                def rate(ts):
                    return round(wins(ts)*100/(30*len(ts)),5) if l!='matched' else ''
                primary=[x for t in main for x in by[k,l,m,t]]
                row=dict(job=k,label=l,mode=m,train_pct=rate(j['train_levels']),world1_pct=rate(w1),
                         continuous=wins(['continuous']) if l!='matched' else '',primary=wins(main),
                         variants=wins(variants),maps_won=sum(wins([t])>0 for t in test),
                         deaths=sum(x['reason']=='death' for x in primary),
                         timeouts=sum(x['reason']=='game_timeout' for x in primary))
                models.append(row)
                metrics[k]=row
            def compare(a,b,t):
                def points(j):
                    return {(x['seed'],x['offset'],x['noop']):x['x'] for x in by[j,l,m,t]}
                v,u=points(a),points(b)
                require(v.keys()==u.keys(),t)
                return [v[i]-u[i] for i in v if max(v[i],u[i])<60000]
            for t in main:
                for n in sizes[1:]:
                    pool=[]
                    for method in methods:
                        a,b=method+('%02d'%n),method+'04'
                        z=compare(a,b,t)
                        pool.extend(z)
                        diff.append(dict(label=l,mode=m,task=t,contrast=a+'-'+b,n=len(z),median_delta=median(z) if z else ''))
                    diff.append(dict(label=l,mode=m,task=t,contrast='%02d-04'%n,n=len(pool),median_delta=median(pool)))
            for n in sizes:
                for factor in ['curriculum','entropy','normalization','bundle']:
                    pairs=plan['contrasts'][factor]
                    for pair in ([pairs] if isinstance(pairs,str) else pairs):
                        a,b=[metrics[v+('%02d'%n)] for v in pair.split('-')]
                        keys=['primary','variants']+(['train_pct','world1_pct','continuous'] if l!='matched' else [])
                        effects.append(dict(label=l,mode=m,size=n,factor=factor,pair=pair,
                                            **{key:round(a[key]-b[key],5) if key in keys else ''
                                               for key in ['primary','variants','train_pct','world1_pct','continuous']}))
    for name,rows in [('levels',levels),('models',models),('distance',diff),('effects',effects)]:
        save(name,rows)

if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    summarize(collect())
