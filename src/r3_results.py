"""Standard-library checks shared by scheduler, monitor and receiver."""
import csv
import io
import json
import time
import zipfile
from pathlib import Path
from .gate2b_monitor import root_id
from .live import RUNS,atomic,dump
from .r3 import TITLES,TARGETS,goal_hit,outcome
from .warp import selection,destination


def read(path):
    try:
        d=json.loads(path.read_text(encoding='utf8'))
        return d if isinstance(d,dict) else {}
    except (OSError,ValueError):
        return {}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def verify(path,cfg):
    done=read(path/'completion.json')
    total=cfg['total_steps']
    steps=list(range(cfg['eval_every'],total+1,cfg['eval_every']))
    labels=['dev_%09d'%s for s in steps]+['best','last']
    require(done.get('status')=='已完成' and done.get('step')==total and
            done.get('updates')==(total-cfg['learning_starts'])//cfg['train_every'] and
            done.get('initial_hash')!=done.get('final_hash') and read(path/'config.json')==cfg,
            '训练未完整结束或配置不符')
    require([r['label'] for r in done['evaluations']]==labels,'评估轮次不全')
    best=max(done['evaluations'][:-2],key=selection)
    hashes={}
    for label,row,step in zip(labels,done['evaluations'],steps+[best['step'],total]):
        d=read(path/(label+'.json'))
        n=cfg['dev_n'] if label.startswith('dev_') else cfg['test_n']
        require(d.get('summary')==row and row['step']==step and d['mode']=='argmax'
                and d['stall_steps'] is None and row['n']==len(d['episodes'])==n,'评估不符 '+label)
        if label.startswith('dev_'):
            hashes[step]=d['model_hash']
        require(hashes[step]==d['model_hash'],'评估哈希不符 '+label)
        hits=0
        for i,e in enumerate(d['episodes']):
            if label in ('best','last'):
                panel=cfg['test_panel'][i//3]
                require(e['seed']==panel[0] and e['reset_frames']==panel[i%3+1],'终测开局不符')
            else:
                require(e['seed']==10000+i//3,'开发开局不符')
            target=destination(e['level_changes'],e['level_missing'])
            hit=goal_hit(cfg['warp']['goal'],target)
            hits+=int(hit)
            require(e['warp']['target']==target and e['warp']['goal_hit']==hit and
                    e['end_reason']!='stall' and len(e['xy_action'])==e['decision_steps'],'逐局记录不符')
            filename=label+('.mp4' if not i else '_ep%02d.mp4'%(i+1))
            require(e['video']==filename and (path/filename).stat().st_size>0,'录像缺失 '+filename)
        require(row['goal_hits']==hits,'目标命中数不符')
        weight=('policy_%09d'%step if label.startswith('dev_') else label)+'.pt'
        with zipfile.ZipFile(path/weight) as z:
            require(z.testzip() is None,'权重文件损坏 '+weight)
    require(hashes[total]==done['final_hash'],'末次模型不符')
    return done


def snapshot(root=RUNS):
    state=read(root/'r3'/'state.json') or read(root/'r3'/'backup.json')
    rows=[]
    for k,j in state.get('jobs',{}).items():
        row={key:j.get(key) for key in ('name','gpu','status','note','goal','priority','started','finished')}
        row.update(id=k,title=TITLES[k[0]])
        if j.get('name') and Path(j['name']).name==j['name']:
            path=root/j['name']
            d=read(path/'progress.json') or read(path/'completion.json')
            if d:
                row.update({key:d.get(key) for key in ('step','total','time','elapsed','speed','eta','gpu_mib',
                           'updates','train_flags','train_warp','r3','first_targets','metrics','latest')})
                if j['status']=='运行中':
                    row['note']=d['note']
                row['available']=(path/'live.html').is_file()
                row['scores']={r['label'] if r['label'] in ('best','last') else 'dev':
                              {key:r.get(key) for key in ('goal_hits','warps','wins','n','targets','step','video')}
                              for r in d['evaluations']}
        rows.append(row)
    return dict(root_id=root_id(root),time=time.time(),rows=rows,**{k:state.get(k) for k in
        ('started','cutoff','finished','phase','heartbeat','note','deadline','smoke','latest_start')})


def summarize(root):
    folder=root/'r3'
    snap=snapshot(root)
    atomic(folder/'overview.json',dump(snap))
    buf=io.StringIO()
    w=csv.writer(buf)
    w.writerow(['run','status','goal','step','first_4','best_goal','last_goal','last_2','last_3',
                'last_4','last_flag','last_n','dev_unseen_goal','dev_unseen_n','directory'])
    paired={}
    for row in snap['rows']:
        results=row.get('scores',{}) if row['status']=='完成' else {}
        last=results.get('last',{})
        hold=[]
        if last:
            path=root/row['name']
            first=sorted(path.glob('dev_*.json'))[0]
            dev={e['reset_frames'] for e in read(first)['episodes']}
            hold=[e for e in read(path/'last.json')['episodes'] if e['reset_frames'] not in dev]
            paired[row['id']]=last['targets']['4-1']
        w.writerow([row['id'],row['status'],row['goal'],row.get('step'),(row.get('first_targets') or {}).get('4-1'),
                    results.get('best',{}).get('goal_hits'),last.get('goal_hits'),
                    *(last.get('targets',{}).get(t) for t in TARGETS),last.get('wins'),last.get('n'),
                    sum(e['warp']['goal_hit'] for e in hold) if hold else None,len(hold) if hold else None,row['name']])
    atomic(folder/'results.csv','\ufeff'+buf.getvalue())
    diffs={s:paired['F'+s]-paired['E'+s] for s in '1234' if 'E'+s in paired and 'F'+s in paired}
    atomic(folder/'paired.json',dump(dict(F_minus_E_4_1_out_of_30=diffs)))
