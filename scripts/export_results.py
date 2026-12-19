"""Summarize a completed experiment without reading or loading its weights."""
import argparse
import csv
import json
from pathlib import Path


def report(inputs,out):
    out.mkdir(parents=True,exist_ok=True)
    evaluations,episodes,runs=[],[],[]
    for folder in inputs:
        run=json.loads((folder/'completion.json').read_text())
        cfg=json.loads((folder/'config.json').read_text())
        assert run['status']=='已完成' and run['step']==cfg['total_steps']
        assert run['initial_hash']!=run['final_hash']
        meta=dict(run=folder.name,level=cfg['env_id'],algorithm=cfg['algorithm'],seed=cfg['seed'],
                  steps=run['step'],updates=run['updates'],seconds=run['elapsed'],
                  decisions_per_second=run['speed'],initial_hash=run['initial_hash'],final_hash=run['final_hash'])
        runs.append(meta)
        if cfg.get('warp'):
            meta.update(variant=cfg['warp']['variant'], exploration='NoisyNet' if cfg.get('noisy_net') else 'epsilon',
                        train_flags=run['train_flags'],first_warp=run['first_warp'],
                        **{'train_'+k:v for k,v in run['train_warp'].items()})
        history={}
        with (folder/'events.jsonl').open() as events:
            for line in events:
                event=json.loads(line)
                if event['type']=='update':
                    history[event['step']]=event
        for item in run['evaluations']:
            d=json.loads((folder/(item['label']+'.json')).read_text())
            row=d['summary']
            assert d['stall_steps'] is None
            assert row['n']==len(d['episodes']) and row['wins']==sum(e.get('normal_flag_get',e['flag_get']) for e in d['episodes'])
            if item['label'].startswith('last'):
                assert d['model_hash']==run['final_hash']
            h=history.get(row['step'],{})
            key=dict(run=folder.name,label=row['label'],mode=d['mode'],step=row['step'])
            evaluations.append(dict(**key,wins=row['wins'],n=row['n'],raw_return=row['raw'],max_x=row['x'],
                death=row['death'],game_timeout=row['timeout'],left=row['action_dist'].get('left'),
                noop=row['action_dist'].get('NOOP'),down=row['action_dist'].get('down'),
                q_mean=h.get('q_mean'),td_loss=h.get('td_loss'),approx_kl=h.get('approx_kl'),
                entropy=h.get('entropy'),model_hash=d['model_hash']))
            if cfg.get('warp'):
                assert row['warps']==sum(e['warp']['target'] is not None for e in d['episodes'])
                evaluations[-1].update(**row['warp'],left_a=row['action_dist'].get('left+A'))
            for index,e in enumerate(d['episodes'],1):
                episodes.append(dict(**key,episode=index,eval_seed=e['seed'],reset_frames=e['reset_frames'],
                    steps=e['decision_steps'],episode_frames=e['episode_frames'],raw_return=e['raw_return'],
                    max_x=e['max_x'],native_flag=int(e['flag_get']),win=int(e.get('normal_flag_get',e['flag_get'])),
                    end_reason=e['end_reason'],changes=json.dumps(e.get('level_changes'))))
                if cfg.get('warp'):
                    episodes[-1].update(video=e['video'],**e['warp'])
    for name,rows in [('runs',runs),('evaluations',evaluations),('episodes',episodes)]:
        print(name,len(rows))
        with (out/(name+'.csv')).open('x',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    report(args.inputs,args.out)
