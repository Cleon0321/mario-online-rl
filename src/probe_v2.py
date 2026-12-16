"""Frozen checkpoint analysis only. No gradients, parameter updates or exports to training."""
import csv
import json
from collections import Counter
from multiprocessing import get_context

import torch
import numpy as np
import imageio.v2 as imageio

from .dqn import QNetwork, model_hash
from .mario_env import MarioEnv
from .live import RUNS, Live, atomic, dump

OUT=RUNS/'exp_gate0_diagnosis_seed0'


def run_group(task):
    tag,source,eps,count,trace=task
    state=torch.load(str(RUNS/source),map_location='cpu')
    model=QNetwork(state['online']['layers.9.bias'].numel())
    model.load_state_dict(state['online'])
    assert model_hash(model)==state['model_sha256']
    model.eval()
    env=MarioEnv(state['config'],10000)
    names=['+'.join(a) for a in env.actions]
    results=[]
    video=tag+'.mp4'
    for i in range(count):
        seed=10000+i//3
        if i%3==0:
            env._rng=np.random.default_rng(seed)
            env._env.seed(seed)
        rng=np.random.default_rng([seed,i%3,92])
        obs=env.reset()
        steps=[]
        writer=imageio.get_writer(str(OUT/video),fps=15,codec='libx264',macro_block_size=1) if i==0 else None
        try:
            if writer:
                writer.append_data(env.rgb_frame())
            while True:
                with torch.no_grad():
                    q=model(torch.from_numpy(obs[None]))[0].numpy()
                a=int(rng.integers(len(names))) if rng.random()<eps else int(q.argmax())
                obs,r,t,tr,info=env.step(a)
                steps.append((len(steps)+1,int(info['x_pos']),names[a],dump(q.tolist()),int(info['max_x'])))
                if writer:
                    writer.append_data(env.rgb_frame())
                if t or tr:
                    break
        finally:
            if writer:
                writer.close()
        if trace:
            with (OUT/(tag+'_ep%d.csv'%(i+1))).open('w') as f:
                w=csv.writer(f)
                w.writerow(['step','x_pos','action','q_values','max_x'])
                w.writerows(steps)
        first=next(s[0] for s in steps if s[4]==info['max_x'])
        results.append(dict(seed=seed,episode=i%3,reset_frames=env.reset_frames,decision_steps=len(steps),
            max_x=info['max_x'],end_reason=info['end_reason'],flag_get=info['flag_get'],
            raw_return=info['episode_raw_reward'],action_counts=Counter(s[2] for s in steps),
            after_max=Counter(s[2] for s in steps[first:])))
        atomic(OUT/(tag+'.count'),str(i+1))
    env.close()
    row=dict(label=tag+' ε='+str(eps),wins=sum(x['flag_get'] for x in results),n=count,
        x=float(np.mean([x['max_x'] for x in results])),raw=float(np.mean([x['raw_return'] for x in results])),
        death=sum(x['end_reason']=='death' for x in results),
        timeout=sum(x['end_reason']=='game_timeout' for x in results),video=video)
    atomic(OUT/(tag+'.json'),dump(dict(summary=row,episodes=results,source=source,eval_eps=eps,
                                       step=state['step'],sha256=state['model_sha256'])))
    return row


def main():
    import time
    torch.set_num_threads(1)
    tasks=[('2_0_last','action_search_20261203/two_actions/seed0/last_policy.pt',0,2,True),
           ('5_0_last','action_search_20261203/right_five/seed0/last_policy.pt',0,2,True),
           ('7_2_last','baseline/seed2/last_policy.pt',0,2,True)]
    for seed in range(3):
        for eps in (0,.02):
            tasks.append(('7_%d_best_%s'%(seed,'eps02' if eps else 'greedy'),
                          'baseline/seed%d/best.pt'%seed,eps,15,seed==2 and not eps))
    OUT.mkdir()
    atomic(OUT/'config.json',dump(dict(tasks=tasks,seed=10000,training=False,device='cpu')))
    live=Live(OUT,'Gate 0 · 冻结权重复查',sum(t[3] for t in tasks),'局','只读推理 · 旧版预处理')
    try:
        with get_context('fork').Pool(6) as pool:
            jobs=[pool.apply_async(run_group,(t,)) for t in tasks]
            while jobs:
                for job in list(jobs):
                    if job.ready():
                        live.evaluated(job.get())
                        jobs.remove(job)
                n=sum(int(p.read_text()) for p in OUT.glob('*.count'))
                live.pulse(step=n,speed=n/(time.time()-live.start),
                           note='只读推理 · 已完成 %d / %d 组'%(len(tasks)-len(jobs),len(tasks)))
                if jobs:
                    time.sleep(3)
        live.finish('已完成','冻结权重复查完成 · 等待在线短测')
    except BaseException as e:
        live.finish('异常',str(e))
        raise

if __name__=='__main__':
    main()
