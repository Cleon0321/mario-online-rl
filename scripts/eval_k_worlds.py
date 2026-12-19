"""Frozen R5B K transfer. Run from the repository as python -m scripts.eval_k_worlds."""
import os,sys,json,time,platform,copy,signal
from pathlib import Path
import multiprocessing as mp
import importlib.metadata as md
import numpy as np
import torch
import cv2
import imageio.v2 as imageio
from src.r4 import read,write,digest,panel
from src.r4_env import World,level
from src.r4_eval import load
from src.r4_ppo import policy
from src.r4_results import require

ALL=[f'{w}-{s}' for w in range(1,9) for s in range(1,5)]
TASKS=['run1','run2']+ALL[4:]+['run%d'%w for w in range(3,9)]
MODES=['argmax','sample']
LABELS=['last','best']
SHA='1397fd99cbb2c45e46fcafaac10110656cc9997d04bb0694ef4a5a6fb0a54b04'
NET={}

def environment(task,seed):
    if not task.startswith('run'):
        return World(CFG,task,seed,False)
    # Boot through the library's standard level reset, then let the game
    # advance across stages. No gameplay memory writes or action overrides.
    first=task[-1]+'-1'
    c=copy.deepcopy(CFG)
    c['continuous']['ordered_path']=ALL[ALL.index(first):]+['end']
    if first!='1-1':
        c['continuous']['environment']='SuperMarioBros-'+first+'-v0'
    env=World(c,'continuous',seed,False)
    game=env._raw_env.unwrapped
    if first!='1-1':
        require(game.is_single_stage_env,'unexpected level boot')
        game._target_world=None
    require(not game.is_single_stage_env,'stage stop still active')
    # At the final castle use the same flag predicate as standalone 8-4.
    # There is no next world to await in the native ending cutscene.
    done=game._get_done
    game._get_done=lambda: done() or (game._world==8 and game._stage==4 and game._flag_get)
    return env

def identity(arg):
    label,task,mode,seed,off,noop=arg
    return f'{label}/{task}/{mode}-{seed}-{off}'

@torch.no_grad()
def play(arg):
    label,task,mode,seed,off,noop=arg
    path=OUT/identity(arg)
    vid=path.with_suffix('.mp4')
    tmp=path.with_suffix('.tmp.mp4')
    rec=path.with_suffix('.json')
    if rec.exists():
        row=read(rec)
        require(row['key']==list(arg) and digest(vid)==row['sha256'],'cached data changed')
        return (identity(arg),row['end_reason'],row['decision_steps'])
    signal.alarm(240)
    net=NET[label]
    idx=TASK_INDEX[task]
    rng=np.random.default_rng(np.random.SeedSequence([401,idx,seed,off]))
    env=environment(task,seed)
    try:
        obs=env.reset(seed,skip_reset_draws=off)
        require(env.reset_frames==noop,'opening')
        start=env.at
        actions=bytearray()
        total=0.
        with imageio.get_writer(str(tmp),fps=15,codec='libx264',macro_block_size=1,
                            ffmpeg_params=['-threads','1','-preset','ultrafast','-crf','26']) as video:
            video.append_data(env.rgb_frame())
            while True:
                logits,_=net(torch.from_numpy(obs[None]))
                a=int(logits.argmax().item()) if mode=='argmax' else int(rng.choice(8,p=logits[0].double().softmax(0).numpy()))
                actions.append(48+a)
                obs,r,term,cut,details=env.step(a)
                total+=r
                video.append_data(env.rgb_frame())
                if term or cut:
                    break
        row=details[-1]
        if task.startswith('run') and env.at=='8-4' and '8-4' in row['flags'] and row['end_reason']=='native_end':
            row['clears'].append('8-4')
            row.update(success=True,end_reason='game_clear')
        require(row['end_reason']!='stall' and total==row['raw_return'] and tmp.stat().st_size>100,'invalid episode')
        if row['end_reason']=='transition_review' and row['level_changes']:
            src,dst=row['level_changes'][-1][2:]
            if dst in ALL and ALL.index(dst)>ALL.index(src)+1:
                row['end_reason']='warp'
        row.update(key=arg,start=start,stop=env.at,actions=actions.decode(),label=label,mode=mode,task=task,seed=seed,offset=off,
                   video=str(vid.relative_to(OUT)),sha256=digest(tmp))
        tmp.replace(vid)
        write(rec,row)
        return (identity(arg),row['end_reason'],row['decision_steps'])
    finally:
        signal.alarm(0)
        env.close()

def main():
    global CFG,OUT,TASK_INDEX
    root=Path(sys.argv[1])
    OUT=Path(sys.argv[2])
    workers=int(sys.argv[3])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(0)
    CFG=read(root/'config.json')
    frozen=read(root/'locked.json')
    require(frozen['last']['sha256']==SHA and CFG['job']['id']=='K' and CFG['training_seed']==11,'wrong K')
    for lab in LABELS:
        ck=frozen[lab]
        net=policy(CFG['job'],CFG['base'])
        load(net,root/ck['file'],ck['sha256'])
        NET[lab]=net.requires_grad_(False)
        for task in TASKS:
            (OUT/lab/task).mkdir(parents=True,exist_ok=True)
    rngtasks=CFG['evaluation']['rng_tasks']
    TASK_INDEX={t:rngtasks.index('continuous') if t=='run1' else rngtasks.index(t) if t in rngtasks else 10+i for i,t in enumerate(TASKS)}
    require(len(set(TASK_INDEX.values()))==len(TASKS),'seed id collision')
    starts=panel(CFG,True)
    assert len(starts)==len(set(x[2] for x in starts))==30
    spec=dict(config=CFG,checkpoints=frozen,panel=starts,task_rng=TASK_INDEX,seed_sequence=['401','task_rng','seed','offset'],
              code={f:digest(Path(f)) for f in ['scripts/eval_k_worlds.py','src/r4_env.py','src/r4_ppo.py','src/ppo.py','src/mario_env_v2.py']},
              versions={n:md.version(n) for n in ['torch','gym','gym-super-mario-bros','nes-py','numpy']},
              python=platform.python_version(),device='cpu',weights=LABELS,modes=MODES,ordered=ALL)
    require(read(OUT/'manifest.json',spec)==spec,'use a fresh output folder')
    write(OUT/'manifest.json',spec)
    args=[(lab,task,m,*s) for lab in LABELS for s in starts for m in MODES for task in TASKS]
    start=time.monotonic()
    print('Starting',len(args),workers,flush=True)
    steps=0
    with mp.get_context('fork').Pool(workers) as pool:
        for n,(name,end,decisions) in enumerate(pool.imap_unordered(play,args,chunksize=1),1):
            steps+=decisions
            if n%50==0 or n==len(args) or end not in ('flag_get','game_clear','game_timeout','death'):
                print(n,len(args),name,end,steps,round(time.monotonic()-start,2),flush=True)
    write(OUT/'finished.json',dict(count=len(args),steps=steps,seconds=time.monotonic()-start))

if __name__=='__main__':
    main()
