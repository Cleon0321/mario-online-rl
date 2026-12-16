"""Run the online experiments on the selected server and GPU."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'


def trial_config(group,seed):
    from src.plan_a import configs,verify
    if seed<0 or seed>2**32-1:
        raise ValueError('seed must fit uint32')
    cfg=dict(configs(0))[group]
    verify(cfg)
    cfg.pop('stop_at')
    cfg.update(seed=seed,tag='trial_'+group.lower(),phase=cfg['phase']+' · seed '+str(seed))
    return cfg


def gate2b_config(short=False):
    cfg=json.loads((ROOT/'configs/gate2b_dqn.json').read_text())
    if short:
        cfg.update(tag='check2b_'+str(time.time_ns()),total_steps=15000,eval_every=15000,
                   dev_n=2,test_n=2,eval_workers=2,max_episode_steps=96,test_seed0=50000,
                   phase='Gate 2B · GPU 短测',end_note='短测完成 · 不计入正式结果')
    return cfg


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','smoke','train','trial','serve','gate2b'])
    parser.add_argument('--smoke',action='store_true',help='Gate 2B: 15k pipeline check only')
    parser.add_argument('--group',choices=['A0','A1','A2','A3'])
    parser.add_argument('--seed',type=int)
    parser.add_argument('--hours',type=float,help='train only, default 6')
    parser.add_argument('--port',type=int,default=8766)
    args=parser.parse_args()
    if args.smoke and args.mode!='gate2b':
        parser.error('--smoke is for gate2b only')
    if args.mode=='trial':
        if args.group is None or args.seed is None:
            parser.error('trial requires --group and --seed')
    elif args.group is not None or args.seed is not None:
        parser.error('--group and --seed apply to trial only')
    if args.hours is not None and (args.mode!='train' or not 0.025<args.hours<float('inf')):
        parser.error('--hours applies to train only and must exceed 90 seconds')
    os.chdir(ROOT)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    RUNS.mkdir(exist_ok=True)
    py=[sys.executable,'-u']
    if args.mode=='serve':
        os.execv(sys.executable,py+['scripts/watch_live.py','--serve',str(args.port)])
    if args.mode=='gate2b':
        cfg=gate2b_config(args.smoke)
        path=RUNS/('exp_%s_seed%d'%(cfg['tag'],cfg['seed']))
        if path.exists():
            parser.error('Existing run protected: '+str(path))
        print('Output:',path,flush=True)
        # Fork CPU workers only in a fresh process without an initialized CUDA runtime.
        from src.train_dqn_v2 import train
        train(cfg)
        return
    from src.plan_a import configs,verify,smoke
    for name,cfg in configs(int(time.time())+21600):
        print(name,verify(cfg))
    print('CPUs',len(os.sched_getaffinity(0)),'disk free GiB',round(shutil.disk_usage(RUNS).free/2**30,1),
          'CUDA_VISIBLE_DEVICES',os.environ.get('CUDA_VISIBLE_DEVICES','system default'))
    if args.mode=='check':
        subprocess.run(py+['-m','pytest','-q','tests','-p','no:cacheprovider','--disable-warnings'],check=True)
        return
    if args.mode=='train' and (RUNS/'exp_plan_a').exists():
        parser.error('Plan A output exists. Use a fresh clone for another full campaign.')
    if args.mode=='trial':
        cfg=trial_config(args.group,args.seed)
        path=RUNS/('exp_%s_seed%d'%(cfg['tag'],cfg['seed']))
        if path.exists():
            parser.error('Trial already exists at '+str(path))
    # Only the child opens CUDA. The training process must fork workers before CUDA.
    subprocess.run(py+['-c','import torch; print(torch.__version__,torch.cuda.get_device_name(0)); '
                        'print("GPU matmul",torch.mm(torch.ones(2,2,device="cuda"),'
                        'torch.ones(2,2,device="cuda"))[0,0].item())'],check=True)
    if args.mode in ('smoke','trial'):
        from src.train_ppo import train
        if args.mode=='smoke':
            cfg=smoke(int(time.time())+900)
            cfg['tag']='check8_'+str(time.time_ns())
        train(cfg)
        return
    deadline=int(time.time()+(args.hours or 6.)*3600)
    os.execv(sys.executable,py+['scripts/plan_a.py','--deadline',str(deadline)])


if __name__=='__main__':
    main()
