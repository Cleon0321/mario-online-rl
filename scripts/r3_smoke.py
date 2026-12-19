"""End-to-end GPU preflight on an isolated run. Never counts as a formal run."""
import argparse
import time
from src.r3 import configurations
from src.r3_results import verify
from src.live import RUNS
from src.multi_2b import run_name

def smoke(group,steps):
    from src.train_dqn_v2 import train
    import torch
    from src.r3_rnd import LocalRND
    import numpy as np
    cfg=next(x for x in configurations() if x['r3_id']==group+'1')
    cfg.update(tag='checkr3_%s_%d'%(group.lower(),time.time_ns()),total_steps=steps,eval_every=steps,
               dev_n=2,test_n=2,eval_workers=2,max_episode_steps=96,
               phase='R3 · '+group+' 流程短测',end_note='短测完成 · 不计入结果')
    train(cfg)
    result=verify(RUNS/run_name(cfg),cfg)
    if group=='H':
        # A short run seldom reaches the roof. Probe the independent predictor separately.
        rnd=LocalRND(cfg)
        obs=np.random.default_rng(421).integers(0,256,(4,4,84,84),dtype=np.uint8)
        w=next(rnd.predict.parameters()).detach().clone()
        for i in range(8):
            rnd.apply((0.,)*4,obs,(True,)*4,(None,)*4)
        assert rnd.updates==1 and torch.isfinite(torch.tensor(rnd.loss)) and not torch.equal(w,next(rnd.predict.parameters()))
    print('R3_SMOKE_OK',group,run_name(cfg),round(result['speed'],1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['H','G'])
    p.add_argument('--steps',choices=(11000,15000),type=int,default=15000)
    args=p.parse_args()
    smoke(args.group,args.steps)
