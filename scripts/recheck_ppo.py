"""Read-only, post-hoc diagnostics. Outputs never participate in checkpoint selection."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment import Run, seed_all
from src.live import RUNS, atomic, dump
from src.ppo import Policy,ppo_action_count
from src.dqn import model_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--source',default='exp_gate2a_ppo_seed0',
                        help='existing checkpoint directory name under runs/')
    parser.add_argument('--step', type=int, default=1000000)
    parser.add_argument('--seed0', type=int, default=30000)
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if not args.tag.isidentifier() or min(args.workers,args.episodes)<1:
        parser.error('invalid name or count')
    if not args.source.isidentifier() or not args.source.startswith('exp_'):
        parser.error('source must be an experiment directory name')
    folder = RUNS/args.source
    src = folder/('policy_%09d.pt'%args.step)
    weights = torch.load(str(src), map_location='cpu')
    cfg = dict(weights['config'], tag=args.tag, phase='1-2 · 补充复测', isolated=True,
               eval_workers=args.workers, eval_seed0=args.seed0, eval_n=args.episodes,
               frozen_checkpoint=str(src), greedy=args.greedy)
    cfg.pop('stop_at',None)
    assert cfg['algorithm']=='ppo' and weights['step']==args.step
    job = Run(cfg)
    try:
        if args.workers>1:
            job.prepare_evaluation()
        seed_all(cfg)
        model = Policy(cfg['stack_size'],ppo_action_count(cfg))
        model.load_state_dict(weights['model'])
        assert model_hash(model)==weights['model_hash']
        model.cuda()
        job.step = args.step
        job.live.log('frozen', sha256=weights['model_hash'], checkpoint=str(src))
        start = time.monotonic()
        row = job.evaluate(model, 'check', args.episodes, args.seed0, sample=not args.greedy)
        elapsed = time.monotonic()-start
        result = dict(checkpoint=src.name, eval_seed0=args.seed0, seconds=elapsed, **row)
        if args.greedy and args.seed0==10000 and args.episodes==cfg['dev_n']:
            ref = json.loads((folder/('dev_%09d.json'%args.step)).read_text())
            new = json.loads((job.path/'check.json').read_text())
            assert ref['model_hash']==new['model_hash']
            result['differences'] = {
                str(i+1):[k for k in old if k!='video' and old[k]!=now[k]]
                for i,(old,now) in enumerate(zip(ref['episodes'],new['episodes']))
                if any(old[k]!=now[k] for k in old if k!='video')}
        atomic(job.path/'diagnosis.json', dump(result))
        print(dump(result),flush=True)
        job.live.finish('已完成','仅复测已冻结权重，未更新参数')
    except BaseException as exc:
        job.live.finish('异常',repr(exc))
        raise
    finally:
        job.close()


if __name__=='__main__':
    main()
