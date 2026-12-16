"""Launch a new isolated online run, retaining the original training and evaluation protocol."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def configuration(stage, tag, smoke=False, control=False):
    base = {'1a':'gate1a_ppo','1b':'gate1b_dqn','2a':'gate2a_ppo'}[stage]
    cfg = json.loads((ROOT/'configs'/(base+'.json')).read_text())
    if not tag.isidentifier() or not tag.isascii():
        raise ValueError('use an ASCII identifier for the new run')
    if control and not smoke:
        raise ValueError('control flag is for short comparisons')
    cfg.update(tag=tag, isolated=True, eval_workers=1 if control else 15)
    # This entry point explicitly runs a single stage, including on a fresh clone.
    cfg.pop('after_run',None)
    # Each run keeps its own live page. Existing groups continue to publish independently.
    if stage=='1b':
        cfg.update(resident_replay=not control, overlap_steps=not control)
    if smoke:
        steps = cfg['learning_starts']+5000 if stage=='1b' else 32768
        cfg.update(phase='独立短测 · '+base+(' · 对照' if control else ' · 优化'),
                   total_steps=steps,eval_every=steps,dev_n=2,test_n=2,
                   end_note='吞吐短测完成，不计入正式评估')
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['1a','1b','2a'])
    parser.add_argument('tag',help='unique output name, never reused')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--control', action='store_true')
    args = parser.parse_args()
    cfg = configuration(args.stage,args.tag,args.smoke,args.control)
    (ROOT/'runs').mkdir(exist_ok=True)
    if cfg['algorithm']=='dqn':
        from src.train_dqn_v2 import train
    else:
        from src.train_ppo import train
    train(cfg)


if __name__=='__main__':
    main()
