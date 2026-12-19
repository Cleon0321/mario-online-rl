"""Parallel frozen evaluation. Each task owns its reset stream and optional policy RNG."""
import inspect
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch
import imageio.v2 as imageio

from .r4 import digest, panel, progress, read, write
from .r4_env import World
from .r4_ppo import decide, initial, policy


def load(net, file, expected):
    if digest(file) != expected:
        raise ValueError('changed checkpoint '+str(file))
    options = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    net.load_state_dict(torch.load(str(file), map_location='cpu', **options))
    net.eval()


def init_worker(net, cfg, world=World):
    global model, spec, env_type
    torch.set_num_threads(1)
    model, spec, env_type = net, cfg, world


@torch.no_grad()
def play(args):
    path, task, mode, seed, offset, noop = args
    rng = None
    if mode == 'sample':
        evaluation = spec['evaluation']
        idx = evaluation.get('rng_tasks', evaluation['final_tasks']).index(task)
        rng = np.random.default_rng(np.random.SeedSequence([401, idx, seed, offset]))
    env = env_type(spec, task, seed, False)
    name = '%s-%s-%d-%d.mp4' % (mode, task, seed, offset)
    tmp = path / ('.'+name)
    try:
        obs = env.reset(seed, skip_reset_draws=offset)
        if env.reset_frames != noop:
            raise ValueError('opening mismatch')
        memory = initial(model, 1, 'cpu')
        total = 0.
        with imageio.get_writer(str(tmp), fps=60//spec['base']['frame_skip'], codec='libx264', macro_block_size=1,
                                ffmpeg_params=['-threads','1','-preset','veryfast','-crf','25']) as video:
            video.append_data(env.rgb_frame())
            while True:
                logits, _, memory = decide(model, torch.from_numpy(obs[None]), memory)
                if rng is None:
                    a = logits.argmax().item()
                else:
                    prob = logits[0].double().softmax(0).numpy()
                    a = int(rng.choice(len(prob), p=prob))
                obs, r, end, cut, details = env.step(a)
                video.append_data(env.rgb_frame())
                total += r
                if end or cut:
                    break
        row = details[-1]
        if row['end_reason'] == 'stall' or total != row['raw_return'] or tmp.stat().st_size < 100:
            raise ValueError('bad frozen episode')
        tmp.replace(path / name)
        return dict(row, seed=seed, offset=offset, mode=mode, video=name)
    finally:
        env.close()


class Evaluator:
    def __init__(self, cfg, job, world=World, model_factory=policy):
        self.cfg = cfg
        with torch.random.fork_rng(devices=[]):
            self.net = model_factory(job, cfg['base']).eval().share_memory()
        self.pool = mp.get_context('fork').Pool(cfg['evaluation']['workers_per_job'],
                                                init_worker, (self.net, cfg, world))

    def close(self):
        self.pool.terminate()
        self.pool.join()

    def run(self, path, state, label, checkpoint, final):
        load(self.net, path / checkpoint['file'], checkpoint['sha256'])
        e = self.cfg['evaluation']
        tasks = e['final_tasks'] if final else self.cfg['train_levels']
        modes = e['final_modes'] if final else e['dev_modes']
        dest = path / label
        dest.mkdir()
        items = [(dest, task, mode, *p) for mode in modes for p in panel(self.cfg, final) for task in tasks]
        records = []
        start = time.monotonic()
        progress(path, state, phase=label, evaluated=0, expected=len(items))
        for row in self.pool.imap_unordered(play, items):
            records.append(row)
            if len(records) % 8 == 0 or len(records) == len(items):
                progress(path, state, evaluated=len(records), eval_seconds=time.monotonic()-start)
        records.sort(key=lambda r: (r['mode'], r['task'], r['seed'], r['offset']))
        counts = {m: {t: sum(r['success'] for r in records if r['task']==t and r['mode']==m)
                      for t in tasks} for m in modes}
        report = dict(checkpoint=checkpoint, counts=counts, episodes=records, seconds=time.monotonic()-start)
        write(dest / 'results.json', report)
        return report
