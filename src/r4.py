"""R4 protocol and filesystem helpers. No CUDA, model or emulator imports here."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs' / 'r4'
SPEC = ROOT / 'docs/r4_world1_8gpu.json'


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except FileNotFoundError:
        return default


def write(path, data):
    temp = path.with_name('.%s.%d.tmp' % (path.name, os.getpid()))
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf8')
    temp.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            sha.update(block)
    return sha.hexdigest()


def config(smoke=False):
    cfg = read(SPEC)
    if smoke:
        # Touch all paths with fresh random weights. No held-out tasks.
        cfg['id'] += '_smoke'
        cfg['training_seed'] = 731
        cfg['base'].update(rollouts=2, total_steps=16384, decision_cap_per_level=96)
        cfg['evaluation'].update(dev_rollout_period=2, dev_seed_noops=[[10000, 5]],
                                 final_tasks=['1-1', 'continuous'], final_seed_noops=[[50000, 4]],
                                 workers_per_job=2)
        cfg['schedules']['curriculum'] = [[1, 16, 0, 0, 0, 0], [1, 6, 10, 0, 0, 0]]
        for name in ('single', 'uniform', 'mixed'):
            cfg['schedules'][name][0][0] = 2
    return cfg


def schedule(cfg, job):
    """Keep every environment that can stay on its current task."""
    tasks = cfg['train_levels'] + ['continuous']
    n = cfg['base']['num_envs']
    slots = [None] * n
    for count, *row in cfg['schedules'][job['schedule']]:
        assert sum(row) == n and len(row) == len(tasks) and min(row) >= 0
        remaining = dict(zip(tasks, row))
        for i, task in enumerate(slots):
            if remaining.get(task, 0):
                remaining[task] -= 1
            else:
                slots[i] = None
        free = iter(t for t in tasks for _ in range(remaining[t]))
        slots = [t or next(free) for t in slots]
        for _ in range(count):
            yield tuple(slots)


def panel(cfg, final):
    rows = cfg['evaluation']['final_seed_noops' if final else 'dev_seed_noops']
    return [(seed, off, noop) for seed, *frames in rows for off, noop in enumerate(frames)]


def progress(path, state, **fields):
    state.update(updated=time.time(), **fields)
    write(path / 'progress.json', state)
