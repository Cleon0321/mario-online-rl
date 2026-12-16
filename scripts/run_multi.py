"""One detached supervisor, one fresh interpreter and one GPU per DQN run."""
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.live import RUNS, atomic, dump
from src.multi_2b import configurations, run_name, snapshot

SESSION = RUNS / 'multi2b'


def devices(mask):
    tokens = [str(i) for i in range(8)] if mask is None else [s.strip() for s in mask.split(',')]
    selected = tokens[:8]
    if (len(set(selected)) != 8 or
            not all(re.fullmatch(r'(?:0|[1-9][0-9]*|GPU-[a-fA-F0-9-]+)', s) for s in selected)):
        raise SystemExit('需要 8 张不同的可见 GPU。请检查 CUDA_VISIBLE_DEVICES 和作业分配。')
    return selected


def plan():
    print('仅预览 · 1-2 · 训练种子 0 · 8 × 200 万步 · 不会启动训练')
    print('可用 CPU', len(os.sched_getaffinity(0)), '· 磁盘剩余 GiB', round(shutil.disk_usage(RUNS).free / 2**30, 1))
    print('CUDA_VISIBLE_DEVICES =', os.getenv('CUDA_VISIBLE_DEVICES', '系统默认'))
    ids = devices(os.getenv('CUDA_VISIBLE_DEVICES'))
    for i, (gpu, cfg) in enumerate(zip(ids, configurations())):
        print('GPU', gpu, '· A%d' % (i % 4), 'NoisyNet' if i < 4 else 'ε-greedy',
              '· %d 动作 · +%d' % (len(cfg['actions']), cfg['flag_bonus_raw']), '·', run_name(cfg))
    print('请用 nvidia-smi 核对实际分配。启动命令为 bash gate2b.sh multi-train')


def status():
    for row in snapshot()['rows']:
        gpu = '槽位 %s' % row['slot'] if row['gpu'] is None else 'GPU %s' % row['gpu']
        result = row['results']
        scores = ' '.join('%s %d/%d' % (label, result[label]['wins'], result[label]['n'])
                          for label in ('dev', 'best', 'last') if label in result)
        print(gpu, row['mode'], row['group'], row['status'], '%d/%d' % (row['step'], row['total']),
              '%.1f 步/秒' % row['speed'] if row['speed'] else '', scores, row['note'])


def prepare(root=RUNS):
    folder = root / 'multi2b'
    configs = list(configurations())
    for path in [folder] + [root / run_name(cfg) for cfg in configs]:
        if path.exists():
            raise SystemExit('已有实验，未覆盖 %s。请查看 bash gate2b.sh multi-status' % path)
    ids = devices(os.getenv('CUDA_VISIBLE_DEVICES'))
    # The probe exits before the training interpreters fork their CPU workers.
    subprocess.run([sys.executable, '-c', '''
import torch
if torch.cuda.device_count() < 8:
    raise SystemExit('PyTorch 可用 GPU 不足 8 张，未启动训练')
for i in range(8):
    print(i, torch.cuda.get_device_name(i), torch.ones(1,device='cuda:%d'%i).item())
'''], env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(ids)), check=True)
    folder.mkdir()
    jobs = {}
    for gpu, cfg in zip(ids, configs):
        name = run_name(cfg)
        jobs[name] = dict(gpu=gpu)
        atomic(folder / (name + '.json'), dump(cfg))
    atomic(folder / 'state.json', dump(dict(started=time.time(), host=socket.gethostname(), jobs=jobs)))


def supervise(folder=SESSION):
    path = folder / 'state.json'
    state = json.loads(path.read_text())
    jobs = state['jobs']
    running = {}
    for cfg in configurations():
        name = run_name(cfg)
        job = jobs[name]
        args = [sys.executable, '-B', '-u', '-m', 'src.train_dqn_v2', str(folder / (name + '.json'))]
        try:
            with (folder / (name + '.log')).open('x') as log:
                proc = subprocess.Popen(args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=job['gpu']),
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            job['pid'] = proc.pid
            running[name] = proc
        except OSError as exc:
            print(name, exc, flush=True)
            job['exit'] = 1
        atomic(path, dump(state))
    while running:
        for name, proc in list(running.items()):
            code = proc.poll()
            if code is not None:
                jobs[name]['exit'] = code
                del running[name]
                atomic(path, dump(state))
        if running:
            time.sleep(2)
    return int(any(j['exit'] for j in jobs.values()))


if __name__ == '__main__':
    sys.exit(supervise())
