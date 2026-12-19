"""Eight independent DQN processes on eight GPUs or four explicitly shared GPUs."""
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


def devices(mask, per_gpu='1'):
    if per_gpu not in ('1', '2'):
        raise SystemExit('MARIO_JOBS_PER_GPU 仅支持 1 或 2')
    tokens = [str(i) for i in range(8)] if mask is None else [s.strip() for s in mask.split(',')]
    if per_gpu == '2' and len(tokens) != 4:
        raise SystemExit('每卡两组时，必须通过 CUDA_VISIBLE_DEVICES 明确指定 4 张可用卡')
    selected = tokens[:8]
    if (len(set(selected)) != 8 // int(per_gpu) or
            not all(re.fullmatch(r'(?:0|[1-9][0-9]*|GPU-[a-fA-F0-9-]+)', s) for s in selected)):
        raise SystemExit('GPU 个数或编号不正确。请检查 CUDA_VISIBLE_DEVICES 和作业分配。')
    return selected


def allocation():
    per_gpu = os.getenv('MARIO_JOBS_PER_GPU', '1')
    ids = devices(os.getenv('CUDA_VISIBLE_DEVICES'), per_gpu)
    # Both exploration strategies for the same action/reward pair share a GPU.
    return ids, ids * int(per_gpu)


def plan():
    print('仅预览 · 1-2 · 训练种子 0 · 8 × 200 万步 · 不会启动训练')
    print('可用 CPU', len(os.sched_getaffinity(0)), '· 磁盘剩余 GiB', round(shutil.disk_usage(RUNS).free / 2**30, 1))
    print('CUDA_VISIBLE_DEVICES =', os.getenv('CUDA_VISIBLE_DEVICES', '系统默认'))
    ids, assignments = allocation()
    print(len(ids), '张卡 · 每卡', 8 // len(ids), '组')
    for i, (gpu, cfg) in enumerate(zip(assignments, configurations())):
        print('GPU', gpu, '· A%d' % (i % 4), 'NoisyNet' if i < 4 else 'ε-greedy',
              '· %d 动作 · +%d' % (len(cfg['actions']), cfg['flag_bonus_raw']), '·', run_name(cfg))
    print('请用 nvidia-smi 核对实际分配。保留本次 GPU 环境变量后运行 bash gate2b.sh multi-train')


def status():
    for row in snapshot()['rows']:
        gpu = '槽位 %s' % row['slot'] if row['gpu'] is None else 'GPU %s' % row['gpu']
        result = row['results']
        scores = ' '.join('%s %d/%d' % (label, result[label]['wins'], result[label]['n'])
                          for label in ('dev', 'best', 'last') if label in result)
        print(gpu, row['mode'], row['group'], row['status'], '%d/%d' % (row['step'], row['total']),
              '%.1f 步/秒' % row['speed'] if row['speed'] else '', scores, row['note'])


def prepare(root=RUNS, *, configs=None, session='multi2b'):
    folder = root / session
    configs = list(configurations() if configs is None else configs)
    if len(configs) != 8 or len(set(map(run_name, configs))) != 8:
        raise SystemExit('预期八组独立配置')
    for path in [folder] + [root / run_name(cfg) for cfg in configs]:
        if path.exists():
            raise SystemExit('已有实验，未覆盖 %s。请查看本组训练状态。' % path)
    ids, assignments = allocation()
    # The probe exits before the training interpreters fork their CPU workers.
    subprocess.run([sys.executable, '-c', '''
import sys, torch
n = int(sys.argv[1])
if torch.cuda.device_count() != n:
    raise SystemExit('PyTorch 可见 GPU 数量与配置不符，未启动训练')
for i in range(n):
    print(i, torch.cuda.get_device_name(i), torch.ones(1,device='cuda:%d'%i).item())
''', str(len(ids))], env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(ids)), check=True)
    folder.mkdir()
    jobs = {}
    for gpu, cfg in zip(assignments, configs):
        name = run_name(cfg)
        jobs[name] = dict(gpu=gpu)
        atomic(folder / (name + '.json'), dump(cfg))
    atomic(folder / 'state.json', dump(dict(started=time.time(), host=socket.gethostname(), jobs=jobs)))


def supervise(folder=SESSION, *, configs=None):
    path = folder / 'state.json'
    state = json.loads(path.read_text())
    jobs = state['jobs']
    running = {}
    for cfg in configurations() if configs is None else configs:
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
