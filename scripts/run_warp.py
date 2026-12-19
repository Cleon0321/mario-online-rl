"""Launch, monitor and verify an independent warp study from an SSH login."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_multi
from scripts.manage_2b import PY, URL, background, serve, server_ok
from src.live import RUNS, atomic, dump
from src.multi_2b import read, run_name, snapshot
from src.warp import configurations, DESIGNS

SESSION = RUNS / 'warp'


def plan():
    ids, assigned = run_multi.allocation()
    print('预览 · 1-2 · 8 × 200 万决策步 · 种子 0 · %d 张卡' % len(ids))
    print('CPU', len(os.sched_getaffinity(0)), '· 剩余空间 %.1f GiB' % (shutil.disk_usage(ROOT).free/2**30))
    for i, (gpu, cfg) in enumerate(zip(assigned, configurations())):
        print('GPU', gpu, cfg['phase'], '·', len(cfg['actions']), '动作 ·', DESIGNS[i % 4], '·', run_name(cfg))
    print('请核对分配和 nvidia-smi。短测用 bash warp.sh smoke，正式运行用 bash warp.sh train。')


def status():
    data = snapshot(warp=True)
    s = data['smoke']
    if s['name']:
        print('短测', s['status'], '%d/%d' % (s['step'], s['total']))
    for row in data['rows']:
        gpu = '槽位 %s' % row['slot'] if row['gpu'] is None else 'GPU %s' % row['gpu']
        t = row['training']
        scores = ' '.join('%s 跳关 %d/%d 触旗 %d/%d' % (k, e['warps'], e['n'], e['wins'], e['n'])
                          for k, e in row['results'].items())
        print(gpu, row['mode'], row['group'], row['status'], '%d/%d' % (row['step'], row['total']),
              '%.1f 步/秒' % row['speed'] if row['speed'] else '',
              '训练 下落/对准/按下/跳关', '/'.join(str(t.get(k, '—')) for k in ('drop','lip','down','warps')),
              scores, row['note'])
    print('跳关总览', URL+'warp.html' if server_ok() else '未启动，请运行 bash warp.sh web')


def smoke():
    cfg = list(configurations())[3]
    cfg.update(tag='checkwarp_%d' % time.time_ns(), total_steps=15000, eval_every=15000,
               dev_n=2, test_n=2, eval_workers=2, max_episode_steps=96, test_seed0=50000,
               phase='1-2 跳关 · W3 流程短测', end_note='短测结束 · 不计入正式实验')
    path = RUNS / run_name(cfg)
    config = RUNS / (cfg['tag']+'.json')
    log = config.with_suffix('.log')
    atomic(config, dump(cfg))
    print('NoisyNet W3 短测 · 首张可见卡 · 15,000 步 · 日志', log)
    with log.open('x') as stream:
        code = subprocess.call(PY+['-m','src.train_dqn_v2',str(config)], cwd=ROOT,
                               stdout=stream, stderr=subprocess.STDOUT)
    if code:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-25:]))
        raise SystemExit(code)
    record = read(path/'completion.json')
    if not (record.get('status') == '已完成' and record['step'] == 15000 and record['updates'] == 1250
            and record['initial_hash'] != record['final_hash'] and len(record['evaluations']) == 3
            and all('warps' in r and r['n'] == 2 for r in record['evaluations'])
            and all((path/f).is_file() for f in ('best.pt','last.pt'))
            and len([f for f in path.glob('*.mp4') if f.stat().st_size]) == 6):
        raise SystemExit('短测证据不完整，请核查日志。')
    print('短测通过 · %.1f 步/秒 · 1,250 次更新 · 6 段录像 · 确认卡可用后运行 bash warp.sh train' % record['speed'])


def launch():
    run_multi.prepare(configs=configurations(), session='warp')
    proc = background(['scripts/run_warp.py','supervise'], 'warp')
    for _ in range(60):
        time.sleep(.5)
        jobs = read(SESSION/'state.json')['jobs']
        if proc.poll() is not None or any(j.get('exit') for j in jobs.values()):
            raise SystemExit('启动异常，请查看 runs/warp.log 和 runs/warp/*.log。')
        if all((RUNS/name/'progress.json').is_file() for name in jobs):
            print('八组已在后台启动，可断开 SSH。查看 bash warp.sh status')
            return
    print('仍在初始化，请检查 bash warp.sh status 和 runs/warp/*.log。')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['plan','status','smoke','train','web','supervise'])
    mode = parser.parse_args().mode
    RUNS.mkdir(exist_ok=True)
    if mode == 'plan':
        return plan()
    if mode == 'status':
        return status()
    if mode == 'supervise':
        return run_multi.supervise(SESSION, configs=configurations())
    with (RUNS/'warp-launch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('已有启动或短测任务，请用 bash warp.sh status 查看。')
        serve(warp=True)
        if mode == 'web':
            return
        if SESSION.exists():
            raise SystemExit('已有正式实验，未重复启动。请用 bash warp.sh status 查看。')
        return smoke() if mode == 'smoke' else launch()


if __name__ == '__main__':
    sys.exit(main())
