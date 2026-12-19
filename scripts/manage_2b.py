"""Manage the loopback monitor and Gate 2B from a regular SSH login."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.gate2b_monitor import snapshot, root_id
from src.live import RUNS
from scripts import run_multi

PORT=int(os.getenv('MARIO_PORT','8767'))
URL='http://127.0.0.1:%d/'%PORT
PY=[sys.executable,'-B','-u']
FORMAL=RUNS/'exp_gate2b_dqn_seed0'


def server_ok():
    try:
        with build_opener(ProxyHandler({})).open(URL+'multi.json',timeout=2) as response:
            return json.load(response).get('root_id')==root_id(RUNS)
    except (OSError,ValueError,AttributeError):
        return False


def background(command,name):
    log=RUNS/(name+'.log')
    with log.open('a') as stream:
        proc=subprocess.Popen(PY+command,cwd=ROOT,start_new_session=True,stdin=subprocess.DEVNULL,
                              stdout=stream,stderr=subprocess.STDOUT)
    (RUNS/(name+'.pid')).write_text(str(proc.pid)+'\n')
    print('PID',proc.pid,'·',log,flush=True)
    return proc


def serve(*,warp=False,r3=False):
    if not server_ok():
        proc=background(['start.py','serve','--port',str(PORT)],'gate2b-web')
        for _ in range(40):
            time.sleep(.2)
            if proc.poll() is not None:
                break
            if server_ok():
                break
        if not server_ok():
            raise SystemExit('网页启动失败。请查看 runs/gate2b-web.log，确认端口未被其他项目使用。')
    if r3:
        return
    if warp:
        print('跳关总览',URL+'warp.html')
        return
    print('监控页面',URL+'gate2b.html')
    print('八卡总览',URL+'multi.html')


def status():
    data=snapshot()
    for mode,label in [('smoke','短测'),('formal','正式')]:
        d=data[mode]
        if not d:
            print(label,'无运行记录')
            continue
        stale=d['status']=='运行中' and data['time']-d['time']>90
        print(label,'超过 90 秒未更新' if stale else d['status'],d['name'],d['note'],
              '%d/%d 步'%(d['step'],d['total']),'更新',d.get('updates',0))
        print('  ',d.get('metrics',''))
        for row in d['evaluations'][-3:]:
            print('  ',row['label'],'正常触旗 %d/%d'%(row['wins'],row['n']))
    print('监控页面',URL+'gate2b.html' if server_ok() else '未启动，请运行 bash gate2b.sh web')


def smoke():
    log=RUNS/('check2b_%d.log'%time.time_ns())
    print('正在运行短测 · 15,000 步 · 日志',log)
    with log.open('x') as stream:
        ret=subprocess.call(PY+['start.py','gate2b','--smoke'],cwd=ROOT,
                            stdout=stream,stderr=subprocess.STDOUT)
    if ret:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-20:]))
        raise SystemExit(ret)
    d=snapshot()['smoke']
    if not (d and d['status']=='已完成' and d['step']==15000 and d['updates']==1250
            and d['initial_hash']!=d['final_hash'] and len(d['evaluations'])==3
            and len(list((RUNS/d['name']).glob('*.mp4')))==6):
        raise SystemExit('短测证据不完整，请检查日志')
    print('短测通过 · 训练段 %.1f 步/秒 · 不计入正式结果'%d['speed'])
    print('正式训练二选一 · 仅 Gate 2B 用 bash gate2b.sh train · 八组对照用 bash gate2b.sh multi-train')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['web','smoke','train','status','multi-plan','multi-train','multi-status'])
    mode=parser.parse_args().mode
    RUNS.mkdir(exist_ok=True)
    if mode=='multi-plan':
        return run_multi.plan()
    if mode=='multi-status':
        run_multi.status()
        print('八卡总览',URL+'multi.html' if server_ok() else '未启动，请运行 bash gate2b.sh web')
        return
    if mode=='status':
        return status()
    with (RUNS/'gate2b-launch.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('已有启动或短测任务，请用 bash gate2b.sh status 查看')
        serve()
        if mode=='web':
            return
        if mode=='multi-train':
            run_multi.prepare()
            proc=background(['scripts/run_multi.py'],'multi2b')
            for _ in range(60):
                time.sleep(.5)
                rows=json.loads((run_multi.SESSION/'state.json').read_text())['jobs']
                if proc.poll() is not None or any(item.get('exit') for item in rows.values()):
                    raise SystemExit('有任务启动异常，检查 runs/multi2b.log、runs/multi2b/*.log 和 multi-status')
                if all((RUNS/name/'progress.json').is_file() for name in rows):
                    print('八组训练已在后台启动 · 每组 200 万步 · 查看 bash gate2b.sh multi-status')
                    return
            print('仍有任务正在初始化，请查看 bash gate2b.sh multi-status 和 runs/multi2b/*.log')
            return
        if run_multi.SESSION.exists():
            raise SystemExit('已有八组对照记录，未重复启动。请用 bash gate2b.sh multi-status 查看。')
        if FORMAL.exists():
            raise SystemExit('正式实验目录已存在，未覆盖。请用 bash gate2b.sh status 查看。')
        print('CUDA_VISIBLE_DEVICES =',os.getenv('CUDA_VISIBLE_DEVICES','系统默认，使用第一个可见设备'))
        if mode=='smoke':
            return smoke()
        proc=background(['start.py','gate2b'],'gate2b-train')
        for _ in range(100):
            time.sleep(.2)
            if proc.poll() is not None:
                raise SystemExit('训练启动失败，请检查 runs/gate2b-train.log')
            if (FORMAL/'progress.json').exists():
                print('正式训练已在后台启动 · 2,000,000 步 · 可关闭 SSH 后再连接看板')
                return
        print('进程仍在初始化，请检查 bash gate2b.sh status 及 runs/gate2b-train.log')


if __name__=='__main__':
    main()
