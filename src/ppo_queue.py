"""Gate 2A is a fresh experiment. Inspect the preceding run's metadata only."""
import json
from pathlib import Path
import time
from .live import RUNS


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def predecessor(source):
    cfg=read(source/'config.json')
    if (cfg['algorithm'],cfg['env_id'],cfg['total_steps'])!=('ppo','SuperMarioBros-1-1-v0',3000000):
        raise RuntimeError('Gate 1A 配置不符，已取消自动启动')
    done=source/'completion.json'
    state=read(source/'progress.json')
    if not done.exists() and state['status']!='异常' and Path('/proc',str(state['pid'])).is_dir():
        return False,state
    if not done.exists():
        raise RuntimeError('Gate 1A 进程已退出，未正常完成 · '+state['note'])
    result=read(done)
    if result['status']!='已完成' or result['step']!=cfg['total_steps']:
        raise RuntimeError('Gate 1A 未正常完成 · '+result['note'])
    # Run.complete writes completion.json only after both final evaluations.
    return True,result


def wait_for_ppo(job,root=RUNS,interval=15):
    source=root/job.cfg['after_run']
    job.live.log('queued',after=source.name)
    while True:
        ready,data=predecessor(source)
        if ready:
            break
        job.live.pulse(status='排队中',note='等待 Gate 1A 完成训练和最终评估',
                       metrics='Gate 1A · {:,} / {:,} 步 · {}'.format(data['step'],data['total'],data['note']))
        time.sleep(interval)
    job.live.log('released',after=source.name,step=data['step'],completed_at=data['time'])
    job.live.start=time.time()
    job.started=time.monotonic()
    job.live.pulse(status='运行中',note='从零初始化 1-2 环境和 PPO',metrics='')
