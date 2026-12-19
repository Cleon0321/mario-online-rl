"""R4 pull companion. Sent on stdin to the existing host without changing its code."""
import fcntl
import os
import shutil
import sys
import tarfile
import tempfile
import time

from src.r4 import RUNS, config, digest, panel, read
from src.r4_results import require, verify
from scripts.r4_transfer import pack


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def running(runs):
    try:
        with (runs/'manager.lock').open('rb') as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def tail(path):
    if path.is_file():
        with path.open('rb') as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size-8192))
            lines = f.read().decode('utf8','replace').splitlines()
        if lines:
            log(path.name, '\n'+'\n'.join(lines[-14:])[-1800:])


def status(root, cfg):
    e = cfg['evaluation']
    per = len(e['final_tasks'])*len(e['final_modes'])*len(panel(cfg, True))
    total = per*len(e['weights'])*len(cfg['jobs'])
    trained = finished = count = 0
    details, failures = [], []
    now = time.time()
    for job in cfg['jobs']:
        name = job['id']
        path = root/name
        p = read(path/'progress.json', {})
        phase = p.get('phase','待启动')
        train_exit = read(path/'train.exit.json')
        final_exit = read(path/'final.exit.json')
        trained += int(train_exit == 0)
        finished += int(final_exit == 0 and (path/'completion.json').is_file())
        for kind, code in [('train',train_exit), ('final',final_exit)]:
            if code is not None and code != 0:
                failures.append((path,kind,code))
        # A completed results.json may appear before the next progress snapshot.
        # Count each panel once, never include the 60-episode dev rounds.
        n = 0
        for label in e['weights']:
            if (path/label/'results.json').is_file():
                n += per
            elif phase == label:
                n += min(per,max(0,int(p.get('evaluated',0))))
        count += n
        if final_exit == 0 and (path/'completion.json').is_file():
            text = '完成'
        elif phase in e['weights'] or n:
            text = '%s %d/%d' % (phase,n,per*len(e['weights']))
        elif train_exit == 0:
            text = '等待终测'
        else:
            text = '%s %s步' % (phase, p.get('step',0))
        age = now-p.get('updated',now)
        if age > 600 and phase in e['weights'] and final_exit is None:
            text += '（%d分钟未刷新）'%int(age//60)
        details.append(name+' '+text)
    return ('训练正常退出 %d/%d · 终测进度 %d/%d · 终测正常退出 %d/%d\n%s' %
            (trained,len(details),count,total,finished,len(details),'　'.join(details))), failures


def pack_independently(root):
    """Only the aggregate marker may be missing. Never synthesize an exit or a result."""
    log('缺整批完成标记，正在逐项复验全部正式数据。')
    count = verify(root)
    require(count == 12480, '完整评估应有 12480 局')
    log('独立复验通过，%d 局。保留原始完成记录，开始打包。'%count)
    files = sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink())
    require(shutil.disk_usage(root).free>sum(p.stat().st_size for p in files)+2**30,'源机打包空间不足')
    out = root.parent/('r4-%d.tar'%time.time_ns())
    with tempfile.NamedTemporaryFile(dir=root.parent) as temp:
        with tarfile.open(fileobj=temp,mode='w') as tar:
            for file in files:
                tar.add(file,arcname=str(file.relative_to(root)),recursive=False)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name,out)
    print(out.name,digest(out),out.stat().st_size)


def wait(runs, interval=30):
    root = runs/'formal'
    cfg = config()
    if read(root/'config.json') != cfg:
        raise SystemExit('未找到匹配的 R4 正式实验配置，请核对目录 '+str(root))
    while True:
        live = running(runs)
        state = read(runs/'manager.json',{})
        line, failures = status(root,cfg)
        log(time.strftime('%H:%M:%S'), line)
        if failures:
            for path, kind, code in failures:
                log('异常退出',path.name,kind,'退出码',code)
                tail(path/(kind+'.log'))
            raise SystemExit('本次回传已停止，未改动其他组。')
        if read(root/'done.json'):
            log('已发现整批完成记录，开始复核 8 组权重、终测和录像。打包与计算 SHA-256 需要一点时间。')
            return pack()
        if not live or state.get('phase')=='失败':
            if not live and all(read(root/j['id']/'final.exit.json') == 0 for j in cfg['jobs']):
                return pack_independently(root)
            log('整批验收尚未通过。调度状态',state.get('phase','未知'),state.get('error',''))
            tail(runs/'manager.log')
            for job in cfg['jobs']:
                path = root/job['id']
                if read(path/'final.exit.json') is None:
                    tail(path/('final.log' if (path/'final.log').exists() else 'train.log'))
            raise SystemExit('未发现正常运行的调度，已停止等待。没有重启训练或改写结果。')
        time.sleep(interval)


if __name__=='__main__':
    if os.uname().nodename.split('.')[0] != 'lyg0326':
        raise SystemExit('未连接到 lyg0326，已停止')
    try:
        wait(RUNS)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        log('无法验收或打包',repr(exc))
        tail(RUNS/'manager.log')
        raise SystemExit(1)
