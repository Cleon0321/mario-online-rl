"""Mac relay for completed R5B jobs. Only the receiver writes files."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from src.r4 import ROOT, digest, read, write
from src.r5b import RUNS, GROUPS, jobs, make_plan, verify_job, verify, summarize, require
from scripts.r5b_transfer import Reader

IMPORTS = ROOT/'runs/imports'
JOBS = {j['id']: j for j in jobs()}
BLOCK = 2**20


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n').encode()


def header(stream, limit=65536):
    data = stream.readline(limit)
    require(data.endswith(b'\n'), '数据流意外结束，请重跑同一命令，已验收的组保留')
    return json.loads(data)


def batch(plan):
    require(plan == make_plan(plan['units']), '正式计划与本机协议不符')
    return hashlib.sha256(encode(plan)).hexdigest()[:20]


def files(path):
    for f in sorted(path.rglob('*')):
        rel = f.relative_to(path)
        if 'interrupted' in rel.parts or f.name == 'resume.pt' or any(s.startswith('.') for s in rel.parts):
            continue
        require(not f.is_symlink(), '检测到符号链接')
        if f.is_file():
            yield rel.as_posix(), f.stat().st_size


def transmit(out, path, key, token):
    records = list(files(path))
    size = sum(n for name,n in records)
    out.write(encode(dict(job=key, token=token, files=records)))
    out.flush()
    sha = hashlib.sha256(encode(records))
    for name,n in records:
        with (path/name).open('rb') as f:
            left = n
            while left:
                buf = f.read(min(left, BLOCK))
                require(buf, '源文件缩短')
                out.write(buf)
                sha.update(buf)
                left -= len(buf)
            require(not f.read(1), '源文件变大')
    out.write(encode(dict(sha256=sha.hexdigest(), size=size)))
    out.flush()


def send(out, known, wait):
    root = RUNS/'formal'
    plan = read(root/'plan.json')
    require(plan, '未找到正式实验计划')
    tag = batch(plan)
    out.write(encode(plan))
    out.flush()
    sent = set()
    while True:
        pending = []
        for key, job in JOBS.items():
            if key in sent:
                continue
            folder = root/key
            if read(folder/'exit.json') != 0 or not read(folder/'completion.json'):
                p = read(folder/'progress.json', {})
                pending.append('%s %s %s/%s'%(key,p.get('phase','未完成'),p.get('step',0),p.get('budget','?')))
                continue
            token = tag+key+digest(folder/'completion.json')
            if token in known:
                log(key,'已在 js4 验收，跳过传输')
                out.write(encode(dict(job=key, token=token)))
            else:
                log(key,'已完成，检查源端权重、评估和训练记录')
                verify_job(folder, plan, job)
                transmit(out, folder, key, token)
            sent.add(key)
        done = read(root/'done.json') if len(sent)==len(JOBS) else None
        if done or not wait:
            out.write(encode(dict(stop=True, done=done)))
            out.flush()
            if pending:
                log('此次未传', ' · '.join(pending))
            return
        state = read(RUNS/'manager.json', {})
        require(state.get('phase') != '失败', '训练调度报告失败，请查看训练日志 '+str(state.get('error','')))
        with (RUNS/'manager.lock').open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                require(read(root/'done.json'), '调度已停止，未发现整批验收记录')
                continue
        log(time.strftime('%H:%M:%S'), '等待', ' · '.join(pending) or '整批验收', '按 Ctrl+C 可退出回传')
        time.sleep(60)


def known_tokens():
    for path in IMPORTS.glob('r5b-incremental-*'):
        for k in JOBS:
            item = read(path/k/'relay.json')
            if item and (path/k/'completion.json').is_file():
                yield item['token']


def save_group(stream, dest, plan, msg):
    key, token = msg['job'], msg['token']
    folder = dest/key
    old = read(folder/'relay.json')
    if 'files' not in msg:
        require(old and old['token']==token and token==batch(plan)+key+digest(folder/'completion.json'),
                '本地记录不匹配，请检查接收目录')
        return old
    records = msg['files']
    require(0<len(records)<=25000, '文件数量异常')
    size = sum(n for name,n in records)
    require(size>0 and shutil.disk_usage(dest).free>size+2**30, 'js4 剩余空间不足')
    log('接收',key,'共 %.1f MiB'%(size/BLOCK))
    reader = Reader(stream, size)
    reader.sha.update(encode(records))
    with tempfile.TemporaryDirectory(dir=dest,prefix='.receiving-'+key+'-') as tmp:
        stage = Path(tmp)/key
        for name, n in records:
            p = Path(name)
            require(p.parts and not p.is_absolute() and '..' not in p.parts and
                    name not in ('relay.json','resume.pt') and isinstance(n,int) and n>=0, '文件条目异常')
            f = stage/p
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open('xb') as out:
                left = n
                while left:
                    buf = reader.read(min(left, BLOCK))
                    require(buf, '传输中断，已完成组保留，可重跑')
                    out.write(buf)
                    left -= len(buf)
        receipt = dict(sha256=reader.sha.hexdigest(), size=reader.total)
        require(header(stream)==receipt and reader.total==size, '组文件清单或 SHA-256 不符')
        require(token==batch(plan)+key+digest(stage/'completion.json'), '完成记录不符')
        receipt.update(token=token, episodes=verify_job(stage, plan, JOBS[key]))
        if folder.exists():
            require(old==receipt, '已有同名结果与本次不同，已保留原目录')
        else:
            write(stage/'relay.json', receipt)
            stage.rename(folder)
        return receipt


def receive(stream):
    plan = header(stream)
    dest = IMPORTS/('r5b-incremental-'+batch(plan))
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'.relay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(read(dest/'plan.json', plan)==plan, '接收计划冲突')
        write(dest/'plan.json', plan)
        receipts = {}
        while True:
            msg = header(stream, 4*BLOCK)
            if msg.get('stop'):
                break
            k = msg['job']
            require(k in GROUPS and len(k)==1 and k not in receipts, '组名重复或无效')
            receipts[k] = save_group(stream, dest, plan, msg)
            result = read(dest/k/'progress.json')
            print('%s 已核验 %d/16 · 末次确定性'%(k,len(receipts)), result['last']['argmax'],flush=True)
        total = sum(r['episodes'] for r in receipts.values())
        print('接收目录',dest,flush=True)
        if not msg['done']:
            print('分批验收完成 %d/16 组 · %d 局。尚未标为整批完成，稍后重跑同一脚本补齐。'%(len(receipts),total))
            return
        require(set(receipts)==set(GROUPS) and verify(dest)==total==msg['done']['episodes']==15600,
                '整批核验未通过，已保存各组')
        summarize(dest)
        write(dest/'done.json',msg['done'])
        sha = hashlib.sha256(encode(receipts)).hexdigest()
        write(dest/'verified.json',dict(sha256=sha, scheme='per-group-sha256-v1', episodes=total,
                                        bytes=sum(r['size'] for r in receipts.values()),groups=receipts))
        print('整批验收通过 · 16 组 · 15,600 局评估 · 15,600 段录像',flush=True)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='known':
        print(' '.join(known_tokens()))
    elif mode in ('now','wait'):
        send(sys.stdout.buffer, set(sys.argv[2:]), mode=='wait')
    elif mode=='receive':
        receive(sys.stdin.buffer)
    else:
        raise SystemExit('now | wait | known | receive')
