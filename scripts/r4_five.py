"""One read-only R4 training/dev snapshot. The full eight-job gate stays unchanged."""
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tarfile
import tempfile

from src.r4 import ROOT, RUNS, config, panel, read, write
from src.r4_results import require, verify_job
from scripts.r4_transfer import Reader, unpack

GROUPS = 'ABCEF'
RECORDS = ('train.exit.json', 'run.json', 'trained.json', 'metrics.jsonl', 'episodes.jsonl')
# Freeze only training statistics, even if the manager has already started final evaluation.
FIELDS = ('id','step','budget','updates','frames','dev','levels','first','ends','cuts',
          'train_seconds','dev_seconds','intrinsic','repeat','idle100','capped','episodes',
          'rollout','sps','best_rollout')


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def inspect_job(root, cfg, job):
    path = root/job['id']
    pair = verify_job(path, cfg, job, final=False)
    p = read(path/'progress.json')
    b = cfg['base']
    require(p['id']==job['id'] and p['rollout']==b['rollouts'], '进度身份或末轮有误')
    levels = Counter()
    updates = 0
    for line in (path/'metrics.jsonl').read_text().splitlines():
        row = json.loads(line)
        expected = {k:n*b['rollout_steps'] for k,n in Counter(row['schedule']).items()}
        require(expected==row['levels'], '实际每关交互与排程不符')
        levels.update(row['levels'])
        updates += row['updates']
    require(levels==p['levels'] and updates==p['updates'], '更新或关卡交互累计不符')
    period = cfg['evaluation']['dev_rollout_period']
    dev = []
    files = [path/k for k in RECORDS]
    for i in range(period,b['rollouts']+1,period):
        folder = path/('dev-%04d'%i)
        report = read(folder/'results.json')
        dev.append(dict(rollout=i,counts=report['counts']['argmax']))
        files.extend([path/('round-%04d.pt'%i),folder/'results.json'])
        files.extend(folder/r['video'] for r in report['episodes'])
    require(dev==p['dev'] and pair['best']['rollout']==p['best_rollout'], '开发成绩与权重记录不一致')
    base = path.resolve()
    require(all(f.is_file() and not f.is_symlink() and base in f.resolve().parents
                for f in files), '目录包含异常文件')
    sample = [r for r in report['episodes'] if r['task']=='1-3']
    xs = [r['max_x'] for r in sample]
    counts = dev[-1]['counts']
    scores = dict(last_dev=counts, total=sum(counts.values()), best_rollout=p['best_rollout'],
                  peak={t:max(d['counts'][t] for d in dev) for t in cfg['train_levels']},
                  stage13=dict(median_x=statistics.median(xs), max_x=max(xs),
                               ends=Counter(r['end_reason'] for r in sample)),
                  checks=len(dev), episodes=sum(f.suffix=='.mp4' for f in files))
    return scores, files, {k:p[k] for k in FIELDS}


def audit(root, cfg):
    require(read(root/'config.json')==cfg,'正式实验配置不符')
    jobs = {j['id']:j for j in cfg['jobs']}
    table, files, progress = {}, [root/'config.json'], {}
    errors = []
    log('末次开发评估，每关 %d 局，顺序为 1-1、1-2、1-3、1-4。'%len(panel(cfg,False)))
    for name in GROUPS:
        try:
            row, paths, p = inspect_job(root,cfg,jobs[name])
            table[name] = row
            files.extend(paths)
            progress[name] = p
            log(name, '通过', p['step'], '步', [row['last_dev'][k] for k in cfg['train_levels']],
                '1-3 最远 x 中位数 / 最大值',row['stage13']['median_x'],'/',row['stage13']['max_x'])
        except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
            log(name, '未通过', repr(exc))
            errors.append(name)
    require(not errors, '未通过的组 '+' '.join(errors)+'，不发布不完整的五组结果')
    return table, files, progress


def send(root, stream, cfg):
    table, files, progress = audit(root,cfg)
    size = sum(p.stat().st_size for p in files)
    require(shutil.disk_usage(root).free > size+2**30,'源机临时空间不足')
    log('五组训练和开发评估通过，开始打包。预计 %.1f MiB。'%(size/2**20))
    # Anonymous spool is released on success or disconnection. Never write into any run.
    with tempfile.TemporaryFile(dir=root.parent) as temp:
        with tarfile.open(fileobj=temp,mode='w',format=tarfile.USTAR_FORMAT) as archive:
            for file in sorted(files):
                item = tarfile.TarInfo(str(file.relative_to(root)))
                item.size = file.stat().st_size
                with file.open('rb') as src:
                    archive.addfile(item,src)
            for name, data in progress.items():
                raw = json.dumps(data,allow_nan=False,sort_keys=True).encode()
                item = tarfile.TarInfo(name+'/progress.json')
                item.size = len(raw)
                archive.addfile(item,io.BytesIO(raw))
        length = temp.tell()
        temp.seek(0)
        sha = hashlib.sha256()
        for chunk in iter(lambda:temp.read(2**20),b''):
            sha.update(chunk)
        temp.seek(0)
        stream.write(('R4DEV1 %d %s\n'%(length,sha.hexdigest())).encode())
        shutil.copyfileobj(temp,stream,2**20)
        stream.flush()


def receive(stream, imports, cfg):
    header = stream.readline(128).split()
    require(len(header)==3 and header[0]==b'R4DEV1','没有收到五组验收包，请查看上面的源机输出')
    size, sha = int(header[1]), header[2].decode('ascii')
    require(len(sha)==64 and all(c in '0123456789abcdef' for c in sha),'摘要格式异常')
    imports.mkdir(exist_ok=True,parents=True)
    require(0<size<shutil.disk_usage(imports).free-2**30,'js4 剩余空间不足')
    dest = imports/('r4-dev-lyg0326-'+GROUPS+'-'+sha[:16])
    reader = Reader(stream,size)
    with tempfile.TemporaryDirectory(prefix='.r4-dev-',dir=imports) as tmp:
        root = Path(tmp)/'data'
        require(unpack(reader,root)==sha,'SHA-256 不一致，未发布')
        log('SHA-256 一致，js4 正在复核。')
        table, files, progress = audit(root,cfg)
        expected = set(files) | {root/k/'progress.json' for k in GROUPS}
        require({f for f in root.rglob('*') if f.is_file()}==expected,'包内包含额外文件')
        episodes = sum(r['episodes'] for r in table.values())
        weights = sum(r['checks'] for r in table.values())
        summary = dict(scope='training_dev_only', final=False, sha256=sha, bytes=size,
                       groups=list(GROUPS), episodes=episodes, weights=weights)
        if dest.exists():
            require(read(dest/'verified.json')==summary,'接收目录冲突')
            audit(dest,cfg)
        else:
            write(root/'verified.json',summary)
            write(root/'summary.json',dict(scope='training_dev_only',groups=table))
            report = ['# R4 五组训练与开发评估验收','',
                      '本次只验收训练与开发集。尚未在此包中验收八组冻结终测。每关 %d 局。'%len(panel(cfg,False)), '',
                      '| 组 | 1-1 | 1-2 | 1-3 | 1-4 | 合计 | 1-3 最远 x 中位数 | 1-3 最远 x 最大值 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|']
            for name,r in table.items():
                t = r['stage13']
                values = [r['last_dev'][k] for k in cfg['train_levels']]
                report.append('| '+' | '.join(map(str,[name,*values,r['total'],t['median_x'],t['max_x']]))+' |')
            report.extend(['','表中使用末次权重与确定性动作。各轮录像位于各组的 dev-XXXX 目录。'])
            (root/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf8')
            root.rename(dest)
        print('验收成功 · A B C E F · %d 局开发评估 · %d 段录像 · %d 份权重'%(episodes,episodes,weights))
        print('报告',dest/'REPORT.md')
        print('暂未验收全组终测。八组完成后仍可使用原版 pull。')
    return dest


if __name__=='__main__':
    if sys.argv[1:]==['send']:
        require(os.uname().nodename.split('.')[0]=='lyg0326','目标主机不符')
        send(RUNS/'formal',sys.stdout.buffer,config())
    elif sys.argv[1:]==['receive']:
        receive(sys.stdin.buffer,ROOT/'runs'/'imports',config())
    else:
        raise SystemExit('send | receive')
