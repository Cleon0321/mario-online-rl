"""Mac relay helpers. Archive only this R3 campaign and verify before publishing."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from src.live import RUNS,atomic,dump
from src.r3_results import read,require,verify,summarize
from src.r3 import configurations
from src.multi_2b import run_name


def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            sha.update(block)
    return sha.hexdigest()


def pack(root=RUNS):
    state=read(root/'r3'/'state.json') or read(root/'r3'/'backup.json')
    require(state.get('phase')=='结束' and state.get('finished'),'调度尚未结束，请先查看 status')
    key=str(int(state['finished']*1000))
    out=root/('r3-'+key+'.tar')
    if not out.exists():
        paths=['r3']+[p.name for p in sorted(root.glob('exp_r3_*')) if p.is_dir()]
        if (root/'r3-manager.log').is_file():
            paths.append('r3-manager.log')
        size=sum(p.stat().st_size for name in paths for p in (root/name).rglob('*') if p.is_file())
        require(shutil.disk_usage(root).free>size+2**30,'打包空间不足')
        with tempfile.NamedTemporaryFile(dir=root,suffix='.tar') as f:
            subprocess.run(['tar','-cf','-',*paths],cwd=root,stdout=f,check=True)
            os.link(f.name,out)
    print(out.name,digest(out),out.stat().st_size)


def unpack(archive,to):
    with tarfile.open(archive,'r|') as tar:
        for m in tar:
            p=Path(m.name)
            require(not p.is_absolute() and '..' not in p.parts and p.parts and
                    (p.parts[0] in ('r3','r3-manager.log') or p.parts[0].startswith('exp_r3_')),
                    '压缩包包含意外路径')
            dest=to/p
            if m.isdir():
                dest.mkdir(parents=True,exist_ok=True)
            else:
                require(m.isfile() and not m.issparse(),'不支持的文件类型')
                dest.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(m) as src,dest.open('xb') as out:
                    shutil.copyfileobj(src,out,2**20)


def receive(sha,size,root=RUNS):
    imports=root/'imports'
    imports.mkdir(exist_ok=True,parents=True)
    require(len(sha)==64 and all(c in '0123456789abcdef' for c in sha),'非法摘要')
    final=imports/('warp-r3-lyg0360-'+sha[:16])
    if final.exists():
        require(read(final/'verified.json').get('sha256')==sha,'已有同名目录')
        print('已导入',final)
        return
    require(0<size and shutil.disk_usage(root).free>2*size+2**30,'接收端磁盘空间不足')
    with tempfile.TemporaryDirectory(dir=imports,prefix='r3-transfer-') as temp:
        stage=Path(temp)
        archive=stage/'results.tar'
        with archive.open('xb') as out:
            shutil.copyfileobj(sys.stdin.buffer,out,2**20)
        require(archive.stat().st_size==size and digest(archive)==sha,'回传未完成或 SHA-256 不一致，源机结果未动')
        data=stage/'data'
        unpack(archive,data)
        state=read(data/'r3'/'state.json') or read(data/'r3'/'backup.json')
        expected={c['r3_id']:c for c in configurations()}
        require(state.get('phase')=='结束' and set(state['jobs'])==set(expected),'R3 队列记录不完整')
        total=0
        for k,j in state['jobs'].items():
            if j['status']!='完成':
                continue
            cfg=dict(expected[k],stop_at=state['cutoff'])
            if j.get('attempts'):
                cfg['tag']+='_retry%d'%len(j['attempts'])
            require(j.get('exit')==0 and j['name']==run_name(cfg),'运行身份或退出码异常 '+k)
            verify(data/j['name'],cfg)
            total+=1
        summarize(data)
        atomic(data/'verified.json',dump(dict(sha256=sha,bytes=size,completed=total,planned=len(expected))))
        data.rename(final)
    print('SHA-256 一致，已验收 %s / %s 项'%(total,len(expected)))
    print('导入目录',final)


if __name__=='__main__':
    if sys.argv[1:]==['pack']:
        pack()
    elif len(sys.argv)==4 and sys.argv[1]=='receive':
        receive(sys.argv[2],int(sys.argv[3]))
    else:
        raise SystemExit('需要 pack 或 receive SHA256 SIZE')
