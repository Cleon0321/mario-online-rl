"""Relay only verified R5B evidence. Show progress on Mac via the receiver's stderr."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time

from src.r4 import ROOT,digest,read,write
from src.r5b import RUNS,summarize,verify
from src.r4_results import require


def pack():
    root = RUNS/'formal'
    done = read(root/'done.json')
    require(done and verify(root)==done['episodes'], '须等16 组训练和终测全部验收')
    out = RUNS/('r5b-%d.tar'%int(done['finished']*1000))
    if not out.exists():
        files = [p for p in root.rglob('*') if p.is_file() and not p.is_symlink() and p.name!='resume.pt' and 'interrupted' not in p.parts and not p.name.startswith('.')]
        require(shutil.disk_usage(root).free>sum(p.stat().st_size for p in files)+2**30, '空间不足')
        with tempfile.NamedTemporaryFile(dir=RUNS) as temp:
            with tarfile.open(fileobj=temp,mode='w') as tar:
                for p in sorted(files):
                    tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name,out)
    print(out.name, digest(out), out.stat().st_size)


class Reader:
    def __init__(self, stream, size):
        self.source, self.size = stream, size
        self.total = 0
        self.sha = hashlib.sha256()
        self.last = 0

    def read(self, n):
        data = self.source.read(n)
        self.sha.update(data)
        self.total += len(data)
        require(self.total<=self.size,'收到数据超过预报大小')
        if time.monotonic()-self.last>=3 or (self.total==self.size and data):
            print('回传 %.1f%%　%.1f / %.1f MiB'%(100*self.total/self.size,self.total/2**20,self.size/2**20),
                  file=sys.stderr,flush=True)
            self.last = time.monotonic()
        return data


def unpack(reader, dest):
    with tarfile.open(fileobj=reader, mode='r|',bufsize=2**20) as tar:
        for m in tar:
            p = Path(m.name)
            require(m.isfile() and not m.issparse() and not p.is_absolute() and '..' not in p.parts and
                    p.parts and m.size<=reader.size, '意外归档记录')
            target = dest/p
            target.parent.mkdir(exist_ok=True,parents=True)
            with tar.extractfile(m) as src,target.open('xb') as out:
                shutil.copyfileobj(src,out,2**20)
    while reader.read(2**20):
        pass
    require(reader.total==reader.size,'回传中断')
    return reader.sha.hexdigest()


def receive(sha,size):
    imports = ROOT/'runs/imports'
    imports.mkdir(parents=True,exist_ok=True)
    require(len(sha)==64 and all(x in '0123456789abcdef' for x in sha),'非法摘要')
    dst = imports/('r5b-lyg0326-'+sha[:16])
    require(size>0 and shutil.disk_usage(imports).free>size+2**30,'js4 可用空间不足')
    reader = Reader(sys.stdin.buffer,size)
    if dst.exists():
        require(read(dst/'verified.json')['sha256']==sha,'目录冲突')
        while reader.read(2**20):
            pass
        require(reader.total==size and reader.sha.hexdigest()==sha,'回传校验失败')
        print('已导入',dst)
        return
    with tempfile.TemporaryDirectory(dir=imports,prefix='r5b-receiving-') as temp:
        root = Path(temp)/'data'
        require(unpack(reader,root)==sha,'SHA-256 不一致，源机保留')
        print('SHA-256 一致，正在核对权重、成绩和录像',flush=True)
        total = verify(root)
        summary = summarize(root)
        write(root/'verified.json',dict(sha256=sha,bytes=size,episodes=total))
        root.rename(dst)
    print('已验证 16 组，%d 局评估，%d 段录像'%(total,total),dst)
    for k,v in summary.items():
        print(k,'末次',v['last'],'最佳',v['best'])


if __name__=='__main__':
    if sys.argv[1:]==['pack']:
        pack()
    elif len(sys.argv)==4 and sys.argv[1]=='receive':
        receive(sys.argv[2],int(sys.argv[3]))
    else:
        raise SystemExit('pack | receive SHA256 SIZE')
