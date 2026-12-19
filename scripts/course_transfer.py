"""Stream completed groups through the Mac. No emulator or torch on the receiver."""
import json, os, shutil, sys, tarfile, tempfile
from pathlib import Path
from src.course import config, folder, ROOT, RUNS, NAMES, read, write, digest
from src.r4_results import require
from scripts.r5b_transfer import Reader, unpack

def verify(p,key,smoke=False):
    c=config(key,smoke)
    require(read(p/'config.json')==c,'配置不匹配')
    done=read(p/'completion.json')
    require(done and done['status']=='已完成' and done['step']==c['total_steps'] and done['updates']>0,'训练未完成')
    require(done['initial_hash']!=done['final_hash'],'权重未更新')
    cam=read(p/'cam.json')
    require(cam and cam['frames'] and digest(p/'last.pt')==cam['policy'] and
            digest(p/'best.pt')==cam['best'] and digest(p/'last.mp4')==cam['video'],'权重或录像不匹配')
    require(all((p/name).stat().st_size for name in ('cam.png','inputs.npz','cam.npy','events.jsonl')) and
            any(f.stat().st_size for f in (p/'tb').glob('events.*')),'缺少分析证据')
    result=dict(key=key,seed=c['seed'],budget=c['total_steps'],episodes=0)
    labels=['dev_%09d'%i for i in range(c['eval_every'],c['total_steps']+1,c['eval_every'])]
    if c['sample_eval']:
        labels+=[name.replace('dev_', 'sample_') for name in labels]
    labels+=['last','best']+(['last_sample','best_sample'] if c['sample_eval'] else [])
    for label in labels:
        r=read(p/(label+'.json'))
        final=label.startswith(('last','best'))
        seed=c['test_seed0'] if final else 10000
        n=c['test_n'] if final else c['dev_n']
        episodes=r['episodes']
        s=r['summary']
        require([(v['seed'],v['episode']) for v in episodes]==[(seed+i//3,i%3) for i in range(n)],'开局缺失')
        require(r['stall_steps'] is None and all(v['end_reason']!='stall' and v['raw_return']==v['episode_raw_reward']
                for v in episodes),'评估污染')
        require(s['label']==label and s['n']==n and s['wins']==sum(v.get('normal_flag_get',v['flag_get']) for v in episodes)
                and abs(s['raw']-sum(v['raw_return'] for v in episodes)/n)<1e-6,'成绩不符')
        require((p/(label+'.mp4')).stat().st_size>0,'缺录像')
        if label.startswith('last'):
            require(r['model_hash']==done['final_hash'],'末次权重不一致')
        result['episodes']+=n
        if final:
            result[label]=dict(wins=s['wins'],n=n,raw=s['raw'],coins=sum(v['coins'] for v in episodes)/n)
    return result

def pack():
    files=[]
    for k in NAMES:
        p=folder(k)
        if (p/'verified.json').exists():
            require(verify(p,k)==read(p/'verified.json'),'回传前校验失败 '+k)
            files.append((k,p))
    if not files:
        print('WAIT')
        return
    tmp=RUNS/('transfer-%d.tmp'%os.getpid())
    try:
        with tarfile.open(tmp,'w') as tar:
            for k,p in files:
                for f in sorted(p.rglob('*')):
                    if not f.is_file() or f.is_symlink() or 'source' in f.parts or f.name=='optimizer.pt':
                        continue
                    tar.add(f,arcname=str(Path(k)/f.relative_to(p)),recursive=False)
        sha=digest(tmp)
        out=RUNS/('course-'+sha[:16]+'.tar')
        tmp.replace(out)
        print(out.name,sha,out.stat().st_size,len(files))
    finally:
        tmp.unlink(missing_ok=True)

def receive(sha,size):
    imports=ROOT/'runs/imports'
    imports.mkdir(exist_ok=True,parents=True)
    require(len(sha)==64 and all(c in '0123456789abcdef' for c in sha) and
            0<size<shutil.disk_usage(imports).free-2**30,'摘要、包大小或空间异常')
    dst=imports/('course-lyg0326-'+sha[:16])
    with tempfile.TemporaryDirectory(dir=imports,prefix='receiving-') as tmp:
        root=Path(tmp)/'data'
        require(unpack(Reader(sys.stdin.buffer,size),root)==sha,'传输 SHA-256 不一致')
        results={}
        for p in sorted(root.iterdir()):
            k=p.name
            require(k in NAMES,'意外分组')
            results[k]=verify(p,k)
            require(results[k]==read(p/'verified.json'),'结果不一致')
            print(k,NAMES[k],results[k]['last'],flush=True)
        require(results,'空包')
        write(root/'verified.json',dict(sha256=sha,results=results))
        if not dst.exists():
            root.rename(dst)
        else:
            require(read(dst/'verified.json')==read(root/'verified.json'),'目录冲突')
        print('SHA-256 一致，已验收 %d/%d 组'%(len(results),len(NAMES)),dst)

if __name__=='__main__':
    if sys.argv[1:]==['pack']:
        pack()
    elif len(sys.argv)==4 and sys.argv[1]=='receive':
        receive(sys.argv[2],int(sys.argv[3]))
    else:
        raise SystemExit('pack | receive SHA256 SIZE')
