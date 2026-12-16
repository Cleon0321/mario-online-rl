"""Joint progress page for independent training processes on the same host."""
import fcntl
from html import escape
import json
from pathlib import Path


def primary(data):
    return next((r for r in reversed(data['evaluations'])
                 if r['label'].startswith('dev_') or r['label'] in ('best','last')),None)


def card(data):
    name=escape(data['name'])
    last=primary(data)
    if last:
        score=f"{last['label']}　{last['wins']}/{last['n']} 通关"
        details=f"平均原生回报 {last['raw']:.1f} · 平均最远 x {last['x']:.1f}"
    else:
        score='等候首次独立评估'
        details='每 50 万步评估 15 局' if data['phase'].startswith('Gate 2A') else '每约 10 万步评估 15 局'
    percent=data['step']*100/data['total']
    remaining=data.get('eta')
    eta='待估计' if remaining is None else f"约 {remaining/60:.0f} 分钟"
    if data['status']!='运行中' or data['step']==data['total']:
        eta='—'
    return f"""<section data-ts="{data['time']}" data-running="{int(data['status'] in ('运行中','排队中'))}">
    <div class="row"><b>{escape(data['phase'])}</b><em>{escape(data['status'])}</em></div>
    <h2>{percent:.2f}%</h2>
    <progress max="{data['total']}" value="{data['step']}"></progress>
    <div class="row"><strong>{data['step']:,} / {data['total']:,} 步</strong><small>{data.get('speed',0):.1f} 步/秒</small></div>
    <p>{escape(data['note'])}</p>
    <small>参数更新 {data.get('updates',0):,} 次 · 训练触旗 {data.get('train_flags',0)} 次</small>
    <p class="metrics">{escape(data.get('metrics','正在初始化'))}</p>
    <small>纯训练预计剩余 {eta} · <time></time></small>
    <hr><small>独立评估 · 确定性策略</small><h3>{score}</h3>
    <small>{details}</small>
    <p><a href="./{name}/live.html">查看曲线、评估与录像 →</a></p></section>"""


def dashboard(rows,dump):
    page=(Path(__file__).resolve().parents[1]/'scripts'/'paired.html').read_text(encoding='utf8')
    compact=[{k:v for k,v in d.items() if k not in ('history','evaluation')} for d in rows]
    embedded=dump(compact).replace('<',r'\u003c')
    return page.replace('/*SNAPSHOT*/null',embedded).replace('<!--GROUP-->',''.join(map(card,rows)))


def publish(root,names,atomic,dump,summary):
    with (root/'.gate1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[]
        names=list(names)
        following='exp_gate2a_ppo_seed0'
        if 'exp_gate1a_ppo_seed0' in names and following not in names and (root/following/'progress.json').exists():
            names.append(following)
        for name in names:
            path=root/name/'progress.json'
            if path.exists():
                rows.append(json.loads(path.read_text(encoding='utf8')))
        atomic(root/'live.html',dashboard(rows,dump))
        atomic(root/'STATUS.md','\n---\n\n'.join(summary(d) for d in rows))
        atomic(root/'active.json',dump(dict(name=names[0],names=names))+'\n')
