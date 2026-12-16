"""Render a portable, atomic snapshot for the existing read-only run server."""
import json
from html import escape
import time
from .live import atomic,clock,dump


def cell(out,key,state,cfg):
    folder=out.parent/state['name']
    path=folder/'progress.json'
    d=json.loads(path.read_text()) if path.is_file() else {}
    rows=[{k:v for k,v in e.items() if k!='clips'} for e in d.get('evaluations',[])]
    samples=[e for e in rows if e['label'].startswith('sample_')]
    peak=max(samples,key=lambda e:e['wins'],default=None)
    data=dict(state,group=key,actions=len(cfg['actions']),bonus=cfg['flag_bonus_raw'],
              total=cfg['total_steps'],step=d.get('step',0),note=d.get('note',''),
              speed=d.get('speed',0),time=d.get('time'),flags=d.get('train_flags',0),
              first=d.get('first_flag'),exits=d.get('train_exits',0),updates=d.get('updates',0),
              evaluations=rows,eval_count=sum(r['n'] for r in rows),
              down=(d.get('history') or [{}])[-1].get('action_counts',{}).get('7',0))
    if peak:
        data.update(sample_peak=peak['wins'],peak_path='%s/policy_%09d.pt'%(state['name'],peak['step']))
    if len(samples)==4:
        data['mean_sample']=sum(e['wins'] for e in samples)/sum(e['n'] for e in samples)
    return data


def scores(g):
    return {e['label']:e for e in g['evaluations']}


def contrasts(groups):
    p={k:scores(g)['last']['wins']*100/30 for k,g in groups.items()
       if g['status']=='已完成' and scores(g).get('last',{}).get('n')==30}
    result={}
    for a,b in [('A2','A0'),('A3','A1'),('A1','A0'),('A3','A2')]:
        if a in p and b in p:
            result[a+' − '+b]=p[a]-p[b]
    if len(p)==4:
        result['交互']=p['A3']-p['A2']-p['A1']+p['A0']
        result['奖励主效应']=(p['A2']-p['A0']+p['A3']-p['A1'])/2
        result['向下主效应']=(p['A1']-p['A0']+p['A3']-p['A2'])/2
    return result


def ratio(r,metric='wins'):
    return '%d/%d'%(r[metric],r['n']) if r else '—'


def rows_and_scores(g):
    table=scores(g)
    result=[ratio(table.get(k)) for k in ('last','last_sample','best','best_sample')]
    result.extend([ratio(table.get('last'),'wall'),ratio(table.get('last'),'level_changes')])
    return result


STYLE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>1-2 · 方案一</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#18382f;background:#f4f6f2;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1160px;padding:24px}header,.line{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
h1{font-size:clamp(24px,4vw,34px);margin:16px 0 4px}h2{font-size:20px;margin:16px 0 8px}
a,b,strong{color:#126851}small,p{color:#506860}small{font-size:13px}p{margin:6px 0}
section,article{background:#fff;border:1px solid #d6e2da;border-radius:14px;padding:16px;min-width:0}
section{margin:14px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
progress{width:100%;height:12px;accent-color:#14765b}strong{font-size:23px}.warn{color:#ac4118}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:right;padding:7px;border-bottom:1px solid #e1ebe4}
td:first-child,th:first-child{text-align:left}th{color:#486158}td:nth-child(2){font-weight:bold;color:#126851}
.scroll{overflow:auto}summary{cursor:pointer}details{margin-top:10px}code{overflow-wrap:anywhere}
@media(max-width:700px){main{padding:12px}.grid{grid-template-columns:1fr}article,section{padding:12px}}
</style>"""


def card(g):
    current=g['status']=='运行中'
    label=escape(g['status'])
    if current and g['time'] and time.time()-g['time']>90:
        label='超过 90 秒未更新'
    link=('<a href="../%s/live.html">训练曲线与逐局录像 →</a>'%g['name']) if g['time'] else '等候启动'
    first=format(g['first'],',') if g['first'] is not None else '—'
    down=f" · 向下 {g['down']:,} 次" if g['actions']==8 else ''
    pct=g['step']/g['total']*100
    note=escape(g['note']) if g['status'] in ('运行中','已完成','预算截止') else ''
    if g['status']=='异常':
        note='请检查 '+g['group']+'.log'
    tone='warn' if label not in ('已完成','运行中','排队中') else ''
    return f"""<article><div class="line"><b>{g['group']}　{g['actions']} 动作 · 触旗 +{g['bonus']}</b><b class="{tone}">{label}</b></div>
    <div class="line"><strong>{pct:.2f}%</strong><p>{g['step']:,} / 2,000,000 步</p></div>
    <progress value="{g['step']}" max="{g['total']}"></progress>
    <div class="line"><small>{g['speed']:,.0f} 步/秒 · {g['updates']:,} 次更新</small><small>已评估 {g['eval_count']} / 240 局</small></div>
    <p>{note}</p><small>训练触旗 {g['flags']} 次 · 首次步数 {first} · 离关 {g['exits']} 次{down}</small>
    <p>{link}</p></article>"""


def detail(g):
    if not g['evaluations']:
        return ''
    rows=[]
    for e in g['evaluations']:
        links=' '.join('<a href="../%s/%s">%s</a>'%(g['name'],r['video'],j+1) for j,r in enumerate(e['review']))
        target=' '.join('%s × %d'%pair for pair in sorted(e['targets'].items())) or '—'
        values=[e['label'],ratio(e),e['roof'],e['drop'],e['pipe_down'],e['wall'],e['level_changes'],target,e['missing'],links or '—']
        rows.append('<tr>'+''.join('<td>%s</td>'%v for v in values)+'</tr>')
    mean='%.1f%%'%(100*g['mean_sample']) if 'mean_sample' in g else '待四轮完成'
    peak=('<p>开发采样峰值 %d/15 · <code>%s</code></p>'%(g['sample_peak'],g['peak_path'])) if g.get('peak_path') else ''
    return f"""<h2>{g['group']} · 评估明细</h2><p>四轮开发采样平均触旗率 {mean}</p>{peak}<div class="scroll"><table>
    <tr><th>权重与模式</th><th>正常触旗</th><th>屋顶</th><th>管区</th><th>按下</th><th>卡墙</th><th>离关</th><th>候选目标</th><th>信息缺失</th><th>待核录像</th></tr>
    {''.join(rows)}</table></div>"""


def publish(out,manifest,states,done):
    groups={k:cell(out,k,v,manifest['configs'][k]) for k,v in states.items()}
    now=time.time()
    steps=sum(g['step'] for g in groups.values())
    tests=sum(g['eval_count'] for g in groups.values())
    delta=contrasts(groups)
    differences='　'.join('%s　%+.1f 个百分点'%(k,v) for k,v in delta.items()) or '等待成对实验完成'
    report=dict(time=now,done=done,deadline=manifest['deadline'],steps=steps,evaluated=tests,groups=groups,
                changes_pp=delta,warp_confirmed=None)
    atomic(out/'progress.json',dump(report))
    header=['组别','末次确定性','末次采样','最佳确定性','最佳采样','卡墙候选','离关待核']
    matrix=[[k]+rows_and_scores(g) for k,g in sorted(groups.items())]
    lines=['# 1-2 PPO · 方案一','',clock(now)+' · 截止 '+manifest['utc'],'',
           '共 {:,} / 8,000,000 步，已完成 {} / 960 局评估。'.format(steps,tests),'',
           '组别 | 状态 | 步数 | 训练触旗 | 首次触旗步 | 已评估','---|---|---|---|---|---']
    for k,g in groups.items():
        lines.append(' | '.join(map(str,[k,g['status'],g['step'],g['flags'],g['first'] or '—',g['eval_count']])))
    lines+=['',' | '.join(header),' | '.join(['---']*len(header))]+[' | '.join(row) for row in matrix]
    lines+=['',differences,'','末次确定性正常触旗率为主指标。路线均为待复核信号，跳关尚未确认。','',
            '[训练进度、采样曲线与路线明细](live.html) · [评估数据](progress.json)']
    atomic(out/'SUMMARY.md','\n'.join(lines)+'\n')
    table='<tr>'+''.join('<th>'+k+'</th>' for k in header)+'</tr>'
    table+=''.join('<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>' for row in matrix)
    state='队列已结束' if done else '运行中 · 每 10 秒刷新'
    refresh='' if done else '<meta http-equiv="refresh" content="10">'
    page=STYLE+refresh+f"""<main><header><b>PPO　/　1-2　/　SEED 0</b><a href="../live.html">返回训练总览</a></header>
    <h1>向下键与触旗奖励</h1><div class="line"><b>{state}</b><span>{steps:,} / 8,000,000 步　·　已评估 {tests}/960 局</span></div>
    <p id="stamp">更新于 {clock(now)}　·　截止 {manifest['utc']}</p>
    <section><h2>终测 · 正常触旗</h2><div class="scroll"><table>{table}</table></div>
    <p>{differences}</p><small>主指标为 200 万步末次确定性正常触旗率。最后两列也取末次确定性策略。横线表示尚无结果。</small></section>
    <h2>执行顺序</h2><div class="grid">{''.join(card(g) for g in groups.values())}</div>
    <section><h2>路线复核</h2><p>每 50 万步开发评估一次，两种策略各 15 局。终测每种组合 30 局。下表各项按局数统计。</p>
    <small>屋顶、落到管区、在管区按下与高位卡墙按轨迹粗筛。离关表示检测到世界或关卡变化。只有录像与目标世界相符，才能确认跳关。当前未人工确认。</small>
    {''.join(detail(g) for g in groups.values())}</section>
    <a href="progress.json">下载本页数据</a></main>"""
    if not done:
        page+='<script>if(Date.now()/1000-%s>90)document.querySelector("#stamp").prepend("队列更新已延迟 · ")</script>'%now
    atomic(out/'live.html',page+'</html>')
    if done:
        atomic(out/'result.json',dump(report))
