"""One writer per campaign. Portable snapshots, including for file:// viewers."""
from pathlib import Path
import json
import html
import os
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'


def atomic(path, text):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(text, encoding='utf-8')
    os.replace(temp, path)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def clock(ts):
    return time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(ts))


def render(data,template,*,current):
    raw=dump(data).replace('<',r'\u003c')
    prefix='./'+data['name']+'/' if current else './'
    links=[]
    if not current:
        links.append('<a href="../live.html">返回实时进度</a>')
    else:
        for path in sorted(RUNS.glob('exp_*/completion.json')):
            other=json.loads(path.read_text())
            if other.get('status')=='已完成' and other['name']!=data['name']:
                links.append('<a href="./%s/live.html">%s</a>' % (
                    html.escape(path.parent.name),html.escape(other['phase'])))
    return (template.replace('/*DATA*/null',raw)
            .replace('href="./PLACEHOLDER/', 'href="'+prefix)
            .replace('<!--links-->','　 · 　'.join(links))
            .replace('/*ACTIVE*/true','true' if current or data['status'] in ('运行中','排队中') else 'false'))


def summary(d):
    val = d.get('evaluation') or {}
    return '\n'.join([
        '# 马里奥实验进度 · ' + d['phase'], '',
        '**' + d['status'] + '**　' + d['note'], '',
        '更新时间 ' + clock(d['time']) + '　·　进程 ' + str(d['pid']), '',
        '进度 %s / %s %s　·　%.1f%%' % (format(d['step'],','),format(d['total'],','),d['unit'],100*d['step']/d['total']),
        '','训练 %.1f %s/秒　·　含评估均速 %.1f　·　已用 %.1f 分钟　·　纯训练预计剩余 %s' % (
            d.get('speed',0),d['unit'],d['step']/max(d['elapsed'],.001),d['elapsed']/60,
            ('约 %.1f 分钟'%(d['eta']/60)) if d.get('eta') is not None else '待估计'),
        '', '训练触旗 %s 次　·　参数更新 %s 次' % (d.get('train_flags','—'),d.get('updates','—')),
        '', ('最近评估 %s　·　通关 %d/%d　·　平均最远 x %.1f　·　平均原生回报 %.1f' %
             (val['label'],val['wins'],val['n'],val['x'],val['raw'])) if val else '当前阶段暂无独立评估',
        '', '运行目录 ' + d['name'], '', '[打开看板](live.html)　·　[详细数据]('+d['name']+'/progress.json)', '',
        '运行中若超过 90 秒无更新，请检查进程。训练触旗不计入独立评估。',''])


class Live:
    def __init__(self, directory, phase, total, unit='决策步', note='初始化', group=None, isolated=False):
        self.path = directory
        self.group = group
        self.isolated = isolated
        self.history_limit = 800
        self.start = time.time()
        self.data = dict(name=directory.name, phase=phase, status='运行中', pid=os.getpid(),
                         step=0, total=total, unit=unit, note=note, history=[], evaluations=[])
        self.template=(ROOT/'scripts'/'live.html').read_text(encoding='utf-8')
        self.pulse()

    def log(self, kind, **kw):
        with (self.path/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(dump(dict(type=kind,time=time.time(),**kw))+'\n')

    def point(self, row):
        self.data['history'].append(row)
        self.log('update',**row)
        if len(self.data["history"])>self.history_limit:
            # Plot a rolling window. Full history is retained in events.jsonl.
            self.data['history']=self.data['history'][-self.history_limit:]

    def evaluated(self, row):
        self.data['evaluations'].append(row)
        self.data['evaluation']=row
        self.log('evaluation',**row)
        self.pulse()

    def pulse(self, **kw):
        d=self.data
        now=time.time()
        d.update(time=now,elapsed=now-self.start,**kw)
        d['eta']=(d['total']-d['step'])/d['speed'] if d.get('speed',0)>0 and d['step']<=d['total'] else None
        raw=dump(d)
        atomic(self.path/'progress.json',raw+'\n')
        atomic(self.path/'live.html',render(d,self.template,current=False))
        if self.isolated:
            return
        if self.group:
            from .paired_monitor import publish
            publish(RUNS,self.group,atomic,dump,summary)
            return
        atomic(RUNS/'live.html',render(d,self.template,current=True))
        atomic(RUNS/'STATUS.md',summary(d))
        atomic(RUNS/'active.json',dump(dict(name=d['name']))+'\n')

    def finish(self, status, note):
        self.log('finish',status=status,note=note)
        self.pulse(status=status,note=note)
        atomic(self.path/'completion.json',dump(self.data)+'\n')
