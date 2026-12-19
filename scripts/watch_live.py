"""Read the atomic monitor, optionally serving a read-only loopback page."""
from pathlib import Path
import argparse
import json
import html
import time
import re
import sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.live import RUNS, summary, atomic, dump
from src.paired_monitor import dashboard
from src.gate2b_monitor import page as gate_page, snapshot as gate_snapshot
from src.multi_2b import page as multi_page, snapshot as multi_snapshot


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        name=urlsplit(self.path).path.lstrip('/') or 'live.html'
        if name in ('gate2b.html','gate2b.json','multi.html','multi.json','warp.html','warp.json','r3.json','r3.html'):
            is_json=name.endswith('.json')
            if name.startswith('r3.'):
                from src.r3_results import snapshot
                content=dump(snapshot()).encode() if is_json else Path(__file__).with_name('r3.html').read_bytes()
            elif name.startswith('gate2b.'):
                content=(dump(gate_snapshot()) if is_json else gate_page()).encode()
            else:
                warp=name.startswith('warp.')
                content=(dump(multi_snapshot(warp=warp)) if is_json else multi_page(warp=warp)).encode()
            self.send_response(200)
            self.send_header('Content-Type',('application/json' if is_json else 'text/html')+'; charset=utf-8')
            self.send_header('Content-Length',str(len(content)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(content)
            return
        if not re.fullmatch(r'live\.html|exp_[a-zA-Z0-9_]+/(live\.html|progress\.json|events\.jsonl|[a-zA-Z0-9_]+\.mp4)',name):
            return self.send_error(404)
        dest=(RUNS/name).resolve()
        if name=='live.html' and not dest.is_file():
            links=['<li><a href="r3.html">R3 · 远端跳关</a></li>',
                   '<li><a href="warp.html">1-2 · 跳关专项</a></li>',
                   '<li><a href="multi.html">1-2 · 八卡对照</a></li>',
                   '<li><a href="gate2b.html">Gate 2B · NoisyNet DQN 专用看板</a></li>']
            for path in sorted(RUNS.glob('exp_*/live.html')):
                folder=path.parent.name
                if re.fullmatch(r'exp_[A-Za-z0-9_]+',folder):
                    title='方案一 · 四组汇总' if folder=='exp_plan_a' else folder
                    links.append('<li><a href="%s/live.html">%s</a></li>'%(folder,html.escape(title)))
            content=('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="15">'
                     '<title>训练总览</title><main style="font:18px/2 system-ui;margin:5vw">'
                     '<h1>训练总览</h1><ul>'+(''.join(links) or '等待首个实验启动')+'</ul></main>').encode()
        elif RUNS not in dest.parents or not dest.is_file():
            return self.send_error(404)
        else:
            content=dest.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type',{'.html':'text/html; charset=utf-8','.mp4':'video/mp4','.json':'application/json','.jsonl':'text/plain; charset=utf-8'}[dest.suffix])
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(content)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--watch',action='store_true')
    p.add_argument('--serve',type=int)
    p.add_argument('--snapshot', action='store_true', help='save an offline overview of the current group')
    args=p.parse_args()
    if args.serve:
        ThreadingHTTPServer(('127.0.0.1',args.serve),Viewer).serve_forever()
    while True:
        active=json.loads((RUNS/'active.json').read_text())
        if args.watch:
            print('\033[2J\033[H',end='')
        names=active.get('names',[active['name']])
        following='exp_gate2a_ppo_seed0'
        if following not in names and (RUNS/following/'progress.json').exists():
            names.append(following)
        if args.snapshot:
            rows=[json.loads((RUNS/name/'progress.json').read_text()) for name in names
                  if (RUNS/name/'progress.json').exists()]
            extra=RUNS/'exp_recheck_2a_1m_seed0'/'completion.json'
            if extra.exists():
                review=json.loads(extra.read_text())
                for row in rows:
                    if row['name']==following and review['status']=='已完成':
                        row['recheck']=review['evaluation']
            atomic(RUNS/'overview.html',dashboard(rows,dump))
            print(RUNS/'overview.html')
            break
        for name in names:
            path=RUNS/name/'progress.json'
            if not path.exists():
                print(name,'等待初始化')
                continue
            d=json.loads(path.read_text())
            if d['status'] in ('运行中','排队中') and time.time()-d['time']>90:
                print('⚠ 超过 90 秒未更新')
            print(summary(d),d.get('metrics',''),flush=True)
        if not args.watch:
            break
        time.sleep(5)
