"""Read-only loopback monitor with a fixed allowlist."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
import shutil
import time
from src.r6 import RUNS,read

def snapshot():
    root=RUNS/('formal' if (RUNS/'formal/plan.json').exists() else 'smoke')
    p=read(root/'plan.json')
    groups=[]
    now=time.time()
    for j in p['jobs']:
        path=root/j['id']
        s=read(path/'progress.json',{})
        fail=read(path/'train.exit.json') or read(path/'final.exit.json')
        age=round(now-s.get('updated',now))
        phase=s.get('phase','初始化')
        if fail:
            phase='退出异常 '+str(fail)
        stale=age>240 and phase not in ('等待全组冻结','已验收')
        groups.append(dict(id=j['id'],gpu=j['gpu'],age=age,phase=phase,warning=bool(fail or stale),
            budget=s.get('budget',p['base']['total_steps']),step=s.get('step',0),updates=s.get('updates',0),
            sps=s.get('sps',0),dev=s.get('dev',[]),levels=s.get('levels',{}),wins=s.get('wins',{}),
            evaluated=s.get('evaluated',0),expected=s.get('expected',0),saved=s.get('saved',0),
            results=s.get('results',{}),restarts=s.get('restarts',0)))
    return dict(groups=groups,free=round(shutil.disk_usage(root).free/2**30,1),name=root.name,
                complete=(root/'complete.json').exists(),frozen=(root/'locked.json').exists())

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path=self.path.split('?')[0]
        if path in ('/','/r6.html'):
            data=Path(__file__).with_name('r6.html').read_bytes()
            kind='text/html'
        elif path=='/status.json':
            data=json.dumps(snapshot(),ensure_ascii=False).encode()
            kind='application/json'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def log_message(self,*args):
        pass

def serve():
    ThreadingHTTPServer(('127.0.0.1',8779),Handler).serve_forever()
