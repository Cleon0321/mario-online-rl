"""Read-only dashboard. Only the snapshot, named evaluation reports and clips are exposed."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from urllib.parse import urlsplit
from .run_r5b import PORT, ROOT, RUNS, snapshot


class View(BaseHTTPRequestHandler):
    def data(self, data, mime):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path=='/health':
            return self.data(b'r5b-lyg0326','text/plain')
        if path in ('/','/r5b.html'):
            return self.data((ROOT/'scripts/r5b.html').read_bytes(),'text/html; charset=utf-8')
        if path=='/status':
            return self.data(json.dumps(snapshot()).encode(),'application/json')
        if not re.fullmatch(r'/(smoke|formal)/[A-P]/(dev-\d{4}|last|best)/(results\.json|[a-z0-9-]+\.mp4)',path):
            return self.send_error(404)
        file = RUNS/path[1:]
        if not file.is_file() or RUNS.resolve() not in file.resolve().parents:
            return self.send_error(404)
        if file.suffix=='.json':
            return self.data(file.read_bytes(),'application/json')
        size = file.stat().st_size
        match = re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
        start,end = 0,size-1
        if match:
            start = int(match[1])
            end = min(end,int(match[2] or end))
            if start>end:
                return self.send_error(416)
        self.send_response(206 if match else 200)
        if match:
            self.send_header('Content-Range','bytes %d-%d/%d'%(start,end,size))
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Type','video/mp4')
        self.send_header('Content-Length',str(end-start+1))
        self.end_headers()
        with file.open('rb') as f:
            f.seek(start)
            try:
                while start<=end:
                    block = f.read(min(end-start+1, 65536))
                    if not block:
                        break
                    self.wfile.write(block)
                    start += len(block)
            except (ConnectionResetError, BrokenPipeError):
                pass


if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',PORT),View).serve_forever()
