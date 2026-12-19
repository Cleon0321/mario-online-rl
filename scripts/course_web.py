from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import json, re
from scripts.course_run import PORT, ROOT, snapshot, folder

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url=urlsplit(self.path).path
        if url=='/health':
            data,kind=b'course-18','text/plain'
        elif url in ('/','/course.html'):
            data,kind=(ROOT/'scripts/course.html').read_bytes(),'text/html;charset=utf-8'
        elif url=='/status':
            data,kind=json.dumps(snapshot()).encode(),'application/json'
        elif re.fullmatch('/[A-R]/(cam.png|last.mp4|last.json)',url):
            _,k,name=url.split('/')
            path=folder(k)/name
            if not path.is_file() or path.is_symlink():
                return self.send_error(404)
            data=path.read_bytes()
            kind={'png':'image/png','mp4':'video/mp4','json':'application/json'}[path.suffix[1:]]
        else:
            return self.send_error(404)
        match=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
        if match:
            start,end=int(match[1]),min(int(match[2] or len(data)-1),len(data)-1)
            if start>end:
                return self.send_error(416)
            self.send_response(206)
            self.send_header('Content-Range','bytes %d-%d/%d'%(start,end,len(data)))
            data=data[start:end+1]
        else:
            self.send_response(200)
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',PORT),Handler).serve_forever()
