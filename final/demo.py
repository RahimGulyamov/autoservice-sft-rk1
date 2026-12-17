"""Build a self-contained comparison page, optionally serve live CPU search on loopback."""
import sys,json,argparse
from http.server import BaseHTTPRequestHandler,HTTPServer
import numpy as np
from pipeline import ROOT, read, docs
from retrieve import dataset

def build():
    db=docs()
    rows=read(ROOT/'results/comparison.jsonl')
    x=np.load(ROOT/'results/vectors.npy',allow_pickle=False)
    split=len(db)
    _,queries=dataset()
    payload=dict(rows=rows,docs=db,x=x[:split].tolist(),ids=list(db),
                 q={q['id']:v.tolist() for q,v in zip(queries,x[split:]) if q['split']!='dev'})
    blob=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    html=(ROOT/'demo/template.html').read_text(encoding='utf8').replace('__PAYLOAD__',blob)
    (ROOT/'demo/index.html').write_text(html,encoding='utf8')
    return html.encode('utf8')

class Handler(BaseHTTPRequestHandler):
    def valid(self):
        return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}'
    def send_body(self,kind,body):
        self.send_response(200)
        self.send_header('Content-Type',kind+'; charset=UTF-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if not self.valid() or self.path!='/interactive':
            return self.send_error(404)
        self.send_body('text/html',self.server.page)
    def do_POST(self):
        if not self.valid() or self.path!='/query' or self.headers.get('Origin')!='http://'+self.headers['Host']:
            return self.send_error(403)
        if self.headers.get_content_type()!='application/json':return self.send_error(400)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<8000:raise ValueError()
            q=json.loads(self.rfile.read(size))['q']
            if not isinstance(q,str) or not 1<=len(q.strip())<=800:raise ValueError()
        except (ValueError,KeyError,TypeError):
            return self.send_error(400)
        from live import ask
        out=ask(q)
        self.send_body('application/json',json.dumps(out,ensure_ascii=False).encode('utf8'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--serve',action='store_true')
    p.add_argument('--port',type=int,default=8876)
    a=p.parse_args()
    page=build()
    print('demo/index.html',len(page),'bytes',flush=True)
    if a.serve:
        with HTTPServer(('127.0.0.1',a.port),Handler) as srv:
            srv.page=page
            print(f'http://127.0.0.1:{srv.server_port}/interactive',flush=True)
            try:srv.serve_forever()
            except KeyboardInterrupt:pass
