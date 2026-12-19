"""Stateless Railway entry point. Serve only the project overview and browser viewer."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import os

ROOT=Path(__file__).resolve().parent
HTML=(ROOT/'explorer.html').read_text(encoding='utf8').replace('/*DATA*/','null').replace(
    '<!--LAUNCHER-->',(ROOT/'landing.html').read_text(encoding='utf8')).replace(
    "media-src 'self' file:",'media-src blob:').encode('utf8')
ROUTES={'/':(HTML,'text/html; charset=utf-8'),'/health':(b'ok','text/plain; charset=utf-8'),
        '/favicon.ico':(b'','image/x-icon')}


class Handler(BaseHTTPRequestHandler):
    def reply(self,body):
        data,kind=ROUTES.get(self.path.partition('?')[0],(None,'text/plain'))
        self.send_response(200 if data is not None else 404)
        data=data or b''
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src blob:; img-src data:; connect-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        if body:self.wfile.write(data)

    def do_GET(self):
        self.reply(True)

    def do_HEAD(self):
        self.reply(False)

    def log_message(self,*args):
        pass


if __name__=='__main__':
    port=int(os.environ.get('PORT','8080'))
    with ThreadingHTTPServer((os.environ.get('HOST','0.0.0.0'),port),Handler) as server:
        print('Speech Atlas listening on port',port,flush=True)
        server.serve_forever()
