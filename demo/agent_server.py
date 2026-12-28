"""Loopback-only player. One deliberate same-origin POST per inference."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import secrets
import subprocess
import threading

from .agent import DOCS, Episode, FRAMES, GOALS, VIDEO, plan
from .astra_supervisor import canonical, need

PUBLIC = {'index.html', 'player.css', 'player.js', 'assets/mark.svg',
          'contact.css', 'contact.js', 'assets/architecture.svg',
          'first-visit.html', 'first-visit.js', 'first-visit.css',
          'data/first-visit/followup.json', 'data/first-visit/guarded-trace.json',
          'data/first-visit/replay.json', 'data/first-visit/confirmation.json', 'data/first-visit/trace.json',
          'occlusion-study.html', 'occlusion-study.js', 'occlusion-study.css',
          'data/occlusion/alignment.json',
          'data/occlusion/results.json', 'data/occlusion/trace.json', 'data/occlusion/registration.json',
          'transfer-study.html', 'transfer-study.css', 'transfer-study.js',
          'data/transfer/evaluation.json', 'data/transfer/motion.json', 'data/transfer/split.json',
          'data/transfer/support.json',
          'probe-study.html', 'probe-study.css', 'probe-study.js',
          *('data/probe/' + name + '.json' for name in
            ('example', 'evaluation', 'replication', 'stepped', 'followup')),
          'contact-study.html', 'contact-study.css', 'contact-study.js',
          *('data/contact/' + name + '.json' for name in
            ('evaluation', 'replication', 'damping', 'damping-replication', 'transfer')),
          'assets/contact/robotcam.json', 'assets/contact/trace.json', 'assets/contact/cover.jpg', 'assets/contact/cycle.mp4',
          'assets/fonts/Manrope-Variable.ttf', 'assets/agent/parked.png', VIDEO,
          *('data/agent-' + mission + '.json' for mission in GOALS)}


def make_server(client, port):
    key = secrets.token_urlsafe(32)
    lock = threading.Lock()
    current = None
    ticket = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body=b'', content_type='application/json', extra=None):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy',
                             "default-src 'self'; media-src blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get('Host') != host:
                return self.reply(403)
            path = 'index.html' if self.path == '/' else self.path[1:]
            if path not in PUBLIC:
                return self.reply(404)
            body = (DOCS / path).read_bytes()
            if path == 'index.html':
                body = body.replace(b'<!-- local-session -->',
                                    b'<meta name="session" content="' + key.encode() + b'">')
            self.reply(200, body, mimetypes.guess_type(path)[0] or 'application/octet-stream')

        def do_POST(self):
            nonlocal current, ticket
            if (self.path not in ('/step', '/plan') or self.headers.get('Host') != host
                    or self.headers.get('Origin') != 'http://' + host
                    or self.headers.get('X-Session') != key
                    or self.headers.get('Content-Type') != 'application/json'):
                return self.reply(403)
            try:
                size = int(self.headers.get('Content-Length', 0))
                need(0 < size <= 1024, 'Invalid payload')
                body = json.loads(self.rfile.read(size))
                need(isinstance(body, dict) and set(body) in (
                    {'mission', 'ticket'}, {'mission', 'ticket', 'goal'}), 'Unexpected request')
                mission = body['mission']
                need(isinstance(mission, str) and (mission in GOALS or mission == 'custom'), 'Invalid mission')
                if self.path == '/plan':
                    need(body['ticket'] is None, 'Plan cannot resume')
                if body['ticket'] is None:
                    need(('goal' in body) == (mission == 'custom'), 'Invalid goal')
                else:
                    need(isinstance(body['ticket'], str) and 'goal' not in body, 'Invalid continuation')
            except ValueError:
                return self.reply(400)
            if not lock.acquire(blocking=False):
                return self.reply(409)
            try:
                if body['ticket'] is None:
                    current = Episode(mission, body.get('goal'))
                    if self.path == '/plan':
                        ticket = None
                        return self.reply(200, canonical(plan(current, client)))
                elif (current is None or current.mission != body['mission']
                      or not ticket or ticket != body['ticket']):
                    return self.reply(409)
                ticket = None  # consume even on a failed or timed-out model turn
                step = current.step(client)
                if current.view in FRAMES:
                    ticket = secrets.token_urlsafe(24)
                return self.reply(200, canonical(dict(step=step, ticket=ticket)))
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError):
                current = ticket = None
                return self.reply(503, b'{"error":"Inference unavailable or action refused"}')
            finally:
                lock.release()

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    host = '127.0.0.1:' + str(server.server_port)
    return server


def serve(client, port):
    with make_server(client, port) as server:
        print(f'Open http://127.0.0.1:{server.server_port}/ to run a replay or request inference.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
