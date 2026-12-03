#!/usr/bin/env python3
"""Authenticated loopback control avoids signaling a reused or unrelated PID."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys

stopping = False


def request_stop(signum, frame):
    global stopping
    stopping = True


def main():
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    nonce = sys.argv[1]
    record_path = Path(sys.argv[2])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, stop=False):
            global stopping
            if not secrets.compare_digest(self.headers.get('X-Demistify-Control-Token', ''), nonce):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'service': 'Demistify handoff supervisor', 'nonce': nonce}).encode())
            if stop:
                stopping = True

        def do_GET(self):
            self.respond()

        def do_POST(self):
            self.respond(stop=self.path == '/stop')

    server = HTTPServer(('127.0.0.1', 0), Handler)
    server.timeout = 0.2
    child = subprocess.Popen(sys.argv[3:], start_new_session=True)
    record = {'pid': os.getpid(), 'nonce': nonce, 'control_port': server.server_address[1]}
    temp = record_path.with_suffix('.tmp')
    temp.write_text(json.dumps(record))
    temp.chmod(0o600)
    temp.replace(record_path)
    while child.poll() is None and not stopping:
        server.handle_request()
    server.server_close()
    if stopping and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            print('Child did not stop gracefully; no SIGKILL sent. Inspect this package log privately.')
            return 2
    return child.wait()


if __name__ == '__main__':
    sys.exit(main())
