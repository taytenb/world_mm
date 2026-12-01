"""Local live Rust simulation bridge; serves only the viewer and Three.js assets."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import subprocess
import argparse
import webbrowser

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    for name in ['three.module.js', 'three.core.js']:
        if not (ROOT / 'vendor/three' / name).exists():
            raise SystemExit('Missing Three.js assets; see README setup instructions.')
    subprocess.run(['sh', str(ROOT / 'scripts/cargo-local.sh'), 'build', '--offline', '--bin', 'live-robot'], cwd=ROOT, check=True)
    worker = subprocess.Popen([str(ROOT / 'target/debug/live-robot')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, payload, content_type='application/json', status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            files = {'/': ROOT / 'scripts/robot.html', '/robot.js': ROOT / 'scripts/robot.js',
                     '/three.module.js': ROOT / 'vendor/three/three.module.js',
                     '/three.core.js': ROOT / 'vendor/three/three.core.js'}
            file = files.get(self.path)
            if file is None:
                return self.reply(b'Not found', 'text/plain', 404)
            self.reply(file.read_bytes(), 'text/html' if self.path == '/' else 'text/javascript')

        def do_POST(self):
            if self.path != '/command':
                return self.reply(b'{}', status=404)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size < 1024:
                    raise ValueError('invalid request size')
                data = json.loads(self.rfile.read(size))
                command = data['command']
                if command not in ['reset', 'run', 'pause', 'tick']:
                    raise ValueError('invalid command')
                if command == 'reset':
                    strategy = data.get('strategy', 'disagreement')
                    if strategy not in ['fixed', 'random', 'disagreement']:
                        raise ValueError('invalid strategy')
                    command += f" {int(data.get('initial', 0))} {int(data.get('budget', 6))} {strategy} {int(data.get('task_budget', 6))}"
                worker.stdin.write(command + '\n')
                worker.stdin.flush()
                self.reply(worker.stdout.readline().encode())
            except (ValueError, KeyError, TypeError):
                self.reply(b'{"error":"invalid request"}', status=400)

    server = HTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://127.0.0.1:{args.port}'
    print(f'Live robot viewer: {url}\nCtrl+C stops the simulator.', flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.terminate()
        worker.wait()


if __name__ == '__main__':
    main()
