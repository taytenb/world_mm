"""Stream frames rendered by MuJoCo itself when a native GLFW window is unavailable.

The browser shows rendered physics state, not a separate animated robot model.
"""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
import time
import webbrowser
import mujoco
from panda_sim import ROOT, Simulation, png_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--no-open', action='store_true')
    parser.add_argument('--goal', nargs=2, type=float, default=(.65, .10))
    parser.add_argument('--block', nargs=2, type=float, default=(.50, 0.))
    args = parser.parse_args()
    sim = Simulation(args.goal, args.block)
    lock = threading.Lock()
    stop = threading.Event()
    paused = False
    error = None
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.35, 0, .20]
    camera.distance, camera.azimuth, camera.elevation = 1.8, 135, -25
    renderer = mujoco.Renderer(sim.model, 600, 960)

    def advance():
        nonlocal paused, error
        while not stop.is_set():
            began = time.monotonic()
            try:
                with lock:
                    if not paused:
                        sim.control_step()
                        if sim.phase == 'done':
                            paused = True
                            sim.save(ROOT / 'outputs/panda')
            except Exception as exc:
                error = str(exc)
                paused = True
            stop.wait(max(0., .02 - (time.monotonic() - began)))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, kind, status=200):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/':
                return self.reply((ROOT / 'scripts/panda_viewer.html').read_bytes(), 'text/html')
            if path == '/frame.png':
                with lock:
                    renderer.update_scene(sim.data, camera=camera)
                    pixels = renderer.render()
                return self.reply(png_bytes(pixels), 'image/png')
            if path == '/state':
                with lock:
                    state = dict(sim.report(), paused=paused, error=error)
                return self.reply(json.dumps(state).encode(), 'application/json')
            self.reply(b'Not found', 'text/plain', 404)

        def do_POST(self):
            nonlocal paused
            try:
                size = int(self.headers.get('Content-Length', 0))
                if self.path != '/command' or not 0 < size < 1024:
                    raise ValueError('invalid command request')
                request = json.loads(self.rfile.read(size))
                with lock:
                    command = request.get('command')
                    if command == 'pause': paused = not paused
                    elif command == 'reset': sim.reset(); paused = False
                    elif command == 'step': paused = True; sim.control_step()
                    elif command == 'camera':
                        camera.azimuth += max(-90., min(90., float(request.get('dx', 0))))
                        camera.elevation = max(-85., min(-5., camera.elevation + float(request.get('dy', 0))))
                        camera.distance = max(.6, min(4., camera.distance * float(request.get('zoom', 1))))
                    else: raise ValueError('unknown command')
                self.reply(b'{}', 'application/json')
            except (ValueError, TypeError):
                self.reply(b'{"error":"invalid command"}', 'application/json', 400)

    server = HTTPServer(('127.0.0.1', args.port), Handler)
    thread = threading.Thread(target=advance, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{args.port}'
    print(f'MuJoCo live Panda: {url}\nSpace: pause | R: reset | N: step | drag: orbit | wheel: zoom\nCtrl+C stops and saves.', flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join(timeout=5)
        server.server_close()
        sim.save(ROOT / 'outputs/panda')
        sim.controller.close()
        renderer.close()


if __name__ == '__main__':
    main()
