"""Non-blocking browser live view for lerobot-teleoperate / lerobot-record.

Why: LeRobot's rerun display runs inside the 30 Hz control loop (JPEG encoding + rr.log). When the
browser viewer cannot keep up, the rerun server stops accepting data, rr.log blocks, and the follower
stops following; Ctrl+C no longer gets through either (seen 2026-11-13 and 2026-12-10).

This module replaces LeRobot's visualization hooks with a tiny MJPEG web server:
  * the control loop only stores references to the newest frames and joint values (no lock, no I/O);
  * one encoder thread turns the newest frames into JPEG at most MAX_FPS times per second, and only
    while a browser is watching;
  * every browser stream gets the newest JPEG only. A slow browser skips frames, it never builds a
    backlog, and a stalled browser blocks only its own server thread.

Usage (the .cmd launchers do this when F3A_VIEWER=1 in _env.cmd):
    python tools/live_view.py teleoperate <lerobot-teleoperate arguments> --display_data=true
    python tools/live_view.py record      <lerobot-record arguments>      --display_data=true
Port: F3A_VIEWER_PORT (default 9890). The page is http://127.0.0.1:<port>/
"""

from __future__ import annotations

import collections
import importlib
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

MAX_FPS = 15  # browser preview rate; the control loop and the dataset are not affected by it
JPEG_QUALITY = 70
STALL_S = 1.0  # the page warns when the control loop has not delivered data for this long

SCRIPTS = {
    "teleoperate": "lerobot.scripts.lerobot_teleoperate",
    "record": "lerobot.scripts.lerobot_record",
}

PAGE = """<!doctype html>
<html lang="de"><head><meta charset="utf-8"><title>NexArm Live</title>
<style>
 body { background:#111; color:#ddd; font:14px system-ui, sans-serif; margin:12px; }
 #cams { display:flex; flex-wrap:wrap; gap:12px; }
 figure { margin:0; } figcaption { margin:4px 0; color:#aaa; }
 img { width:640px; max-width:46vw; background:#222; display:block; }
 #status { font-size:16px; margin:10px 0; padding:6px 10px; border-radius:4px; display:inline-block; }
 .ok { background:#1d3d1d; color:#9f9; } .bad { background:#5a1a1a; color:#fbb; }
 table { border-collapse:collapse; margin-top:8px; }
 td, th { padding:2px 12px; text-align:right; border-bottom:1px solid #333; }
 th:first-child, td:first-child { text-align:left; }
</style></head><body>
<div id="status">verbinde ...</div>
<div id="cams"></div>
<table><thead><tr><th>Gelenk</th><th>Soll (Leader)</th><th>Ist (Follower)</th></tr></thead>
<tbody id="joints"></tbody></table>
<script>
const shown = new Set();
function addCam(name) {
  if (shown.has(name)) return;
  shown.add(name);
  const fig = document.createElement('figure');
  const cap = document.createElement('figcaption'); cap.textContent = name;
  const img = document.createElement('img');
  const load = () => { img.src = '/stream/' + encodeURIComponent(name) + '?t=' + Date.now(); };
  img.onerror = () => setTimeout(load, 1000);
  load();
  fig.append(cap, img);
  document.getElementById('cams').append(fig);
}
async function poll() {
  const st = document.getElementById('status');
  try {
    const s = await (await fetch('/state', {cache: 'no-store'})).json();
    s.cameras.forEach(addCam);
    if (s.age_s === null) { st.textContent = 'warte auf den Roboter ...'; st.className = ''; }
    else if (s.age_s > s.stall_s) {
      st.textContent = 'Steuerschleife steht seit ' + s.age_s.toFixed(1) + ' s'; st.className = 'bad';
    } else { st.textContent = 'Steuerschleife ' + s.loop_hz.toFixed(1) + ' Hz'; st.className = 'ok'; }
    const rows = Object.keys(s.action).map(k => {
      const ist = s.state[k];
      return '<tr><td>' + k.replace('.pos', '') + '</td><td>' + s.action[k].toFixed(1) + '</td><td>' +
        (ist === undefined ? '' : ist.toFixed(1)) + '</td></tr>';
    });
    document.getElementById('joints').innerHTML = rows.join('');
  } catch (e) { st.textContent = 'keine Verbindung zum Teleop-Fenster'; st.className = 'bad'; }
  setTimeout(poll, 300);
}
poll();
</script></body></html>
"""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


class LiveView:
    def __init__(self, port: int, max_fps: float = MAX_FPS, quality: int = JPEG_QUALITY):
        self.port = port
        self.url = f"http://127.0.0.1:{port}/"
        self.max_fps = max_fps
        self.quality = quality
        # Written only by the control loop (plain reference assignment, no lock).
        self._frames: dict[str, np.ndarray] = {}
        self._state: dict[str, float] = {}
        self._action: dict[str, float] = {}
        self._update_seq = 0
        self._stamps: collections.deque[float] = collections.deque(maxlen=90)
        # Encoded frames, guarded by the condition (never touched by the control loop).
        self._cond = threading.Condition()
        self._jpeg: dict[str, bytes] = {}
        self._jpeg_seq = 0
        self._stream_clients = 0
        self._page_requests = 0
        self._stop = threading.Event()
        self._server: ThreadingHTTPServer | None = None

    # ---- called from the control loop: must never block ----
    def update(self, observation: dict | None, action: dict | None) -> None:
        if observation:
            frames, state = {}, {}
            for key, value in observation.items():
                if isinstance(value, np.ndarray) and value.ndim == 3:
                    frames[key] = value
                elif _is_number(value):
                    state[key] = float(value)
            self._frames = frames
            self._state = state
        if action:
            self._action = {k: float(v) for k, v in action.items() if _is_number(v)}
        self._stamps.append(time.perf_counter())
        self._update_seq += 1

    # ---- lifecycle ----
    def start(self) -> bool:
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002  keep LeRobot's console table intact
                pass

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                try:
                    if path == "/":
                        view._page_requests += 1
                        self._send(200, "text/html; charset=utf-8", PAGE.encode())
                    elif path == "/state":
                        view._page_requests += 1
                        self._send(200, "application/json", json.dumps(view.snapshot()).encode())
                    elif path.startswith("/stream/"):
                        view._serve_stream(self, path[len("/stream/") :])
                    else:
                        self._send(404, "text/plain", b"not found")
                except (ConnectionError, OSError):
                    pass  # browser tab closed or reloaded

            def _send(self, code: int, ctype: str, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            # On Windows SO_REUSEADDR lets a second process bind the same port: refuse instead.
            allow_reuse_address = False

        try:
            self._server = Server(("127.0.0.1", self.port), Handler)
        except OSError as exc:
            print(f"[live view] Port {self.port} ist belegt ({exc}). Weiter OHNE Live-Ansicht.", flush=True)
            return False
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True).start()
        threading.Thread(target=self._encode_loop, daemon=True).start()
        threading.Thread(target=self._open_browser_unless_watched, daemon=True).start()
        print(f"[live view] Kameras im Browser: {self.url}", flush=True)
        return True

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    # ---- worker threads ----
    def _open_browser_unless_watched(self) -> None:
        # An already open tab reconnects by itself within a second; only open a new one otherwise.
        if self._stop.wait(2.0) or self._page_requests:
            return
        webbrowser.open(self.url)

    def _encode_loop(self) -> None:
        period = 1.0 / self.max_fps
        last_seq = -1
        params = [cv2.IMWRITE_JPEG_QUALITY, self.quality]
        while not self._stop.is_set():
            started = time.perf_counter()
            if self._stream_clients > 0 and self._update_seq != last_seq:
                last_seq = self._update_seq
                encoded = {}
                for name, rgb in self._frames.items():
                    try:
                        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)
                    except cv2.error:
                        continue
                    if ok:
                        encoded[name] = buf.tobytes()
                with self._cond:
                    self._jpeg = encoded
                    self._jpeg_seq += 1
                    self._cond.notify_all()
            self._stop.wait(max(0.0, period - (time.perf_counter() - started)))

    def _serve_stream(self, handler: BaseHTTPRequestHandler, name: str) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        seq = -1
        with self._cond:
            self._stream_clients += 1
        try:
            while not self._stop.is_set():
                with self._cond:
                    self._cond.wait_for(lambda: self._jpeg_seq != seq or self._stop.is_set(), timeout=1.0)
                    seq = self._jpeg_seq
                    jpeg = self._jpeg.get(name)
                if jpeg is None:
                    continue
                handler.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                    + jpeg
                    + b"\r\n"
                )
        finally:
            with self._cond:
                self._stream_clients -= 1

    def snapshot(self) -> dict:
        stamps = list(self._stamps)
        now = time.perf_counter()
        loop_hz = 0.0
        recent = [t for t in stamps if now - t <= 2.0]
        if len(recent) >= 2 and recent[-1] > recent[0]:
            loop_hz = (len(recent) - 1) / (recent[-1] - recent[0])
        return {
            "cameras": sorted(self._frames),
            "loop_hz": loop_hz,
            "age_s": (now - stamps[-1]) if stamps else None,
            "stall_s": STALL_S,
            "action": self._action,
            "state": self._state,
            "stream_clients": self._stream_clients,
        }


def install(module: Any, view: LiveView) -> None:
    """Point the LeRobot script's visualization hooks at the live view."""

    def init_visualization(display_mode: str, **_: Any) -> None:
        view.start()

    def log_visualization_data(display_mode: str, observation=None, action=None, **_: Any) -> None:
        view.update(observation, action)

    def shutdown_visualization(display_mode: str) -> None:
        view.stop()

    module.init_visualization = init_visualization
    module.log_visualization_data = log_visualization_data
    module.shutdown_visualization = shutdown_visualization


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in SCRIPTS:
        raise SystemExit(f"usage: python tools/live_view.py {{{'|'.join(SCRIPTS)}}} <lerobot arguments>")
    command = sys.argv[1]
    module = importlib.import_module(SCRIPTS[command])
    install(module, LiveView(int(os.environ.get("F3A_VIEWER_PORT", "9890"))))
    sys.argv = [f"lerobot-{command}", *sys.argv[2:]]
    module.main()


if __name__ == "__main__":
    main()
