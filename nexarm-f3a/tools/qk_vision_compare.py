"""Compare King pose models (stage 2 alone, no motors) on the same bursts of board-camera frames.

Each burst is four 640x480 scene frames over >= 0.3 s, measured like the 3-stage pipeline does it
(rl/qk_pipeline.py: Stability gate on the burst, grid residual of the newest frame). Every model sees the
identical frames, so the table compares models, not lighting or timing.

  recorded run (client --record-dir with --scene-size 640x480):
    python tools/qk_vision_compare.py --run outputs/runs/qk3_real_01 --ticks 1:120
  live board camera (arm out of the picture; only the camera is opened):
    python tools/qk_vision_compare.py --camera 0 --bursts 5
  manual live test with a window (move the King between measurements, Esc or Ctrl+C ends):
    python tools/qk_vision_compare.py --camera 0 --bursts 0 --show --weights outputs/vision/adapted.pt

--weights defaults to every *.pt in outputs/vision/. --calibration defaults to the newest
outputs/vision/scene_*.json, else vision/configs/scene_20261216_ep03.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "rl")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from qk_pipeline import pick_burst  # noqa: E402
from vision.geometry import SceneCamera  # noqa: E402
from vision.inference import NeuralPoseProvider, Stability, grid_residual  # noqa: E402

WINDOW_S = 0.44


def default_calibration() -> Path:
    found = sorted((ROOT / "outputs/vision").glob("scene_*.json"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else ROOT / "vision/configs/scene_20261216_ep03.json"


def recorded_bursts(run: Path, ticks: str, count: int):
    rows = [json.loads(line) for line in (run / "ticks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    lo, _, hi = ticks.partition(":")
    rows = [r for r in rows if int(lo or 0) <= r["tick"] <= int(hi or 10**9) and not r.get("scene_repeat")]
    if not rows:
        raise SystemExit(f"{run}: no scene frames in ticks {ticks}")
    starts = np.linspace(0, len(rows) - 1, count + 1, dtype=int)[:-1]
    for s in starts:
        window = [r for r in rows[s:] if r["time"] - rows[s]["time"] <= WINDOW_S]
        frames = [(r["time"], cv2.imread(str(run / r["scene"]))[:, :, ::-1].copy()) for r in window]
        if len(frames) >= 4 and frames[-1][0] - frames[0][0] >= 0.3 and frames[0][1].shape == (480, 640, 3):
            yield f"tick {window[0]['tick']}", frames


def live_bursts(index: int, count: int, pause: float):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"camera {index} does not open")
    try:
        t_end = time.perf_counter() + 1.0  # warm-up: exposure settles, first frames can be black
        while time.perf_counter() < t_end:
            cap.read()
        for k in (range(count) if count > 0 else itertools.count()):
            frames = []
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < WINDOW_S:
                ok, bgr = cap.read()
                if ok and bgr.shape == (480, 640, 3):
                    frames.append((time.perf_counter(), bgr[:, :, ::-1].copy()))
            yield f"live {k + 1}", frames
            if pause and (count <= 0 or k + 1 < count):
                time.sleep(pause)
                for _ in range(5):
                    cap.read()  # drop buffered frames
    finally:
        cap.release()


def measure(provider, burst, grid, grid_max):
    provider.gate = Stability()
    provider.last = None
    confs, vis = [], []
    pose = None
    for t, rgb in burst:
        pose = provider(rgb, t, grid < grid_max)
        confs.append(float(pose.confidence))
        vis.append(float(np.min(pose.visibility)) if pose.visibility is not None else 0.0)
    assert pose is not None
    return pose, float(np.mean(confs)), float(np.min(vis))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = a.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="recorded run folder with ticks.jsonl and ticks/*_scene.jpg")
    src.add_argument("--camera", type=int, help="live board camera index (DirectShow on Windows: 0)")
    a.add_argument("--ticks", default=":", help="with --run: tick range lo:hi (default all)")
    a.add_argument("--bursts", type=int, default=4, help="bursts to measure (default 4; 0 = until Esc/Ctrl+C, live)")
    a.add_argument("--show", action="store_true", help="window with the newest burst frame and each model's result")
    a.add_argument("--pause", type=float, default=1.0, help="with --camera: seconds between bursts")
    a.add_argument("--weights", nargs="+", type=Path, help="model files (default outputs/vision/*.pt)")
    a.add_argument("--calibration", type=Path, default=None, help="camera profile JSON")
    a.add_argument("--grid-max", type=float, default=3.0, help="grid residual limit in px (pipeline: 3)")
    a.add_argument("--save", type=Path, help="write one overlay JPEG per burst and model into this folder")
    a.add_argument("--json", type=Path, help="append every result as one JSON line to this file")
    args = a.parse_args()

    weights = args.weights or sorted((ROOT / "outputs/vision").glob("*.pt"))
    if not weights:
        raise SystemExit("no model files: pass --weights")
    calibration = args.calibration or default_calibration()
    report = json.loads(Path(calibration).read_text(encoding="utf-8"))
    cam = SceneCamera(report["camera"])
    print(f"calibration {calibration} (accepted {report.get('accepted')})")
    providers = {}
    for w in weights:
        tic = time.perf_counter()
        providers[w.stem] = NeuralPoseProvider(str(w), cam)
        print(f"loaded {w.stem:<12} {time.perf_counter() - tic:.1f} s")
    bursts = (recorded_bursts(args.run, args.ticks, args.bursts) if args.run
              else live_bursts(args.camera, args.bursts, args.pause))
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    summary = {name: [] for name in providers}
    head = f"{'burst':<11}{'model':<13}{'grid':>5}  {'state':<9}{'conf':>5}{'vis':>5}  {'result':<18}{'xyz mm':<24}{'angle':>6}{'sigma':>12}{'s':>6}"
    print(head)
    print("-" * len(head))
    if args.bursts <= 0 and args.run:
        raise SystemExit("--bursts 0 only with --camera")
    view = Viewer() if args.show else None
    try:
        for label, frames in bursts:
            if view is not None and view.stopped():
                break
            run_burst(label, frames, providers, cam, args, summary, view)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        if view is not None:
            view.close()
    print("\nsummary")
    for name, rows in summary.items():
        if rows:
            valid = sum(v for v, _, _ in rows)
            states = {s: sum(1 for _, _, x in rows if x == s) for s in {x for _, _, x in rows}}
            print(f"  {name:<12} valid {valid}/{len(rows)}  mean conf {np.mean([c for _, c, _ in rows]):.2f}  states {states}")


class Viewer:
    """tkinter window as in vision.dashboard (the plugin's OpenCV has no GUI)."""

    def __init__(self):
        import tkinter as tk

        self.win = tk.Tk()
        self.win.title("Queens Kiss | King-Erkennung (nur Kamera) | Esc beendet")
        self.label = tk.Label(self.win)
        self.label.pack()
        self._stop = False
        self.win.protocol("WM_DELETE_WINDOW", self._set_stop)
        self.win.bind("<Escape>", lambda e: self._set_stop())

    def _set_stop(self):
        self._stop = True

    def stopped(self):
        self.win.update()
        return self._stop

    def show(self, rgb):
        from PIL import Image, ImageTk

        pic = Image.fromarray(rgb)
        pic.thumbnail((self.win.winfo_screenwidth() - 50, self.win.winfo_screenheight() - 90))
        self.label.photo = ImageTk.PhotoImage(pic)
        self.label.configure(image=self.label.photo)
        self.win.update()

    def close(self):
        try:
            self.win.destroy()
        except Exception:
            pass


def run_burst(label, frames, providers, cam, args, summary, view):
    from vision.dashboard import draw

    burst = pick_burst(frames)
    grid = float(grid_residual(burst[-1][1], cam))
    panels = []
    for name, provider in providers.items():
        tic = time.perf_counter()
        pose, conf, vis = measure(provider, burst, grid, args.grid_max)
        sec = time.perf_counter() - tic
        result = "VALID" if pose.valid else (pose.rejection_reason or "-")
        xyz = "" if pose.grasp_xyz_m is None else str([round(v * 1000, 1) for v in pose.grasp_xyz_m])
        ang = "" if pose.angle_deg is None else f"{pose.angle_deg:.1f}"
        sig = "" if pose.position_uncertainty_mm is None else \
            f"{pose.position_uncertainty_mm:.1f}mm/{pose.angle_uncertainty_deg:.0f}d"
        print(f"{label:<11}{name:<13}{grid:>5.1f}  {pose.state:<9}{conf:>5.2f}{vis:>5.2f}  {result:<18}{xyz:<24}{ang:>6}{sig:>12}{sec:>6.1f}")
        summary[name].append((pose.valid, conf, pose.state))
        row = dict(burst=label, model=name, grid_px=round(grid, 2), state=pose.state, conf=round(conf, 3),
                   min_vis=round(vis, 3), valid=bool(pose.valid), reason=pose.rejection_reason,
                   xyz_mm=None if pose.grasp_xyz_m is None else [round(v * 1000, 1) for v in pose.grasp_xyz_m],
                   angle_deg=None if pose.angle_deg is None else round(float(pose.angle_deg), 1),
                   seconds=round(sec, 2), source=str(args.run or f"camera {args.camera}"))
        if args.json:
            with args.json.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
        if args.save:
            img = burst[-1][1][:, :, ::-1].copy()
            for (u, v), c in zip(pose.uv, [(255, 195, 50), (30, 225, 255), (155, 80, 255)]):
                if np.isfinite([u, v]).all():
                    cv2.circle(img, (int(u), int(v)), 5, c, -1)
            cv2.putText(img, f"{name} {pose.state} {conf:.2f} {result}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imwrite(str(args.save / f"{label.replace(' ', '_')}_{name}.jpg"), img)
        if view is not None:
            panels.append(draw(burst[-1][1], f"{name} [{label}]", pose, cam, sec * 1000, None, grid, mode="BURST"))
    if view is not None and panels:
        view.show(np.hstack(panels))


if __name__ == "__main__":
    main()
