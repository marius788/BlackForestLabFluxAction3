"""Motor-free camera/video replay. Tk works with headless OpenCV."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .geometry import BOARD, SceneCamera, params
from .inference import NeuralPoseProvider, OpenCVPoseProvider, grid_residual


def draw(rgb, name, p, cam, ms, fps, err, mode="DRY RUN"):
    image = rgb.copy()
    h = BOARD["surface_z"]
    for i in range(-4, 5):
        coords = np.column_stack((np.full(33, i * 0.036), np.linspace(-0.144, 0.144, 33)))
        for xy in (coords, coords[:, ::-1]):
            grid = cam.project(np.c_[xy + BOARD["center_xy"], np.full(len(xy), h)])
            cv2.polylines(image, [np.rint(grid).astype(np.int32)], False, (100, 190, 255), 1, cv2.LINE_AA)
    image = cv2.addWeighted(image, 0.45, rgb, 0.55, 0)
    if p.detected and p.uv:
        pts = np.rint(p.uv).astype(int)
        cv2.line(image, tuple(pts[0]), tuple(pts[2]), (255, 230, 60), 2)
        for pt, col, visible in zip(pts, [(50, 195, 255), (255, 225, 30), (255, 80, 155)], p.visibility):
            cv2.circle(image, tuple(pt), 4, col, -1 if visible >= 0.6 else 1)
    if p.grasp_xyz_m:
        normal = np.array([-p.axis_xy[1], p.axis_xy[0], 0])
        ends = cam.project(p.grasp_xyz_m + np.outer([-0.026, 0, 0.026], normal))
        a, b, c = np.rint(ends).astype(int)
        for pt in (a, c):
            cv2.arrowedLine(image, tuple(pt), tuple(b), (55, 245, 235), 2, tipLength=0.38)
    color = (
        (60, 230, 132)
        if p.valid
        else (
            (255, 215, 55)
            if p.rejection_reason in ("settling", "uncertain", "moving", "low_confidence")
            else (255, 85, 92)
        )
    )
    cv2.rectangle(image, (0, 0), (639, 479), color, 3)
    image[:88] = image[:88] // 5
    timing = f"{ms:.1f} ms"
    if fps is not None:
        timing += f"   {fps:.1f} FPS"
    if err is not None:
        timing += f"   grid {err:.1f}px"
    lines = [
        f"{name} | {p.state}  {p.confidence:.2f} | {p.rejection_reason or 'STABLE / VALID'}",
        f"{timing}   {mode}",
    ]
    if p.grasp_xyz_m:
        x, y, z = np.array(p.grasp_xyz_m) * 1000
        lines += [
            f"XYZ {x:.1f} {y:.1f} {z:.1f} mm  axis {p.angle_deg:.1f} deg",
            f"sigma ~{p.position_uncertainty_mm:.1f} mm  ~{p.angle_uncertainty_deg:.1f} deg | {p.surface}",
        ]
    for k, text in enumerate(lines):
        cv2.putText(image, text, (10, 19 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    return image


def frames(src):
    if src.isdecimal():
        # DirectShow numbers the cameras like LeRobot and config/inference.yaml (0 = board camera);
        # the default Media Foundation order on Windows put the laptop's front camera at 0.
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(int(src))
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if not cap.isOpened():
                raise RuntimeError("camera unavailable")
            while True:
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError("frame missing")
                yield perf_counter(), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    elif Path(src).is_dir():
        from .data import read_jsonl

        root = Path(src)
        if not (root / "frames.jsonl").exists():
            raise ValueError("directory playback requires frames.jsonl with capture timestamps")
        prev_group = None
        offset = 0.0
        for r in read_jsonl(root / "frames.jsonl"):
            if "pts" not in r and "t_s" not in r:
                raise ValueError("no capture timestamp")
            if prev_group != r.get("group"):
                offset += 100000.0
            prev_group = r.get("group")
            f = root / (r.get("file") or r["image"])
            yield offset + r.get("pts", r.get("t_s")), cv2.imread(str(f))[:, :, ::-1].copy()
    else:
        import av

        with av.open(src, mode="r") as video:
            for f in video.decode(video=0):
                yield float(f.pts * f.time_base), f.to_ndarray(format="rgb24")


def run(a):
    report = json.loads(a.calibration.read_text()) if a.calibration else None
    cam = SceneCamera(report["camera"] if report else params())
    providers = {}
    if a.weights:
        providers["Neural"] = NeuralPoseProvider(a.weights, cam)
    if a.reference:
        providers["OpenCV"] = OpenCVPoseProvider(cv2.imread(a.reference)[:, :, ::-1], cam)
    if not providers:
        raise ValueError("specify --weights and/or --reference")
    if a.save:
        a.save.mkdir(parents=True, exist_ok=False)
    else:
        import tkinter as tk

        from PIL import Image, ImageTk

        win = tk.Tk()
        win.title("Queens Kiss | Nur Kamera | Esc beendet")
        view = tk.Label(win)
        view.pack()
        stop = [False]
        win.protocol("WM_DELETE_WINDOW", lambda: stop.__setitem__(0, True))
        win.bind("<Escape>", lambda e: stop.__setitem__(0, True))
    start = perf_counter()
    stream = frames(a.source)
    try:
        for i, (t, rgb) in enumerate(stream):
            err = grid_residual(rgb, cam)
            ok = bool(report and report["accepted"] and err < 3)
            images = [rgb]
            for name, model in providers.items():
                tic = perf_counter()
                pose = model(rgb, t, ok)
                ms = (perf_counter() - tic) * 1000
                images.append(draw(rgb, name, pose, cam, ms, (i + 1) / (perf_counter() - start), err))
            full = np.hstack(images)
            if a.save:
                if not cv2.imwrite(str(a.save / f"{i:06}.jpg"), full[:, :, ::-1]):
                    raise OSError("output failed")
            else:
                pic = Image.fromarray(full)
                pic.thumbnail((win.winfo_screenwidth() - 50, win.winfo_screenheight() - 90))
                view.photo = ImageTk.PhotoImage(pic)
                view.configure(image=view.photo)
                win.update()
                if stop[0]:
                    break
            if a.limit and i + 1 >= a.limit:
                break
    finally:
        stream.close()
        if not a.save:
            win.destroy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", help="camera index, video or ordered frame directory")
    p.add_argument("--weights")
    p.add_argument("--reference")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
