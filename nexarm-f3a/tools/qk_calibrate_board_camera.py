"""Board-camera profile from the live camera with an EMPTY board (all 7x7 inner corners visible).

Grabs one frame from the scene camera (DirectShow index 0 on Windows; only the camera is opened, no
motors), saves it and fits the camera with vision.geometry.calibrate (25 corners fit, 24 held out).
Use the written JSON with the server (--qk-calibration), vision.dashboard and tools/qk_vision_compare.py.

    python tools/qk_calibrate_board_camera.py               # camera 0 -> outputs/vision/scene_<date>_empty.json
    python tools/qk_calibrate_board_camera.py --image f.jpg # from a saved frame instead
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from vision.geometry import calibrate  # noqa: E402


def grab(index: int, warmup_s: float = 1.5, wait_s: float = 0.0):
    """One frame after the warm-up. With wait_s > 0: wait (up to wait_s) until the 7x7 inner corners are
    found in 3 frames in a row (board cleared, no hands over it), then take the last of them."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"camera {index} does not open (close the dashboard / client first)")
    try:
        frame = None
        t_end = time.perf_counter() + warmup_s
        while time.perf_counter() < t_end or frame is None:
            ok, bgr = cap.read()
            if ok and bgr is not None and bgr.shape == (480, 640, 3):
                frame = bgr
        if wait_s <= 0:
            return frame
        t_end, hits, last_note = time.perf_counter() + wait_s, 0, 0.0
        print("waiting for the empty board (all 49 inner corners visible) ...", flush=True)
        while time.perf_counter() < t_end:
            for _ in range(3):
                cap.read()  # drop buffered frames
            ok, bgr = cap.read()
            if not ok or bgr is None or bgr.shape != (480, 640, 3):
                continue
            found, _ = cv2.findChessboardCornersSB(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (7, 7),
                                                   flags=cv2.CALIB_CB_EXHAUSTIVE)
            hits = hits + 1 if found else 0
            if hits >= 3:
                print("empty board seen in 3 frames in a row", flush=True)
                return bgr
            if time.perf_counter() - last_note > 15:
                last_note = time.perf_counter()
                print(f"  still waiting ({t_end - time.perf_counter():.0f} s left)", flush=True)
        raise SystemExit("timeout: the 7x7 grid was never found (pieces left? board cut off? hand in the picture?)")
    finally:
        cap.release()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--image", type=Path, help="use this 640x480 frame instead of the camera")
    a.add_argument("--wait", type=float, default=0.0, help="seconds to wait for the empty board (default 0)")
    a.add_argument("--out", type=Path, help="profile JSON (default outputs/vision/scene_<YYYYMMDD_HHMM>_empty.json)")
    args = a.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M")
    out = args.out or ROOT / f"outputs/vision/scene_{stamp}_empty.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.image:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            raise SystemExit(f"{args.image}: not readable")
    else:
        bgr = grab(args.camera, wait_s=args.wait)
        frame_path = out.with_suffix(".jpg")
        cv2.imwrite(str(frame_path), bgr)
        print(f"frame saved: {frame_path}")
    try:
        report = calibrate(bgr[:, :, ::-1].copy())
    except ValueError as exc:
        raise SystemExit(f"calibration failed: {exc} (board empty? whole board in the picture? arm out of view?)")
    report["source"] = str(args.image or f"camera {args.camera}")
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "camera"}, indent=1))
    print(f"profile written: {out}  (accepted: {report['accepted']})")


if __name__ == "__main__":
    main()
