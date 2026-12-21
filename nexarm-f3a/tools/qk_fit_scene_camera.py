"""Fit the board-camera profile (vision/configs/*.json format) from a frame with pieces on the board.

vision.geometry.calibrate needs all 7x7 inner corners (OpenCV chessboard detector), i.e. an empty board.
This fit matches strong image corners to the projected 7x7 grid instead (start: the nominal V3 camera
or --init), solves PnP with RANSAC on the matches and repeats with tighter match radii. Every second
matched corner is held out for the error report, as in calibrate(). Several frames can be pooled.

    python tools/qk_fit_scene_camera.py out.json frame1.jpg [frame2.jpg ...] [--init vision/configs/x.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from vision.geometry import BOARD, GRID, SceneCamera, params  # noqa: E402


def corners(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found = cv2.goodFeaturesToTrack(gray, 700, 0.014, 6, blockSize=5)
    if found is None:
        return np.zeros((0, 2))
    return cv2.cornerSubPix(gray, found, (4, 4), (-1, -1), (3, 20, 0.02))[:, 0]


def match(cam: SceneCamera, found: np.ndarray, radius: float):
    pred = cam.project(GRID)
    d = np.linalg.norm(pred[:, None] - found[None], axis=2)
    j = d.argmin(1)
    ok = d[np.arange(len(GRID)), j] < radius
    # one image corner per grid point and vice versa
    used, keep = set(), []
    for i in np.flatnonzero(ok)[np.argsort(d[np.flatnonzero(ok), j[ok]])]:
        if j[i] not in used:
            used.add(j[i])
            keep.append(i)
    keep = np.array(sorted(keep), dtype=int)
    return keep, found[j[keep]] if len(keep) else np.zeros((0, 2))


def fit(frames: list[np.ndarray], init: dict) -> dict:
    p = dict(init)
    cam = SceneCamera(p)
    found = [corners(f) for f in frames]
    for radius in (14.0, 8.0, 5.0, 3.5):
        obj, img = [], []
        for f in found:
            idx, uv = match(cam, f, radius)
            obj.append(GRID[idx])
            img.append(uv)
        obj, img = np.concatenate(obj), np.concatenate(img)
        if len(obj) < 12:
            raise ValueError(f"only {len(obj)} grid corners matched at {radius} px")
        ideal = cam.undistort(img)
        ok, r, t, inliers = cv2.solvePnPRansac(obj, ideal, np.eye(3), None, reprojectionError=0.004,
                                               iterationsCount=500)
        if not ok:
            raise ValueError("PnP failed")
        R = cv2.Rodrigues(r)[0]
        p.update(pos=(-R.T @ t).ravel().tolist(), xyaxes=np.r_[R[0], -R[1]].tolist())
        cam = SceneCamera(p)
    # report: refit on every second match, evaluate on the others (as calibrate())
    idx_all, uv_all = [], []
    for f in found:
        idx, uv = match(cam, f, 3.5)
        idx_all.append(idx)
        uv_all.append(uv)
    obj, img = np.concatenate([GRID[i] for i in idx_all]), np.concatenate(uv_all)
    fit_mask = np.arange(len(obj)) % 2 == 0
    ok, r, t = cv2.solvePnP(obj[fit_mask], cam.undistort(img[fit_mask]), np.eye(3), None)
    R = cv2.Rodrigues(r)[0]
    q = dict(p, pos=(-R.T @ t).ravel().tolist(), xyaxes=np.r_[R[0], -R[1]].tolist())
    hold = SceneCamera(q)
    err = np.linalg.norm(hold.project(obj[~fit_mask]) - img[~fit_mask], axis=1)
    mm = 1000 * np.linalg.norm(hold.backproject(img[~fit_mask], BOARD["surface_z"]) - obj[~fit_mask], axis=1)
    base = SceneCamera(params())
    return {
        "camera": p,
        "matched_corners": int(len(obj)),
        "holdout_px": np.percentile(err, [50, 95]).tolist(),
        "holdout_mm": np.percentile(mm, [50, 95]).tolist(),
        "nominal_px": float(np.median(np.linalg.norm(base.project(obj) - img, axis=1))),
        "accepted": bool(cam.pos[2] > 0.25 and np.percentile(mm, 95) < 4 and np.linalg.norm(cam.pos - base.pos) < 0.06),
        "method": "tools/qk_fit_scene_camera.py (matched corners, pieces on the board)",
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("frames", nargs="+", type=Path)
    a.add_argument("--init", type=Path, help="start from this profile instead of the nominal V3 camera")
    args = a.parse_args()
    init = json.loads(args.init.read_text())["camera"] if args.init else params()
    frames = [cv2.imread(str(f))[:, :, ::-1].copy() for f in args.frames]
    report = fit(frames, init)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "camera"}, indent=1))


if __name__ == "__main__":
    main()
