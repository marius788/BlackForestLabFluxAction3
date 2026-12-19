"""V3 world frame in metres. Pixels refer to pixel centres, RGB throughout."""

import json
import tomllib
from pathlib import Path

import cv2
import numpy as np

from cloud.sim_camera import load_config

ROOT = Path(__file__).resolve().parents[1]
SPEC = tomllib.loads((ROOT / "sim_v3/measurements.toml").read_text(encoding="utf8"))
BOARD = {
    "center_xy": np.array(SPEC["board"]["center_xy_mm"]) / 1000,
    "surface_z": SPEC["board"]["surface_z_mm"] / 1000,
    "pitch_xy": np.array(SPEC["board"]["playing_size_mm"]) / 8000,
}
grid_x, grid_y = np.meshgrid(np.arange(-3, 4), np.arange(-3, 4))
grid_xy = np.c_[grid_x.ravel(), grid_y.ravel()] * BOARD["pitch_xy"] + BOARD["center_xy"]
GRID = np.c_[grid_xy, np.full(49, BOARD["surface_z"])]
PARTS = ("foot", "body", "crown")
# Local z from the compiled compound king (m). Heights above support are a separate quantity.
LOCAL = np.array([0.00364, 0.02574, 0.05889])
HEIGHT = np.array([0.013, 0.0117, 0.0096])


class SceneCamera:
    """OpenCV fisheye optics with the V3 MuJoCo camera extrinsic."""

    def __init__(self, p):
        self.pos = np.asarray(p["pos"], dtype=float)
        x, y = np.asarray(p["xyaxes"], dtype=float).reshape(2, 3)
        x = x / np.linalg.norm(x)
        y = y - x * (x @ y)
        y = y / np.linalg.norm(y)
        self.R = np.column_stack([x, y, np.cross(x, y)])
        half = np.deg2rad(p["fisheye_hfov_deg"]) / 2
        k1 = p["distortion_k1"]
        f = 320 / (half * (1 + k1 * half**2))
        cx, cy = p["principal_point"]
        self.K = np.array([[f, 0, cx - 0.5], [0, f, cy - 0.5], [0, 0, 1.0]])
        self.D = np.array([k1, 0, 0, 0])

    def project(self, pts):
        local = (np.atleast_2d(pts) - self.pos) @ self.R
        visible = local[:, 2] < -1e-8
        uv = np.full((len(local), 2), np.nan)
        if visible.any():
            pinhole = local[visible, :2] * [-1.0, 1.0] / local[visible, 2:]
            uv[visible] = cv2.fisheye.distortPoints(pinhole[:, None], self.K, self.D)[:, 0]
        return uv

    def undistort(self, uv):
        points = np.ascontiguousarray(np.atleast_2d(uv), dtype=float)
        return cv2.fisheye.undistortPoints(points[:, None], self.K, self.D)[:, 0]

    def backproject(self, uv, z_plane):
        x, y = self.undistort(uv).T
        rays = np.c_[x, -y, np.full(len(x), -1.0)] @ self.R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z_plane - self.pos[2]) / rays[:, 2]
            points = self.pos + t[:, None] * rays
        points[(t <= 0) | (np.abs(x) >= 1e5) | (np.abs(y) >= 1e5)] = np.nan
        return points


def params():
    p = load_config(ROOT / "config/sim_camera_detail.json", dataset="nexarm_chess_v2_so101")["scene"]
    v = SPEC["scene_camera"]
    return dict(
        pos=(np.array(v["pos_mm"]) / 1000).tolist(),
        xyaxes=v["xyaxes"],
        **{k: p[k] for k in ("principal_point", "fisheye_hfov_deg", "distortion_k1")},
    )


def angle_error(a, b):
    return abs((a - b + 90) % 180 - 90)


def support(cam, uv):
    """Reject ambiguous intersections along the edge, on the lip and inside the box."""
    options = []
    for name, z in (("board", BOARD["surface_z"]), ("table", 0.0)):
        xyz = cam.backproject(uv, z + HEIGHT)
        x, y = xyz[1, :2]
        edge = np.max(abs(xyz[:, :2] - BOARD["center_xy"]), axis=1)
        if name == "board" and edge.max() < 0.149:
            options.append((name, xyz))
        if (
            name == "table"
            and edge.min() > 0.162
            and -0.34 < x < 0.325
            and -0.43 < y < 0.05
            and not (x < -0.237 and y < -0.28)
            and not (abs(x) < 0.095 and y > -0.08)
        ):
            options.append((name, xyz))
    return options[0] if len(options) == 1 else (None, None)


def grid_check(rgb, cam):
    """Detect a full board independently. Reorder using the V3 prior, allow no auto-rotation."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, (7, 7), flags=cv2.CALIB_CB_EXHAUSTIVE)
    if not ok:
        return None
    pred = cam.project(GRID)
    g = corners.reshape(7, 7, 2)
    variants = [np.rot90(x, k).reshape(-1, 2) for x in (g, g.transpose(1, 0, 2)) for k in range(4)]
    return min(variants, key=lambda x: np.median(np.linalg.norm(pred - x, axis=1)))


def calibrate(rgb):
    """Fit 25 inner corners, report errors on the remaining 24 only."""
    p = params()
    base = SceneCamera(p)
    uv = grid_check(rgb, base)
    if uv is None:
        raise ValueError("7x7 grid missing")
    ideal = base.undistort(uv)
    fit = np.arange(49) % 2 == 0
    ok, r, t = cv2.solvePnP(GRID[fit], ideal[fit], np.eye(3), None)
    if not ok:
        raise ValueError("PnP failed")
    R = cv2.Rodrigues(r)[0]
    p.update(pos=(-R.T @ t).ravel().tolist(), xyaxes=np.r_[R[0], -R[1]].tolist())
    cam = SceneCamera(p)
    err = np.linalg.norm(cam.project(GRID[~fit]) - uv[~fit], axis=1)
    mm = 1000 * np.linalg.norm(cam.backproject(uv[~fit], BOARD["surface_z"]) - GRID[~fit], axis=1)
    return {
        "camera": p,
        "holdout_px": np.percentile(err, [50, 95]).tolist(),
        "holdout_mm": np.percentile(mm, [50, 95]).tolist(),
        "nominal_px": float(np.median(np.linalg.norm(base.project(GRID) - uv, axis=1))),
        "accepted": bool(
            cam.pos[2] > 0.25 and np.percentile(mm, 95) < 4 and np.linalg.norm(cam.pos - base.pos) < 0.06
        ),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = calibrate(cv2.imread(args.image)[:, :, ::-1])
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    print(report)
