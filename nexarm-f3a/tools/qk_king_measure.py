"""Board-camera OpenCV estimate of the lying King vs. the grasp point of real phase-2 episodes.

    python tools/qk_king_measure.py "F:/queens kiss/nexarm_king_toss_20261217_173148"

Per episode of a LeRobot v3 king-toss recording ("Pick up the fallen black king and toss it into the red box."):
  1. reference = last scene frame (King in the box, arm off the board); target = median of the first 0.5 s
     (King lying still, arm at home);
  2. OpenCV: dark contours that appeared (tools/qk_scene_probe.candidates), shaft centre and image axis;
  3. pixel -> robot frame with the calibrated fisheye model of the simulator's scene camera (geometry of
     rl/qk_env.FastFisheye84). The shaft point is intersected with the plane of the lying King's body axis
     (board surface + KING_AXIS_Z), not with the board plane: the camera looks down at an angle;
  4. ground truth: forward kinematics of the measured joints when the gripper closes on the King (the
     grasp of the toss, tools/extract_qk_tosses.toss_pair: an open -> closed edge, not the closed rest
     pose at the start of a recording), pinch site of the MuJoCo model; the jaws close across the King, so the King's
     axis is perpendicular to the jaw opening axis;
  5. error: pinch <-> estimated shaft point, split into across the axis (what the open jaws must absorb)
     and along the axis (also contains where the operator chose to grasp), and the axis angle error.
Camera check: the 7 x 7 inner board corners found in the reference frame vs. the projected simulator
corners (px residual of the camera model, independent of the King).

Writes outputs/qk_vision/king_measure_<dataset>/ (summary.json, summary.md, one overlay PNG per episode).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "rl"))
sys.path.insert(0, str(REPO / "tools"))

KING_AXIS_Z = 0.013          # m above the board surface (rl/qk_expert.py Z_STAIRS comment)
START_S = 0.5                # target = median of the first START_S seconds


class SceneCamera:
    """Fisheye model of config 'scene' (pos, xyaxes, fisheye_hfov_deg, distortion_k1, principal_point)."""

    def __init__(self, cam: dict):
        self.pos = np.asarray(cam["pos"], dtype=float)
        xa = np.asarray(cam["xyaxes"], dtype=float)
        x = xa[:3] / np.linalg.norm(xa[:3])
        y = xa[3:] - x * float(x @ xa[3:])
        y /= np.linalg.norm(y)
        self.R = np.stack([x, y, np.cross(x, y)], axis=1)          # columns: camera axes in the world
        self.k1 = float(cam.get("distortion_k1", 0.0))
        half = math.radians(float(cam.get("fisheye_hfov_deg", 96.0))) / 2.0
        self.f = 320.0 / (half * (1.0 + self.k1 * half ** 2))
        self.cx, self.cy = (float(v) for v in cam.get("principal_point", [320.0, 240.0]))

    def project(self, pts) -> np.ndarray:
        d = (np.atleast_2d(np.asarray(pts, dtype=float)) - self.pos) @ self.R
        rho = np.hypot(d[:, 0], d[:, 1])
        theta = np.arctan2(rho, -d[:, 2])
        r = self.f * theta * (1.0 + self.k1 * theta ** 2)
        s = np.where(rho > 1e-12, r / np.maximum(rho, 1e-12), 0.0)
        return np.column_stack([self.cx - 0.5 + d[:, 0] * s, self.cy - 0.5 - d[:, 1] * s])

    def backproject(self, uv, z_plane: float) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        dx, dy = uv[:, 0] + 0.5 - self.cx, uv[:, 1] + 0.5 - self.cy
        r = np.hypot(dx, dy)
        theta = r / self.f
        for _ in range(8):
            theta -= (self.f * theta * (1 + self.k1 * theta ** 2) - r) / (self.f * (1 + 3 * self.k1 * theta ** 2))
        s = np.where(r > 1e-9, np.sin(theta) / np.maximum(r, 1e-9), 0.0)
        dcam = np.column_stack([dx * s, -dy * s, -np.cos(theta)])
        dw = dcam @ self.R.T
        t = (z_plane - self.pos[2]) / dw[:, 2]
        return self.pos + dw * t[:, None]


# ------------------------------------------------------------------------------------------ data
def load_episodes(root: Path):
    import pandas as pd

    data = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    meta = pd.read_parquet(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet"))[0])
    start = dict(zip(meta.episode_index, meta["videos/observation.images.scene/from_timestamp"]))
    eps = {}
    for ep, g in data.groupby("episode_index"):
        eps[int(ep)] = {"action": np.stack(g["action"].to_numpy()).astype(float),
                        "state": np.stack(g["observation.state"].to_numpy()).astype(float),
                        "video_t0": float(start[ep])}
    return eps


def scene_frames(root: Path, eps: dict, fps: float = 30.0) -> None:
    """Decode the scene video once; store the first START_S seconds and the last frame per episode."""
    import av

    want = {}
    for ep, e in eps.items():
        n = len(e["action"])
        for k in list(range(int(START_S * fps))) + [n - 1]:
            want[round((e["video_t0"] + k / fps) * fps)] = (ep, k)
        e["frames"] = {}
    path = glob.glob(str(root / "videos" / "observation.images.scene" / "*" / "*.mp4"))[0]
    with av.open(path) as c:
        s = c.streams.video[0]
        for f in c.decode(s):
            idx = round(float(f.pts * s.time_base) * fps)
            if idx in want:
                ep, k = want.pop(idx)
                eps[ep]["frames"][k] = f.to_ndarray(format="rgb24")
            if not want:
                break


# ------------------------------------------------------------------------------------------ geometry
def board_corners_world(board: dict) -> np.ndarray:
    p = float(board["pitch_xy"][0]) if "pitch_xy" in board else float(board["square_size"])
    cx, cy = board["center_xy"]
    g = (np.arange(7) - 3.0) * p             # inner corners; the set is symmetric under the 180 deg yaw
    xx, yy = np.meshgrid(g, g)
    return np.column_stack([cx + xx.ravel(), cy + yy.ravel(), np.full(49, board["surface_z"])])


def board_check(gray_ref: np.ndarray, cam: SceneCamera, corners_w: np.ndarray) -> dict:
    """Camera check on the episode's own frame: pull each projected inner corner to the nearest image
    corner (cv2.cornerSubPix) and report how far it moved. Corners hidden by pieces give outliers,
    hence the median. A camera that is off by more than ~5 px does not converge and shows large values."""
    proj = cam.project(corners_w).astype(np.float32).reshape(-1, 1, 2)
    refined = cv2.cornerSubPix(gray_ref, proj.copy(), (6, 6), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    shift = np.linalg.norm((refined - proj)[:, 0], axis=1)
    return {"found": True, "median_px": round(float(np.median(shift)), 2),
            "p75_px": round(float(np.percentile(shift, 75)), 2)}


def fit_camera(corners_px: np.ndarray, cam0: SceneCamera, corners_w: np.ndarray) -> tuple[SceneCamera, dict]:
    """Camera pose from the 49 inner board corners; intrinsics (fisheye f, k1, principal point) stay.

    The fisheye pixels are turned into ideal pinhole coordinates and solved with cv2.solvePnP. The 7 x 7
    corner grid looks the same after a quarter turn of the board, so all 8 index orientations are fitted
    and the best-fitting one closest to the simulator's camera position is kept.
    """
    dx, dy = corners_px[:, 0] + 0.5 - cam0.cx, corners_px[:, 1] + 0.5 - cam0.cy
    r = np.hypot(dx, dy)
    theta = r / cam0.f
    for _ in range(8):
        theta -= (cam0.f * theta * (1 + cam0.k1 * theta ** 2) - r) / (cam0.f * (1 + 3 * cam0.k1 * theta ** 2))
    t = np.where(r > 1e-9, np.tan(theta) / np.maximum(r, 1e-9), 0.0)
    norm = np.column_stack([dx * t, dy * t]).astype(np.float64)
    grid = np.arange(49).reshape(7, 7)
    best = None
    for k in range(4):
        for flip in (False, True):
            g = np.rot90(grid, k)
            g = g.T if flip else g
            obj = corners_w[g.ravel()].astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            Rcv = cv2.Rodrigues(rvec)[0]
            centre = (-Rcv.T @ tvec).ravel()
            cam = SceneCamera({"pos": centre.tolist(), "xyaxes": [*Rcv[0], *(-Rcv[1])],
                               "distortion_k1": cam0.k1, "principal_point": [cam0.cx, cam0.cy]})
            cam.f = cam0.f
            res = np.linalg.norm(cam.project(obj) - corners_px, axis=1)
            key = (round(float(np.median(res)), 1), float(np.linalg.norm(centre - cam0.pos)))
            if centre[2] > corners_w[0, 2] and (best is None or key < best[0]):
                best = (key, cam, res)
    if best is None:
        raise ValueError("camera pose fit failed")
    (_, shift), cam, res = best
    return cam, {"residual_px_median": round(float(np.median(res)), 2), "residual_px_max": round(float(res.max()), 2),
                 "pos_m": np.round(cam.pos, 4).tolist(), "shift_from_sim_mm": round(shift * 1000, 1)}


def latest_empty_board() -> Path | None:
    photos = sorted((REPO / "outputs" / "qk_vision").glob("*/*_leer_*/0000.png"))
    return photos[-1] if photos else None


def board_polygon_mask(shape, cam: SceneCamera, board: dict) -> np.ndarray:
    p = float(board["pitch_xy"][0])
    cx, cy = board["center_xy"]
    edge = np.linspace(-4 * p, 4 * p, 17)
    outline = np.concatenate([np.column_stack([edge, np.full(17, -4 * p)]), np.column_stack([np.full(17, 4 * p), edge]),
                              np.column_stack([edge[::-1], np.full(17, 4 * p)]), np.column_stack([np.full(17, -4 * p), edge[::-1]])])
    pts = cam.project(np.column_stack([cx + outline[:, 0], cy + outline[:, 1], np.full(len(outline), board["surface_z"])]))
    return cv2.fillPoly(np.zeros(shape, np.uint8), [pts.astype(np.int32)], 255)


class FK:
    """Pinch site and jaw axis of the V3 MuJoCo model for measured joint degrees."""

    def __init__(self):
        import mujoco
        from qk_env import QueensKissEnv

        self.mj = mujoco
        self.env = QueensKissEnv(randomize=False, render_images=False, seed=0)

    def __call__(self, degrees):
        e = self.env
        e._set_arm(np.asarray(degrees, dtype=float))
        self.mj.mj_kinematics(e.robot.model, e.robot.data)
        pinch = e.robot.data.site_xpos[e._pinch].copy()
        jaw = e.robot.data.xmat[e._link6].reshape(3, 3)[:, 0].copy()   # jaw opening axis (qk_env.solve_arm_ik)
        return pinch, jaw


def king_region(ref: np.ndarray, cur: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Pixels (x, y) of the largest new dark region; same thresholds as qk_scene_probe.candidates."""
    current = cv2.medianBlur(cur, 5)
    change = cv2.subtract(cv2.medianBlur(ref, 5), current)
    dark = ((change > 8) & (current <= 38) & (mask != 0)).astype(np.uint8)
    shapes = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(shapes)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == k)
    return np.column_stack([xs, ys]).astype(float)


def plane_pca(cam: "SceneCamera", pixels: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Centre, long axis and elongation of a pixel region after back-projection onto the plane z."""
    w = cam.backproject(pixels, z)[:, :2]
    c = w.mean(axis=0)
    val, vec = np.linalg.eigh(np.cov((w - c).T))
    return c, vec[:, 1], float(np.sqrt(val[1] / max(val[0], 1e-12)))


def axis_angle(v) -> float:
    return math.degrees(math.atan2(v[1], v[0])) % 180.0


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


# ------------------------------------------------------------------------------------------ main
def measure(root: Path, out: Path, board_photo: Path | None) -> dict:
    from extract_qk_tosses import grasp_release_pairs, toss_pair
    from qk_scene_probe import candidates

    fk = FK()
    cfg = fk.env.robot.camera_cfg
    board = cfg["board"]
    cam_sim = SceneCamera(cfg["scene"])
    corners_w = board_corners_world(board)
    cam, fit = cam_sim, {"source": "simulator scene camera (not fitted)"}
    if board_photo is not None:
        gray = cv2.cvtColor(cv2.imdecode(np.frombuffer(board_photo.read_bytes(), np.uint8), cv2.IMREAD_COLOR),
                            cv2.COLOR_BGR2GRAY)
        ok, found = cv2.findChessboardCornersSB(gray, (7, 7), flags=cv2.CALIB_CB_EXHAUSTIVE)
        if ok:
            cam, fit = fit_camera(found[:, 0].astype(float), cam_sim, corners_w)
            fit["source"] = str(board_photo)
            sim_res = np.linalg.norm(cam_sim.project(corners_w)[:, None] - found[:, 0][None], axis=2).min(axis=1)
            fit["sim_camera_residual_px_median"] = round(float(np.median(sim_res)), 1)
        else:
            fit["source"] = f"board not found in {board_photo}, simulator camera used"
    print("camera:", json.dumps(fit), flush=True)
    eps = load_episodes(root)
    scene_frames(root, eps)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep, e in sorted(eps.items()):
        frames = e["frames"]
        n = len(e["action"])
        if n - 1 not in frames or not frames:
            rows.append({"ep": ep, "error": "frames missing"})
            continue
        ref_rgb = frames[n - 1]
        start = np.median(np.stack([frames[k] for k in sorted(frames) if k < n - 1]), axis=0).astype(np.uint8)
        ref, cur = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY), cv2.cvtColor(start, cv2.COLOR_RGB2GRAY)
        check = board_check(ref, cam, corners_w)
        check["sim_camera_median_px"] = board_check(ref, cam_sim, corners_w)["median_px"]
        mask = board_polygon_mask(ref.shape, cam, board)
        found = candidates(ref, cur, mask)
        found = sorted(found, key=lambda c: -c["size_px"][0] * c["size_px"][1])
        row = {"ep": ep, "board_check": {k: v for k, v in check.items() if k != "corners_px"},
               "contours": len(found)}
        # ground truth when the jaws close on the King for the toss (else the last grasp of the episode)
        pair = toss_pair(e["action"]) or (grasp_release_pairs(e["action"]) or [None])[-1]
        i0 = int(pair[0]) if pair else None
        if i0 is not None:
            pinch, jaw = fk(e["state"][i0, :5].tolist() + [e["state"][i0, 5]])
            king_axis_true = np.array([-jaw[1], jaw[0]])
            row.update(t_close_s=round(i0 / 30.0, 2), grasp_xyz_mm=np.round(pinch * 1000, 1).tolist(),
                       grasp_height_mm=round((pinch[2] - board["surface_z"]) * 1000, 1),
                       true_axis_deg=round(axis_angle(king_axis_true), 1))
        if found and found[0]["shaft_guess_px"] is not None:
            c = found[0]
            uv = np.asarray(c["shaft_guess_px"], dtype=float)
            a = math.radians(c["image_angle_deg"])
            d = np.array([math.cos(a), math.sin(a)]) * 12.0
            z = board["surface_z"] + KING_AXIS_Z
            p0, p1, p2 = cam.backproject(np.stack([uv, uv - d, uv + d]), z)
            ax = (p2 - p1)[:2] / np.linalg.norm((p2 - p1)[:2])
            row.update(shaft_px=uv.round(1).tolist(), image_angle_deg=c["image_angle_deg"], near_edge=c["near_edge"],
                       est_xyz_mm=np.round(p0 * 1000, 1).tolist(), est_axis_deg=round(axis_angle(ax), 1),
                       est_on_board_plane_mm=np.round(cam.backproject(uv, board["surface_z"])[0] * 1000, 1).tolist())
            region = king_region(ref, cur, mask)
            if region is not None and len(region) >= 20:
                _, pax, elong = plane_pca(cam, region, z)
                row.update(pca_axis_deg=round(axis_angle(pax), 1), pca_elongation=round(elong, 2))
                if i0 is not None:
                    row["pca_axis_err_deg"] = round(angle_diff(axis_angle(pax), row["true_axis_deg"]), 1)
            if i0 is not None:
                diff = pinch[:2] - p0[:2]
                row.update(err_mm=round(float(np.linalg.norm(diff)) * 1000, 1),
                           err_across_mm=round(abs(float(diff @ np.array([-ax[1], ax[0]]))) * 1000, 1),
                           err_along_mm=round(abs(float(diff @ ax)) * 1000, 1),
                           err_axis_deg=round(angle_diff(axis_angle(ax), row["true_axis_deg"]), 1),
                           err_axis_signed_deg=round((row["true_axis_deg"] - axis_angle(ax) + 90.0) % 180.0 - 90.0, 1),
                           err_xy_mm=np.round(diff * 1000, 1).tolist())
        rows.append(row)
        # overlay: green = OpenCV, red = grasp point (FK) projected, blue = simulator board corners
        img = cv2.cvtColor(start, cv2.COLOR_RGB2BGR)
        for q in cam.project(corners_w):
            cv2.circle(img, tuple(int(v) for v in q.round()), 2, (255, 80, 0), -1)
        if "shaft_px" in row:
            uv = np.asarray(row["shaft_px"])
            a = math.radians(row["image_angle_deg"])
            d = np.array([math.cos(a), math.sin(a)]) * 25
            cv2.line(img, tuple((uv - d).astype(int)), tuple((uv + d).astype(int)), (0, 220, 0), 2)
            cv2.circle(img, tuple(uv.astype(int)), 4, (0, 220, 0), -1)
        if i0 is not None:
            q = cam.project(pinch)[0]
            cv2.drawMarker(img, tuple(q.round().astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, f"ep{ep} err {row.get('err_mm', '-')} mm across {row.get('err_across_mm', '-')} "
                    f"axis {row.get('err_axis_deg', '-')} deg", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(str(out / f"ep{ep:02d}.png"), img)

    ok = [r for r in rows if "err_mm" in r]
    checks = [r["board_check"]["median_px"] for r in rows if r.get("board_check", {}).get("found")]
    checks_sim = [r["board_check"]["sim_camera_median_px"] for r in rows if r.get("board_check", {}).get("found")]

    def stat(key):
        v = np.array([r[key] for r in ok], dtype=float)
        return {"median": round(float(np.median(v)), 1), "p90": round(float(np.percentile(v, 90)), 1),
                "max": round(float(v.max()), 1)} if len(v) else None

    bias = None
    if ok:
        xy = np.array([r["err_xy_mm"] for r in ok])
        sa = np.array([r["err_axis_signed_deg"] for r in ok])
        bias = {"xy_mean_mm": np.round(xy.mean(axis=0), 1).tolist(), "xy_std_mm": np.round(xy.std(axis=0), 1).tolist(),
                "axis_mean_deg": round(float(sa.mean()), 1), "axis_std_deg": round(float(sa.std()), 1)}
    summary = {"dataset": str(root), "camera": fit, "bias_grasp_minus_estimate": bias, "episodes": len(rows), "measured": len(ok),
               "board_corner_residual_px_median": round(float(np.median(checks)), 2) if checks else None,
               "board_corner_residual_px_median_sim_camera": round(float(np.median(checks_sim)), 2) if checks_sim else None, "err_mm": stat("err_mm"), "err_across_mm": stat("err_across_mm"),
               "err_along_mm": stat("err_along_mm"), "err_axis_deg": stat("err_axis_deg"), "pca_axis_err_deg": stat("pca_axis_err_deg"),
               "grasp_height_mm": stat("grasp_height_mm") if ok else None, "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    lines = ["| ep | contours | board px | err mm | across mm | along mm | axis err deg | grasp height mm | close s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bc = r.get("board_check", {})
        lines.append(f"| {r['ep']} | {r.get('contours', '-')} | {bc.get('median_px', '-') if bc.get('found') else 'n/a'} | "
                     f"{r.get('err_mm', '-')} | {r.get('err_across_mm', '-')} | {r.get('err_along_mm', '-')} | "
                     f"{r.get('err_axis_deg', '-')} | {r.get('grasp_height_mm', '-')} | {r.get('t_close_s', '-')} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--board-photo", type=Path, help="empty-board photo for the camera pose (default: latest *_leer_*)")
    ap.add_argument("--sim-camera", action="store_true", help="use the simulator's scene camera pose unchanged")
    args = ap.parse_args()
    out = args.out or REPO / "outputs" / "qk_vision" / f"king_measure_{args.dataset.name}"
    photo = None if args.sim_camera else (args.board_photo or latest_empty_board())
    s = measure(args.dataset, out, photo)
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1))
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
