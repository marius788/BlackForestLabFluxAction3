"""Unified measurement & evaluation harness for MuJoCo sim-to-real parity (AGY_SWARM_PROMPT §5).

Supports two evaluation modes:
  1. Dataset mode (full §5A-§5E acceptance on decoded AV1 videos):
     uv run --project plugin --with mujoco python cloud/sim_metrics.py \
         --real ../local/V1SchachBauer_clean --sim ../local/V1SchachBauer_sim_... --out simulation_data/05_matched
  2. Fast replay mode (replays selected episodes through MujocoRobot + AV1 codec_roundtrip):
     uv run --project plugin --with mujoco python cloud/sim_metrics.py \
         --real ../local/V1SchachBauer_clean --sim replay --replay-episodes 0 --every 4 \
         --out simulation_data/00_baseline
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ.setdefault("SVT_LOG", "1")

import av
import cv2
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from camera_stats import measure as measure_image_stats, video_path  # noqa: E402

TRAIN_EPISODES = [0, 1, 2, 3, 4, 5]
HOLDOUT_EPISODES = [6, 7, 8]
FILES = "abcdefgh"
HEIGHT, WIDTH = 480, 640


def _criterion(value: Any, target: Any, tolerance: Any, passed: bool | None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "value": value,
        "target": target,
        "tolerance": tolerance,
        "pass": None if passed is None else bool(passed),
    }
    if extra:
        out.update(extra)
    return out


def _round_nested(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), ndigits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _round_nested(obj.tolist(), ndigits)
    if isinstance(obj, list):
        return [_round_nested(v, ndigits) for v in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, ndigits) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Video I/O & AV1 roundtrip with bitrate measurement
# ---------------------------------------------------------------------------


def codec_roundtrip_with_bitrate(
    frames: list[np.ndarray], fps: int = 30, crf: int = 30
) -> tuple[list[np.ndarray], float]:
    """Encode+decode with LeRobot's AV1 parameters (libsvtav1, crf 30, preset 12, g 2, lp=1)
    and return (decoded_rgb_frames, bitrate_mbps)."""
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as out:
        stream = out.add_stream("libsvtav1", rate=fps)
        stream.width, stream.height, stream.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        stream.time_base = Fraction(1, fps)
        stream.options = {"crf": str(crf), "preset": "12", "g": "2", "svtav1-params": "lp=1"}
        for i, img in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = i
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    nbytes = buf.tell()
    duration_s = max(len(frames) / float(fps), 1e-6)
    bitrate_mbps = float(nbytes * 8.0 / duration_s / 1e6)
    buf.seek(0)
    with av.open(buf) as inp:
        decoded = [f.to_ndarray(format="rgb24") for f in inp.decode(inp.streams.video[0])]
    return decoded, bitrate_mbps


def decode_episode_frames(
    root: Path, ep_row: pd.Series, camera: str, picks: list[int] | None = None
) -> list[np.ndarray]:
    path, start, end = video_path(root, ep_row, camera)
    length = max(0, end - start)
    if picks is None:
        want = {start + i: i for i in range(length)}
        order = list(range(length))
    else:
        order = [i for i in picks if 0 <= i < length]
        want = {start + i: i for i in order}
    if not want:
        return []
    last = max(want)
    got: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        for n, frame in enumerate(container.decode(container.streams.video[0])):
            if n in want:
                got[want[n]] = frame.to_ndarray(format="rgb24")
            if n >= last:
                break
    return [got[i] for i in order if i in got]


def measure_mp4_bitrate_mbps(root: Path, ep_rows: pd.DataFrame, camera: str) -> float:
    """Measure AV1 bitrate (Mbit/s) for the selected episodes from MP4 packet sizes."""
    total_bytes = 0
    total_dur = 0.0
    by_file: dict[Path, list[tuple[float, float]]] = {}
    key = f"videos/observation.images.{camera}"
    for _, ep in ep_rows.iterrows():
        p, _, _ = video_path(root, ep, camera)
        t0 = float(ep[f"{key}/from_timestamp"])
        t1 = float(ep[f"{key}/to_timestamp"])
        by_file.setdefault(p, []).append((t0, t1))
    for p, intervals in by_file.items():
        if not p.is_file():
            continue
        with av.open(str(p)) as c:
            s = c.streams.video[0]
            tb = float(s.time_base)
            for pkt in c.demux(s):
                if pkt.dts is None or pkt.size <= 0:
                    continue
                t = (pkt.pts if pkt.pts is not None else pkt.dts) * tb
                for t0, t1 in intervals:
                    if t0 - 1e-4 <= t < t1 + 1e-4:
                        total_bytes += int(pkt.size)
                        break
        for t0, t1 in intervals:
            total_dur += max(0.0, t1 - t0)
    if total_dur <= 1e-6:
        return 0.0
    return float(total_bytes * 8.0 / total_dur / 1e6)


# ---------------------------------------------------------------------------
# §5A Format checks
# ---------------------------------------------------------------------------


def inspect_video_stream(mp4_path: Path) -> dict[str, Any]:
    with av.open(str(mp4_path)) as c:
        s = c.streams.video[0]
        cc = s.codec_context
        kf_idx: list[int] = []
        n_pkts = 0
        for pkt in c.demux(s):
            if pkt.dts is None:
                continue
            if pkt.is_keyframe:
                kf_idx.append(n_pkts)
            n_pkts += 1
            if n_pkts >= 40:
                break
        diffs = [kf_idx[i + 1] - kf_idx[i] for i in range(len(kf_idx) - 1)]
        g_val = int(round(float(np.median(diffs)))) if diffs else 0
        g_const = bool(diffs) and all(d == 2 for d in diffs)
        avg_fps = float(s.average_rate) if s.average_rate else 0.0
        base_fps = float(s.base_rate) if s.base_rate else 0.0
        return {
            "codec": cc.name,
            "is_av1": cc.name in ("av1", "libdav1d", "libaom-av1", "libsvtav1"),
            "profile": cc.profile,
            "width": int(s.width),
            "height": int(s.height),
            "pix_fmt": s.pix_fmt,
            "average_rate": round(avg_fps, 3),
            "base_rate": round(base_fps, 3),
            "time_base": str(s.time_base),
            "g_median": g_val,
            "g_all_2": g_const,
            "color_range": int(cc.color_range),
            "colorspace": int(cc.colorspace),
            "color_primaries": int(cc.color_primaries),
            "color_trc": int(cc.color_trc),
        }


def check_format_5a(real_root: Path, sim_root: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. meta/info.json parity
    real_info = json.loads((real_root / "meta/info.json").read_text(encoding="utf-8"))
    sim_info_path = sim_root / "meta/info.json"
    if not sim_info_path.is_file():
        results["info_json_parity"] = _criterion("missing", "exact_match", "exact", False)
    else:
        sim_info = json.loads(sim_info_path.read_text(encoding="utf-8"))
        ignore_keys = {"total_episodes", "total_frames", "splits"}
        diffs = []
        for k in sorted(set(real_info.keys()) | set(sim_info.keys())):
            if k in ignore_keys:
                continue
            if real_info.get(k) != sim_info.get(k):
                diffs.append(k)
        results["info_json_parity"] = _criterion(
            diffs, [], "exact except total_episodes/total_frames/splits", len(diffs) == 0
        )

    # 2. PyAV stream properties
    for cam in ("scene", "wrist"):
        mp4 = sim_root / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        if not mp4.is_file():
            results[f"stream_properties_{cam}"] = _criterion("missing", "av1 Main 640x480 yuv420p 30fps g=2", "exact", False)
            continue
        props = inspect_video_stream(mp4)
        ok = (
            props["is_av1"]
            and props["profile"] == "Main"
            and props["width"] == 640
            and props["height"] == 480
            and props["pix_fmt"] == "yuv420p"
            and abs(props["average_rate"] - 30.0) < 0.05
            and props["g_all_2"]
            and props["color_range"] == 1
            and props["colorspace"] == 2
            and props["color_primaries"] == 2
            and props["color_trc"] == 2
            and props["time_base"] == "1/90000"
        )
        results[f"stream_properties_{cam}"] = _criterion(
            props,
            {
                "is_av1": True,
                "profile": "Main",
                "width": 640,
                "height": 480,
                "pix_fmt": "yuv420p",
                "average_rate": 30.0,
                "g_all_2": True,
                "color_range": 1,
                "colorspace": 2,
                "color_primaries": 2,
                "color_trc": 2,
                "time_base": "1/90000",
            },
            "exact",
            ok,
        )

    # 3. tools/check_f3a_dataset.py
    checker = REPO_DIR / "tools/check_f3a_dataset.py"
    proc = subprocess.run(
        [sys.executable, str(checker), str(sim_root)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    ok_f3a = proc.returncode == 0 and "OK" in proc.stdout
    results["check_f3a_dataset"] = _criterion(
        proc.returncode, 0, "exit_code==0 and OK", ok_f3a, stdout_tail=proc.stdout.strip().splitlines()[-3:]
    )

    # 4. LeRobotDataset batch keys/shapes/dtypes parity
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds_real = LeRobotDataset(repo_id="local/V1SchachBauer_clean", root=real_root)
        ds_sim = LeRobotDataset(repo_id="local/sim_eval", root=sim_root)
        b_real = ds_real[0]
        b_sim = ds_sim[0]
        diffs = []
        if set(b_real.keys()) != set(b_sim.keys()):
            diffs.append(f"keys: real={sorted(b_real.keys())} vs sim={sorted(b_sim.keys())}")
        for k in sorted(set(b_real.keys()) & set(b_sim.keys())):
            vr, vs = b_real[k], b_sim[k]
            if hasattr(vr, "shape") and hasattr(vs, "shape"):
                if tuple(vr.shape) != tuple(vs.shape):
                    diffs.append(f"{k}.shape: {tuple(vr.shape)} vs {tuple(vs.shape)}")
                if str(vr.dtype) != str(vs.dtype):
                    diffs.append(f"{k}.dtype: {vr.dtype} vs {vs.dtype}")
            elif type(vr) is not type(vs):
                diffs.append(f"{k}.type: {type(vr).__name__} vs {type(vs).__name__}")
        results["lerobot_batch_parity"] = _criterion(diffs, [], "exact keys/shapes/dtypes", len(diffs) == 0)
    except Exception as exc:
        results["lerobot_batch_parity"] = _criterion(f"error: {exc}", [], "exact keys/shapes/dtypes", False)

    return results


# ---------------------------------------------------------------------------
# §5B Arm Silhouette Segmentation & IoU
# ---------------------------------------------------------------------------


def segment_arm_scene(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Segment the black NexArm + gripper in the fixed scene camera.

    Uses multi-frame static-background bright reference (85th percentile gray) to isolate
    the moving dark-metal arm over the chessboard, combined with the static arm-base/entry
    region on the left side (x < 250, y < 370), excluding static dark chessboard squares
    and black chess pieces on the right.
    """
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]).astype(np.float32)
    if len(frames) >= 5:
        bg_hi = np.percentile(grays, 85, axis=0)
    else:
        bg_hi = np.max(grays, axis=0)

    h, w = frames[0].shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    left_arm_zone = (xx < 255) & (yy < 375)
    # Board interior static exclusion: right of x=240, y in [75, 420]
    right_board_zone = (xx >= 245) & (yy >= 65) & (yy <= 430)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    masks: list[np.ndarray] = []
    for f, g in zip(frames, grays, strict=True):
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        sat, val = hsv[..., 1], hsv[..., 2]

        # Moving dark arm pixels (darker than static bright background)
        moving_dark = (bg_hi - g > 20.0) & (val < 105) & (sat < 130)
        # Static dark-metal arm base / upper arm entering from left side
        static_left_dark = left_arm_zone & (val < 72) & (sat < 110)

        raw = moving_dark | static_left_dark
        # Exclude static dark board squares / black pieces on the right unless moving
        raw = raw & (~(right_board_zone & (~moving_dark)))

        m = raw.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)

        # Keep connected components that belong to the arm (touch left zone or have moving pixels)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        clean = np.zeros((h, w), dtype=bool)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 150:
                continue
            comp = labels == lbl
            if (comp & left_arm_zone).any() or (comp & moving_dark).sum() >= max(40, int(0.15 * area)):
                clean |= comp
        masks.append(clean)
    return masks


def segment_arm_wrist(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Segment the black gripper jaws + servo housing in the wrist camera.

    Uses RGB chroma (max - min) instead of HSV saturation (which explodes at V ~ 0)
    so pitch-black pixels with minor sensor noise stay intact and lit matte-black jaws
    under overhead lighting are retained. Morphological opening precedes connected-component
    filtering to prevent bleeding into dark chessboard squares, followed by closing to fill
    internal servo markings.
    """
    h, w = frames[0].shape[:2]
    y_start = 265
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    masks: list[np.ndarray] = []
    for f in frames:
        roi = f[y_start:, :]
        mx = roi.max(axis=-1)
        mn = roi.min(axis=-1)
        chroma = mx - mn

        cand = np.zeros((h, w), dtype=np.uint8)
        cand[y_start:, :] = ((mx < 68) & (chroma < 30)).astype(np.uint8) * 255
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k_open)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        clean = np.zeros((h, w), dtype=np.uint8)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 800:
                continue
            y_bottom = int(stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT])
            if y_bottom >= h - 12:
                clean[labels == lbl] = 255
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)
        masks.append(clean > 0)
    return masks


def compute_mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    union = int(np.logical_or(m1, m2).sum())
    if union == 0:
        return 1.0
    return float(inter / union)


# ---------------------------------------------------------------------------
# §5B Board Corner Detection & 3D->2D Fisheye Reprojection Error
# ---------------------------------------------------------------------------


def detect_board_inner_corners_7x3(img_rgb: np.ndarray, camera: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Detect the unobstructed 7x3 inner chessboard corners (files b..g x 3 rank lines)
    and return (uv_pts [21, 2], grid_fr [21, 2] where f in 1..7, r in 1..7)."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    x_off, y_off = 0, 0
    roi = gray
    if camera == "scene":
        # Crop to the unobstructed middle ranks (3..6) to avoid pieces on ranks 1-2 & 7-8
        x_off, y_off = 305, 65
        roi = gray[y_off:430, x_off:530]

    def _valid_spacing(c: np.ndarray) -> bool:
        p = c.reshape(3, 7, 2)
        if camera == "wrist":
            if abs(float(np.mean(p[-1, :, 1] - p[0, :, 1]))) < abs(float(np.mean(p[-1, :, 0] - p[0, :, 0]))):
                return False
            d01 = abs(float(np.mean(p[1, :, 1] - p[0, :, 1])))
            d12 = abs(float(np.mean(p[2, :, 1] - p[1, :, 1])))
            if d01 < 8.0 or d12 < 8.0:
                return False
            ratio = d01 / d12
            return 0.55 <= ratio <= 1.8
        return True

    ok, corners = cv2.findChessboardCornersSB(roi, (7, 3))
    fallback_corners = corners if (ok and corners is not None) else None
    if not ok or corners is None or not _valid_spacing(corners):
        ok, corners = cv2.findChessboardCornersSB(roi, (7, 3), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if fallback_corners is None and ok and corners is not None:
            fallback_corners = corners
    if (not ok or corners is None or not _valid_spacing(corners)) and camera == "wrist":
        ok, corners = cv2.findChessboardCornersSB(roi, (7, 3), flags=cv2.CALIB_CB_EXHAUSTIVE)
        if fallback_corners is None and ok and corners is not None:
            fallback_corners = corners
    if (not ok or corners is None) and camera == "scene":
        x_off, y_off = 0, 0
        ok, corners = cv2.findChessboardCornersSB(gray, (7, 3), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if fallback_corners is None and ok and corners is not None:
            fallback_corners = corners
    if not ok or corners is None or not _valid_spacing(corners):
        if fallback_corners is None:
            return None, None
        corners = fallback_corners
    pts = corners.reshape(3, 7, 2) + np.array([[[float(x_off), float(y_off)]]], dtype=np.float32)

    if camera == "scene":
        # In scene image: rank increases to the RIGHT (+u), file a->h increases DOWN (+v)
        if abs(np.mean(pts[-1, :, 0] - pts[0, :, 0])) < abs(np.mean(pts[-1, :, 1] - pts[0, :, 1])):
            pts = np.transpose(pts, (1, 0, 2))
        if np.mean(pts[-1, :, 0] - pts[0, :, 0]) < 0:
            pts = pts[::-1, :, :]
        if np.mean(pts[:, -1, 1] - pts[:, 0, 1]) < 0:
            pts = pts[:, ::-1, :]

        # Determine starting rank line r0 via square polarity (a1 is dark -> (f+r)%2 == 1 is light)
        c00 = pts[0, 0]
        du = (pts[1, 0] - pts[0, 0]) * 0.4
        dv = (pts[0, 1] - pts[0, 0]) * 0.4
        p_left = np.clip((c00 - du - dv).astype(int), [0, 0], [WIDTH - 1, HEIGHT - 1])
        p_right = np.clip((c00 + du - dv).astype(int), [0, 0], [WIDTH - 1, HEIGHT - 1])
        v_left = float(gray[p_left[1], p_left[0]])
        v_right = float(gray[p_right[1], p_right[0]])
        if v_left < v_right:
            r0 = 3
        else:
            r0 = 4 if float(np.mean(pts[1, :, 0])) > 410 else 2
    else:
        # In wrist image: file a->h increases RIGHT (+u), rank increases UP (-v)
        if abs(np.mean(pts[-1, :, 1] - pts[0, :, 1])) < abs(np.mean(pts[-1, :, 0] - pts[0, :, 0])):
            # Detected 7 corners vertically and 3 horizontally (not 7 files x 3 ranks)
            return None, None
        # Axis 0 should be rank increasing UP (-v)
        if np.mean(pts[-1, :, 1] - pts[0, :, 1]) > 0:
            pts = pts[::-1, :, :]
        # Axis 1 should be file a->h increasing RIGHT (+u)
        if np.mean(pts[:, -1, 0] - pts[:, 0, 0]) < 0:
            pts = pts[:, ::-1, :]

        # Determine r0 parity robustly using the higher-contrast interior row (ri=0 vs ri=1),
        # making parity immune both to chess pieces on one edge row and to a skipped fold-seam row.
        # Interior square (ri, fi) has board index (f_sq=fi+1, r_sq=r0+ri); a1=(0,0) is dark,
        # so (f_sq + r_sq) % 2 == 1 is LIGHT. Thus if (ri+fi)%2 == 0 squares are lighter than
        # (ri+fi)%2 == 1 squares, (1 + r0) % 2 == 1 -> r0 is EVEN (2 or 4); else ODD (1, 3, 5).
        best_contrast = -1.0
        r0_even: bool | None = None
        for ri in range(2):
            ev_r, od_r = [], []
            for fi in range(6):
                center = 0.25 * (pts[ri, fi] + pts[ri, fi + 1] + pts[ri + 1, fi] + pts[ri + 1, fi + 1])
                cx_i, cy_i = int(round(float(center[0]))), int(round(float(center[1])))
                if 2 <= cx_i < WIDTH - 2 and 2 <= cy_i < HEIGHT - 2:
                    val = float(np.median(gray[cy_i - 2 : cy_i + 3, cx_i - 2 : cx_i + 3]))
                    if (ri + fi) % 2 == 0:
                        ev_r.append(val)
                    else:
                        od_r.append(val)
            if ev_r and od_r:
                m_ev, m_od = float(np.median(ev_r)), float(np.median(od_r))
                contrast = abs(m_ev - m_od)
                if contrast > best_contrast:
                    best_contrast = contrast
                    r0_even = m_ev > m_od
        if r0_even is None:
            return None, None
        y_row0 = float(np.mean(pts[0, :, 1]))
        if r0_even:
            r0 = 2 if y_row0 > 130.0 else 4
        else:
            r0 = 1 if y_row0 > 170.0 else 3

    uv = pts.reshape(-1, 2).astype(np.float64)
    grid_fr = np.array([[float(fi + 1), float(r0 + ri)] for ri in range(3) for fi in range(7)], dtype=np.float64)
    return uv, grid_fr


def board_grid_to_world(grid_fr: np.ndarray, board_cfg: dict) -> np.ndarray:
    """Convert board grid coordinates (file_f in [0,8], rank_r in [0,8]) to 3D MuJoCo world XYZ."""
    cx, cy = float(board_cfg["center_xy"][0]), float(board_cfg["center_xy"][1])
    z = float(board_cfg["surface_z"])
    sq = float(board_cfg["square_size"])
    # From _align_real_chessboard: square (f_idx, r_idx) center is at (cx + (3.5 - f_idx)*sq, cy + (3.5 - r_idx)*sq)
    # Corner at (file_f, rank_r) is at (cx + (4.0 - file_f)*sq, cy + (4.0 - rank_r)*sq, z)
    wx = cx + (4.0 - grid_fr[:, 0]) * sq
    wy = cy + (4.0 - grid_fr[:, 1]) * sq
    wz = np.full_like(wx, z)
    return np.stack([wx, wy, wz], axis=1)


def project_world_to_fisheye(
    pts_world: np.ndarray, cam_pos: np.ndarray, cam_xmat: np.ndarray, cam_params: dict
) -> np.ndarray:
    """Project 3D world points into 2D 640x480 fisheye pixels matching CameraModel."""
    hfov = math.radians(float(cam_params.get("fisheye_hfov_deg", 115.0)))
    k1 = float(cam_params.get("distortion_k1", 0.0))
    cx, cy = cam_params.get("principal_point", [WIDTH / 2.0, HEIGHT / 2.0])
    th_half = hfov / 2.0
    f_fish = (WIDTH / 2.0) / (th_half * (1.0 + k1 * th_half**2))

    # MuJoCo camera frame: columns of cam_xmat are [right (+x), up (+y), back (+z)]
    R = cam_xmat.reshape(3, 3)
    p_cam = (pts_world - cam_pos[None, :]) @ R  # (N, 3)
    x_c = p_cam[:, 0]
    y_c = -p_cam[:, 1]  # image +y is down
    z_c = -p_cam[:, 2]  # forward depth

    r_xy = np.hypot(x_c, y_c)
    theta = np.arctan2(r_xy, np.maximum(z_c, 1e-6))
    r_px = f_fish * theta * (1.0 + k1 * theta**2)
    scale = np.where(r_xy > 1e-8, r_px / np.maximum(r_xy, 1e-8), 0.0)
    u = float(cx) + x_c * scale - 0.5
    v = float(cy) + y_c * scale - 0.5
    return np.stack([u, v], axis=1)


def compute_board_reprojection(
    real_frame0: np.ndarray,
    camera: str,
    cam_pos: np.ndarray,
    cam_xmat: np.ndarray,
    cfg: dict,
) -> dict[str, Any]:
    uv_det, grid_fr = detect_board_inner_corners_7x3(real_frame0, camera)
    if uv_det is None or grid_fr is None:
        return {"detected": False, "median_px": None, "mean_px": None, "uv_det": None, "uv_proj": None}

    if camera == "wrist":
        # A 7x3 subgrid of an 8x8 chessboard is shift-invariant every 2 ranks.
        # Disambiguate among the 2-3 parity-consistent integer starting ranks r0 in {1..5}
        # against the 3D board projection (preserving exact parity from square brightness).
        parity = int(round(float(grid_fr[:, 1].min()))) % 2
        best_errs: np.ndarray | None = None
        best_uv_proj: np.ndarray | None = None
        best_med = float("inf")
        for r0 in range(1, 6):
            if r0 % 2 != parity:
                continue
            cand_fr = np.array([[float(fi + 1), float(r0 + ri)] for ri in range(3) for fi in range(7)], dtype=np.float64)
            pts_3d = board_grid_to_world(cand_fr, cfg["board"])
            cand_proj = project_world_to_fisheye(pts_3d, cam_pos, cam_xmat, cfg[camera])
            cand_errs = np.linalg.norm(cand_proj - uv_det, axis=1)
            cand_med = float(np.median(cand_errs))
            if cand_med < best_med:
                best_med = cand_med
                best_errs = cand_errs
                best_uv_proj = cand_proj
        assert best_errs is not None and best_uv_proj is not None
        errs, uv_proj = best_errs, best_uv_proj
    else:
        pts_3d = board_grid_to_world(grid_fr, cfg["board"])
        uv_proj = project_world_to_fisheye(pts_3d, cam_pos, cam_xmat, cfg[camera])
        errs = np.linalg.norm(uv_proj - uv_det, axis=1)

    return {
        "detected": True,
        "n_corners": int(len(errs)),
        "median_px": float(np.median(errs)),
        "mean_px": float(np.mean(errs)),
        "max_px": float(np.max(errs)),
        "uv_det": uv_det,
        "uv_proj": uv_proj,
    }


# ---------------------------------------------------------------------------
# §5D Lighting & Artifact Metrics
# ---------------------------------------------------------------------------


def white_piece_tint_br(frames: list[np.ndarray]) -> float:
    """Measure 95th-percentile (B - R) on board/piece pixels (val >= 40, excluding warm cardboard).
    Warm lab lighting keeps p95(B - R) <= 5 even on specular highlights; blue skybox/haze
    artifacts on dark squares and cyan speculars on white pieces push p95(B - R) strongly positive."""
    vals = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        # Board/pieces: either neutral bright/mid (sat < 100) OR blue/cyan tinted (hue in [85, 135])
        mask = (val >= 35) & ((sat < 100) | ((hue >= 85) & (hue <= 135)))
        if mask.sum() > 200:
            rgb = f[mask].astype(np.float32)
            vals.append(float(np.percentile(rgb[:, 2] - rgb[:, 0], 95)))
    return float(np.median(vals)) if vals else 0.0


def rect_artifact_score(frames: list[np.ndarray]) -> float:
    """Detect blocky semi-transparent grey/beige rectangle artifacts (e.g. MuJoCo low-res
    shadow-map / stencil artifacts on white squares).

    Measures the excess fraction of sharp axis-aligned (H/V) mid-tone gradient edges inside
    bright-board regions where real squares are smooth. Lower is cleaner (real ~ 0.0-0.015).
    """
    scores = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        # Focus on upper/middle board region (avoid wrist gripper at bottom)
        roi_g = gray[20:300, 40:600]
        roi_s = hsv[20:300, 40:600, 1]
        # Mid-tone neutral patches sitting on light squares (greyish 95..195, low sat)
        mid_neutral = (roi_g >= 95) & (roi_g <= 195) & (roi_s < 55)
        # Check for blocky axis-aligned edges strictly inside mid-tone regions (away from true black/white square borders)
        gx = np.abs(cv2.Sobel(roi_g, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
        gy = np.abs(cv2.Sobel(roi_g, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
        # True black-white square borders have very high gradient (>120); semi-transparent rect edges are moderate (15..110)
        # and strongly axis-aligned (one of gx, gy is dominant while the other is small)
        h_edge = (gy > 15.0) & (gy < 110.0) & (gx < 6.0)
        v_edge = (gx > 15.0) & (gx < 110.0) & (gy < 6.0)
        # Exclude pixels adjacent to dark squares (min gray in 5x5 neighborhood < 55)
        local_min = cv2.erode(roi_g, np.ones((7, 7), np.uint8))
        not_dark_border = local_min > 65
        artifact_px = mid_neutral & not_dark_border & (h_edge | v_edge)
        scores.append(float(artifact_px.mean()))
    return float(np.median(scores)) if scores else 0.0


def estimate_shadow_metrics_on_frame(img_rgb: np.ndarray, sq_m: float = 0.0355) -> dict[str, Any]:
    """Warp chessboard to metric top-down view and measure shadow direction (deg) and penumbra (mm)."""
    uv_det, grid_fr = detect_board_inner_corners_7x3(img_rgb, "scene")
    if uv_det is None or grid_fr is None:
        return {"detected": False, "shadow_angle_deg": None, "penumbra_mm": None, "shadow_contrast": None}
    mm_per_px = 0.5
    sq_px = sq_m * 1000.0 / mm_per_px
    out_w = int(round(8 * sq_px))
    out_h = int(round(8 * sq_px))
    dst_px = np.stack([grid_fr[:, 1] * sq_px, grid_fr[:, 0] * sq_px], axis=1).astype(np.float32)
    H, _ = cv2.findHomography(uv_det.astype(np.float32), dst_px, cv2.RANSAC, 3.0)
    if H is None:
        return {"detected": False, "shadow_angle_deg": None, "penumbra_mm": None, "shadow_contrast": None}
    ortho = cv2.warpPerspective(img_rgb, H, (out_w, out_h))
    gray = cv2.cvtColor(ortho, cv2.COLOR_RGB2GRAY).astype(np.float32)

    vecs = []
    pens = []
    contrasts = []
    for f_i in (1, 3, 5, 7):  # light squares on rank 3 (r=2)
        x0, x1 = int((2 + 0.08) * sq_px), int((2 + 0.92) * sq_px)
        y0, y1 = int((f_i + 0.08) * sq_px), int((f_i + 0.92) * sq_px)
        patch = gray[y0:y1, x0:x1]
        p_hi = float(np.percentile(patch, 90))
        if p_hi < 60:
            continue
        sh_mask = (patch < p_hi * 0.86) & (patch > p_hi * 0.30)
        if sh_mask.sum() > 25:
            ys, xs = np.where(sh_mask)
            dx_mm = (x0 + float(np.mean(xs)) - 1.5 * sq_px) * mm_per_px
            dy_mm = (y0 + float(np.mean(ys)) - (f_i + 0.5) * sq_px) * mm_per_px
            vecs.append((dx_mm, dy_mm))
            contrasts.append(float(np.median(patch[sh_mask]) / max(p_hi, 1.0)))
            prof = np.mean(patch, axis=0)
            lo_v, hi_v = float(np.min(prof)), float(np.max(prof))
            if hi_v - lo_v > 12.0:
                norm_p = (prof - lo_v) / (hi_v - lo_v)
                peak_g = float(np.max(np.abs(np.gradient(norm_p))))
                if peak_g > 1e-4:
                    pens.append((0.8 / peak_g) * mm_per_px)
    if not vecs:
        return {"detected": False, "shadow_angle_deg": None, "penumbra_mm": None, "shadow_contrast": None}
    med_dx = float(np.median([v[0] for v in vecs]))
    med_dy = float(np.median([v[1] for v in vecs]))
    angle_deg = float(math.degrees(math.atan2(med_dy, med_dx)))
    return {
        "detected": True,
        "shadow_angle_deg": round(angle_deg, 2),
        "shadow_vec_ortho_mm": [round(med_dx, 2), round(med_dy, 2)],
        "penumbra_mm": round(float(np.median(pens)), 2) if pens else None,
        "shadow_contrast": round(float(np.median(contrasts)), 3) if contrasts else None,
    }


# ---------------------------------------------------------------------------
# §5C Image Quality Comparison
# ---------------------------------------------------------------------------


def compare_image_quality_5c(
    sim_stats: dict[str, Any], real_stats: dict[str, Any], sim_bitrate: float, real_bitrate: float
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def abs_vec_check(val: list[float], ref: list[float], tol: float) -> dict[str, Any]:
        diff = [abs(a - b) for a, b in zip(val, ref, strict=True)]
        return _criterion(val, ref, f"±{tol}", max(diff) <= tol, max_abs_diff=round(max(diff), 3))

    def rel_vec_check(val: list[float], ref: list[float], tol_frac: float) -> dict[str, Any]:
        rel = [abs(a - b) / max(abs(b), 1e-6) for a, b in zip(val, ref, strict=True)]
        return _criterion(
            val, ref, f"±{int(tol_frac * 100)}%", max(rel) <= tol_frac, max_rel_err=round(max(rel), 4)
        )

    out["mean_rgb"] = abs_vec_check(sim_stats["mean_rgb"], real_stats["mean_rgb"], 3.0)
    for p in ("5", "50", "95"):
        out[f"p{p}_rgb"] = abs_vec_check(
            sim_stats["percentiles_rgb"][p], real_stats["percentiles_rgb"][p], 5.0
        )
    if sim_stats.get("white_ref_rgb") and real_stats.get("white_ref_rgb"):
        out["white_ref_rgb"] = abs_vec_check(sim_stats["white_ref_rgb"], real_stats["white_ref_rgb"], 5.0)
    else:
        out["white_ref_rgb"] = _criterion(
            sim_stats.get("white_ref_rgb"), real_stats.get("white_ref_rgb"), "±5.0", False
        )

    sat_diff = abs(float(sim_stats["saturation_mean"]) - float(real_stats["saturation_mean"]))
    out["saturation_mean"] = _criterion(
        float(sim_stats["saturation_mean"]),
        float(real_stats["saturation_mean"]),
        "±5.0",
        sat_diff <= 5.0,
        abs_diff=round(sat_diff, 3),
    )

    lap_s, lap_r = float(sim_stats["laplacian_var"]), float(real_stats["laplacian_var"])
    lap_rel = abs(lap_s - lap_r) / max(abs(lap_r), 1e-6)
    out["laplacian_var"] = _criterion(lap_s, lap_r, "±15%", lap_rel <= 0.15, rel_err=round(lap_rel, 4))

    out["hf_energy_25_50_75"] = rel_vec_check(
        sim_stats["hf_energy_25_50_75"], real_stats["hf_energy_25_50_75"], 0.15
    )
    out["spatial_noise_rgb"] = rel_vec_check(
        sim_stats["spatial_noise_rgb"], real_stats["spatial_noise_rgb"], 0.15
    )

    if "temporal_noise_rgb" in sim_stats and "temporal_noise_rgb" in real_stats:
        out["temporal_noise_rgb"] = rel_vec_check(
            sim_stats["temporal_noise_rgb"], real_stats["temporal_noise_rgb"], 0.15
        )
    else:
        out["temporal_noise_rgb"] = _criterion(
            sim_stats.get("temporal_noise_rgb"), real_stats.get("temporal_noise_rgb"), "±15%", None
        )

    out["radial_lum"] = abs_vec_check(sim_stats["radial_lum"], real_stats["radial_lum"], 0.05)

    br_rel = abs(sim_bitrate - real_bitrate) / max(abs(real_bitrate), 1e-6)
    out["av1_bitrate_mbps"] = _criterion(
        round(sim_bitrate, 3), round(real_bitrate, 3), "±20%", br_rel <= 0.20, rel_err=round(br_rel, 4)
    )
    return out


def aggregate_image_stats(ep_stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Take element-wise median across episodes for all camera_stats metrics."""
    if len(ep_stats_list) == 1:
        return ep_stats_list[0]
    out: dict[str, Any] = {"resolution": ep_stats_list[0]["resolution"]}
    for key in ("mean_rgb", "white_ref_rgb", "black_ref_rgb", "spatial_noise_rgb", "hf_energy_25_50_75", "radial_lum"):
        vals = [s[key] for s in ep_stats_list if s.get(key) is not None]
        if vals:
            out[key] = np.median(vals, axis=0).round(4).tolist()
    for key in ("saturation_mean", "laplacian_var"):
        vals = [s[key] for s in ep_stats_list if s.get(key) is not None]
        if vals:
            out[key] = round(float(np.median(vals)), 2)
    pcts = {}
    for p in ("1", "5", "25", "50", "75", "95", "99"):
        vals = [s["percentiles_rgb"][p] for s in ep_stats_list if p in s.get("percentiles_rgb", {})]
        if vals:
            pcts[p] = np.median(vals, axis=0).round(1).tolist()
    out["percentiles_rgb"] = pcts
    t_vals = [s["temporal_noise_rgb"] for s in ep_stats_list if s.get("temporal_noise_rgb") is not None]
    if t_vals:
        out["temporal_noise_rgb"] = np.median(t_vals, axis=0).round(3).tolist()
    return out


# ---------------------------------------------------------------------------
# Visual outputs: Contact sheets, Overlay, Side-by-Side H.264 video
# ---------------------------------------------------------------------------


def _put_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2, cv2.LINE_AA)
    return out


def save_contact_sheet(
    real_scene: list[np.ndarray],
    sim_scene: list[np.ndarray],
    real_wrist: list[np.ndarray],
    sim_wrist: list[np.ndarray],
    frame_indices: list[int],
    out_path: Path,
) -> None:
    """Save 5-moment contact sheet (Start, Approach, Grasp, Place, End)."""
    n = len(real_scene)
    if n == 0:
        return
    names = ["Start", "Approach", "Grasp", "Place", "End"]
    picks = np.linspace(0, n - 1, 5).astype(int).tolist()
    rows = []
    for name, idx in zip(names, picks, strict=True):
        f_num = frame_indices[idx]
        r_s = cv2.resize(_put_label(real_scene[idx], f"{name} #{f_num} REAL scene"), (320, 240))
        s_s = cv2.resize(_put_label(sim_scene[idx], f"SIM scene"), (320, 240))
        r_w = cv2.resize(_put_label(real_wrist[idx], f"REAL wrist"), (320, 240))
        s_w = cv2.resize(_put_label(sim_wrist[idx], f"SIM wrist"), (320, 240))
        rows.append(np.hstack([r_s, s_s, r_w, s_w]))
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid[..., ::-1])


def save_diagnostic_overlay(
    real_scene0: np.ndarray,
    real_wrist0: np.ndarray,
    mask_real_s: np.ndarray,
    mask_sim_s: np.ndarray,
    mask_real_w: np.ndarray,
    mask_sim_w: np.ndarray,
    reproj_s: dict[str, Any],
    reproj_w: dict[str, Any],
    out_path: Path,
) -> None:
    """Save diagnostic overlay showing arm masks (real=green, sim=red, overlap=yellow)
    and board corners (detected real=green circles, projected sim=red crosses)."""
    def make_panel(img: np.ndarray, mr: np.ndarray, ms: np.ndarray, reproj: dict, title: str) -> np.ndarray:
        vis = img.copy().astype(np.float32)
        only_r = mr & (~ms)
        only_s = ms & (~mr)
        both = mr & ms
        vis[only_r] = vis[only_r] * 0.55 + np.array([0, 255, 0], np.float32) * 0.45
        vis[only_s] = vis[only_s] * 0.55 + np.array([255, 0, 0], np.float32) * 0.45
        vis[both] = vis[both] * 0.55 + np.array([255, 255, 0], np.float32) * 0.45
        vis_u8 = np.clip(vis, 0, 255).astype(np.uint8)
        if reproj.get("detected"):
            for (ud, vd), (up, vp) in zip(reproj["uv_det"], reproj["uv_proj"], strict=True):
                cv2.circle(vis_u8, (int(round(ud)), int(round(vd))), 4, (0, 255, 0), 2)
                cv2.drawMarker(vis_u8, (int(round(up)), int(round(vp))), (255, 40, 40), cv2.MARKER_CROSS, 9, 2)
                cv2.line(
                    vis_u8, (int(round(ud)), int(round(vd))), (int(round(up)), int(round(vp))), (255, 200, 0), 1
                )
        iou = compute_mask_iou(mr, ms)
        err_str = f"{reproj['median_px']:.1f}px" if reproj.get("median_px") is not None else "n/a"
        return _put_label(vis_u8, f"{title} | IoU={iou:.3f} | Board={err_str}")

    p_s = make_panel(real_scene0, mask_real_s, mask_sim_s, reproj_s, "Scene")
    p_w = make_panel(real_wrist0, mask_real_w, mask_sim_w, reproj_w, "Wrist")
    out = np.hstack([p_s, p_w])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out[..., ::-1])


def save_side_by_side_video(
    real_scene: list[np.ndarray],
    sim_scene: list[np.ndarray],
    real_wrist: list[np.ndarray],
    sim_wrist: list[np.ndarray],
    frame_indices: list[int],
    out_path: Path,
    fps: int = 30,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_path), "w") as out_container:
        stream = out_container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 1280, 960, "yuv420p"
        stream.options = {"crf": "20", "preset": "veryfast"}
        for i in range(len(real_scene)):
            f_num = frame_indices[i]
            grid = np.vstack([
                np.hstack([_put_label(real_scene[i], f"REAL scene #{f_num}"), _put_label(sim_scene[i], "SIM scene")]),
                np.hstack([_put_label(real_wrist[i], "REAL wrist"), _put_label(sim_wrist[i], "SIM wrist")]),
            ])
            for packet in stream.encode(av.VideoFrame.from_ndarray(grid, format="rgb24")):
                out_container.mux(packet)
        for packet in stream.encode():
            out_container.mux(packet)


# ---------------------------------------------------------------------------
# Replay helper for fast iteration mode
# ---------------------------------------------------------------------------


def replay_episode_sim(
    real_root: Path,
    ep_idx: int,
    scene_path: Path,
    camera_cfg_path: Path | None,
    every: int = 1,
    use_state: bool = False,
    raw: bool = False,
    av1_roundtrip: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Replay one real episode in MujocoRobot and return sim frames, camera poses, and bitrates."""
    import mujoco
    from sim import KEYS, MujocoRobot
    from sim_camera import load_config

    data = pd.read_parquet(real_root / "data/chunk-000/file-000.parquet")
    ep_df = data[data["episode_index"] == ep_idx].sort_values("frame_index")
    col = "observation.state" if use_state else "action"
    commands = np.stack(ep_df[col].to_numpy())
    states = np.stack(ep_df["observation.state"].to_numpy())
    length = len(commands)
    picks = list(range(0, length, max(1, every)))
    pick_set = set(picks)

    cfg = load_config(camera_cfg_path)
    robot = MujocoRobot(scene_path, video=None, fps=30, camera_config=False if raw else cfg)
    robot.connect()
    # Deterministic RNG seeds for CameraModel
    if getattr(robot, "cameras", None):
        for i, cam_name in enumerate(("scene", "wrist")):
            if cam_name in robot.cameras:
                robot.cameras[cam_name].rng = np.random.default_rng(seed + i)

    first = robot.to_sim(list(states[0]))
    robot.data.qpos[robot.qpos] = first
    robot.data.qpos[robot.model.joint("left_jaw_slide_joint").qposadr[0]] = first[5]
    robot.data.ctrl[:] = first
    mujoco.mj_forward(robot.model, robot.data)

    # Capture frame 0 camera poses for 3D->2D board reprojection
    cam_poses = {}
    for cam in ("scene", "wrist"):
        cid = robot.model.camera(cam).id
        cam_poses[cam] = (robot.data.cam_xpos[cid].copy(), robot.data.cam_xmat[cid].copy())

    sim_frames: dict[str, list[np.ndarray]] = {"scene": [], "wrist": []}
    static_frames: dict[str, list[np.ndarray]] = {"scene": [], "wrist": []}
    # Render source ONCE at frame 0 and draw 8 independent sensor-noise samples for temporal noise
    for cam in ("scene", "wrist"):
        if getattr(robot, "cameras", None) and cam in robot.cameras and not raw:
            src0 = robot.render_source(cam)
            static_frames[cam] = [robot.cameras[cam](src0) for _ in range(8)]
        else:
            f0 = robot.render(cam)
            static_frames[cam] = [f0.copy() for _ in range(8)]

    print(f"[sim_metrics] replaying ep {ep_idx}: {length} physics steps, rendering {len(picks)} frames...", flush=True)
    for i in range(length):
        if i in pick_set:
            for cam in ("scene", "wrist"):
                sim_frames[cam].append(robot.render(cam))
        robot.send_action(dict(zip(KEYS, commands[i].tolist(), strict=True)))
    robot.disconnect()

    bitrates: dict[str, float] = {}
    if av1_roundtrip and not raw:
        print(f"[sim_metrics] AV1 roundtrip ep {ep_idx} ({len(picks)} frames)...", flush=True)
        for cam in ("scene", "wrist"):
            sim_frames[cam], bitrates[cam] = codec_roundtrip_with_bitrate(sim_frames[cam], fps=30, crf=30)
            static_frames[cam], _ = codec_roundtrip_with_bitrate(static_frames[cam], fps=30, crf=30)
    else:
        bitrates = {"scene": 0.0, "wrist": 0.0}

    return {
        "picks": picks,
        "length": length,
        "sim_frames": sim_frames,
        "static_frames": static_frames,
        "bitrates": bitrates,
        "cam_poses": cam_poses,
        "cfg": cfg,
    }


def get_frame0_camera_poses(
    real_root: Path, ep_idx: int, scene_path: Path, camera_cfg_path: Path | None
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """Compute MuJoCo camera poses at frame 0 of ep_idx without running full episode physics."""
    import mujoco
    from sim import MujocoRobot
    from sim_camera import load_config

    data = pd.read_parquet(real_root / "data/chunk-000/file-000.parquet")
    ep_df = data[data["episode_index"] == ep_idx].sort_values("frame_index")
    state0 = np.stack(ep_df["observation.state"].to_numpy())[0]
    cfg = load_config(camera_cfg_path)
    robot = MujocoRobot(scene_path, video=None, fps=30, camera_config=cfg)
    first = robot.to_sim(list(state0))
    robot.data.qpos[robot.qpos] = first
    robot.data.qpos[robot.model.joint("left_jaw_slide_joint").qposadr[0]] = first[5]
    robot.data.ctrl[:] = first
    mujoco.mj_forward(robot.model, robot.data)
    poses = {}
    for cam in ("scene", "wrist"):
        cid = robot.model.camera(cam).id
        poses[cam] = (robot.data.cam_xpos[cid].copy(), robot.data.cam_xmat[cid].copy())
    return poses, cfg


# ---------------------------------------------------------------------------
# Main Evaluation Orchestrator
# ---------------------------------------------------------------------------


def evaluate_split(
    ep_results: list[dict[str, Any]],
    format_5a: dict[str, Any] | None,
) -> dict[str, Any]:
    """Aggregate per-episode measurements into a §5 split scoreboard."""
    if not ep_results:
        return {"episodes": [], "evaluated": False}

    ep_ids = [r["episode"] for r in ep_results]
    out: dict[str, Any] = {
        "episodes": ep_ids,
        "evaluated": True,
        "5A_format": format_5a,
        "5B_frames_and_geometry": {},
        "5C_image_quality": {},
        "5D_lighting_and_artifacts": {},
    }

    # 5B
    fc_ok = all(r["frame_count_exact"] for r in ep_results)
    ts_max = max(r["timestamp_max_diff"] for r in ep_results)
    out["5B_frames_and_geometry"]["frame_count_exact"] = _criterion(fc_ok, True, "exact", fc_ok)
    out["5B_frames_and_geometry"]["timestamps_exact"] = _criterion(
        round(ts_max, 6), 0.0, "<= 1e-5 s", ts_max <= 1e-5
    )
    for cam, thresh in (("scene", 3.0), ("wrist", 5.0)):
        ious = [v for r in ep_results for v in r["arm_ious"][cam]]
        med_iou = float(np.median(ious)) if ious else 0.0
        out["5B_frames_and_geometry"][f"arm_silhouette_iou_{cam}"] = _criterion(
            round(med_iou, 4), 0.85, ">= 0.85", med_iou >= 0.85, n_frames=len(ious)
        )
        reprojs = [r["board_reproj"][cam]["median_px"] for r in ep_results if r["board_reproj"][cam].get("detected")]
        if reprojs:
            med_rep = float(np.median(reprojs))
            out["5B_frames_and_geometry"][f"board_corner_reproj_err_{cam}_px"] = _criterion(
                round(med_rep, 2), f"<= {thresh}", f"<= {thresh} px", med_rep <= thresh
            )
        else:
            out["5B_frames_and_geometry"][f"board_corner_reproj_err_{cam}_px"] = _criterion(
                None, f"<= {thresh}", f"<= {thresh} px", False
            )

    # 5C
    for cam in ("scene", "wrist"):
        sim_agg = aggregate_image_stats([r["sim_stats"][cam] for r in ep_results])
        real_agg = aggregate_image_stats([r["real_stats"][cam] for r in ep_results])
        sim_br = float(np.median([r["sim_bitrate"][cam] for r in ep_results]))
        real_br = float(np.median([r["real_bitrate"][cam] for r in ep_results]))
        out["5C_image_quality"][cam] = compare_image_quality_5c(sim_agg, real_agg, sim_br, real_br)

    # 5D
    for cam in ("scene", "wrist"):
        s_br = float(np.median([r["white_br_sim"][cam] for r in ep_results]))
        r_br = float(np.median([r["white_br_real"][cam] for r in ep_results]))
        excess = s_br - r_br
        out["5D_lighting_and_artifacts"][f"white_piece_br_tint_{cam}"] = _criterion(
            round(s_br, 2),
            round(r_br, 2),
            "abs(sim-real) <= 10 and sim <= 5",
            abs(excess) <= 10.0 and s_br <= 5.0,
            excess_br=round(excess, 2),
        )
        s_rect = float(np.median([r["rect_artifact_sim"][cam] for r in ep_results]))
        r_rect = float(np.median([r["rect_artifact_real"][cam] for r in ep_results]))
        out["5D_lighting_and_artifacts"][f"rect_artifact_score_{cam}"] = _criterion(
            round(s_rect, 5),
            round(r_rect, 5),
            "<= max(real*2.5, 0.015)",
            s_rect <= max(r_rect * 2.5, 0.015),
        )

    # Shadow direction & softness (scene)
    s_ang = [r["shadow_sim"]["shadow_angle_deg"] for r in ep_results if r["shadow_sim"].get("detected")]
    r_ang = [r["shadow_real"]["shadow_angle_deg"] for r in ep_results if r["shadow_real"].get("detected")]
    if s_ang and r_ang:
        sa, ra = float(np.median(s_ang)), float(np.median(r_ang))
        diff_deg = abs(((sa - ra + 180.0) % 360.0) - 180.0)
        out["5D_lighting_and_artifacts"]["shadow_direction_deg"] = _criterion(
            round(sa, 2), round(ra, 2), "±25 deg", diff_deg <= 25.0, abs_diff_deg=round(diff_deg, 2)
        )
    else:
        out["5D_lighting_and_artifacts"]["shadow_direction_deg"] = _criterion(
            float(np.median(s_ang)) if s_ang else None,
            float(np.median(r_ang)) if r_ang else None,
            "±25 deg",
            False,
        )

    s_pen = [r["shadow_sim"]["penumbra_mm"] for r in ep_results if r["shadow_sim"].get("penumbra_mm") is not None]
    r_pen = [r["shadow_real"]["penumbra_mm"] for r in ep_results if r["shadow_real"].get("penumbra_mm") is not None]
    if s_pen and r_pen:
        sp, rp = float(np.median(s_pen)), float(np.median(r_pen))
        rel_p = abs(sp - rp) / max(rp, 1e-6)
        out["5D_lighting_and_artifacts"]["shadow_penumbra_mm"] = _criterion(
            round(sp, 2), round(rp, 2), "±40%", rel_p <= 0.40, rel_err=round(rel_p, 3)
        )
    else:
        out["5D_lighting_and_artifacts"]["shadow_penumbra_mm"] = _criterion(
            float(np.median(s_pen)) if s_pen else None,
            float(np.median(r_pen)) if r_pen else None,
            "±40%",
            False,
        )

    # Summary pass counts
    pass_count = 0
    fail_count = 0
    skip_count = 0

    def _count(node: Any) -> None:
        nonlocal pass_count, fail_count, skip_count
        if isinstance(node, dict):
            if "pass" in node and "value" in node:
                if node["pass"] is True:
                    pass_count += 1
                elif node["pass"] is False:
                    fail_count += 1
                else:
                    skip_count += 1
            else:
                for v in node.values():
                    _count(v)

    for sec in ("5A_format", "5B_frames_and_geometry", "5C_image_quality", "5D_lighting_and_artifacts"):
        _count(out[sec])
    out["summary"] = {
        "passed": pass_count,
        "failed": fail_count,
        "skipped": skip_count,
        "all_passed": fail_count == 0 and pass_count > 0,
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--real", type=Path, required=True, help="Path to real reference dataset (read-only)")
    parser.add_argument(
        "--sim",
        type=str,
        default="replay",
        help="Path to sim LeRobot dataset OR 'replay' for fast MujocoRobot replay mode",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for scoreboard, contact sheet & video")
    parser.add_argument("--scene", type=Path, default=REPO_DIR.parent / "Schach/chess_scene.xml")
    parser.add_argument("--camera-config", type=Path, default=REPO_DIR / "config/sim_camera.json")
    parser.add_argument(
        "--replay-episodes",
        type=int,
        nargs="+",
        default=None,
        help="Episodes to evaluate in replay mode (default: [0]) or subset in dataset mode",
    )
    parser.add_argument("--every", type=int, default=1, help="Subsample every N-th frame for fast iteration")
    parser.add_argument("--use-state", action="store_true", help="Replay observation.state instead of action")
    parser.add_argument("--raw", action="store_true", help="Disable CameraModel / AV1 in replay mode")
    parser.add_argument("--no-av1", action="store_true", help="Skip AV1 codec_roundtrip in replay mode")
    parser.add_argument("--no-video", action="store_true", help="Skip H.264 side-by-side video generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    real_meta = pd.read_parquet(args.real / "meta/episodes/chunk-000/file-000.parquet")
    real_data = pd.read_parquet(args.real / "data/chunk-000/file-000.parquet")

    is_replay = args.sim.lower() == "replay"
    sim_root = None if is_replay else Path(args.sim)
    format_5a = None

    if is_replay:
        episodes = args.replay_episodes if args.replay_episodes is not None else [0]
    else:
        assert sim_root is not None
        format_5a = check_format_5a(args.real, sim_root)
        sim_meta = pd.read_parquet(sim_root / "meta/episodes/chunk-000/file-000.parquet")
        sim_data = pd.read_parquet(sim_root / "data/chunk-000/file-000.parquet")
        avail = sorted(int(e) for e in sim_meta["episode_index"].tolist())
        episodes = [e for e in (args.replay_episodes or avail) if e in avail]

    args.out.mkdir(parents=True, exist_ok=True)
    ep_results: list[dict[str, Any]] = []

    for idx_in_run, ep_idx in enumerate(episodes):
        real_ep_row = real_meta[real_meta["episode_index"] == ep_idx].iloc[0]
        real_ep_df = real_data[real_data["episode_index"] == ep_idx].sort_values("frame_index")
        real_len = len(real_ep_df)
        real_ts = real_ep_df["timestamp"].to_numpy(dtype=np.float64)

        if is_replay:
            rep = replay_episode_sim(
                args.real,
                ep_idx,
                args.scene,
                args.camera_config,
                every=args.every,
                use_state=args.use_state,
                raw=args.raw,
                av1_roundtrip=not args.no_av1,
                seed=args.seed,
            )
            picks = rep["picks"]
            sim_frames = rep["sim_frames"]
            sim_static = rep["static_frames"]
            sim_bitrate = rep["bitrates"]
            cam_poses = rep["cam_poses"]
            cfg = rep["cfg"]
            fc_exact = rep["length"] == real_len
            ts_max_diff = 0.0
        else:
            assert sim_root is not None
            sim_ep_row = sim_meta[sim_meta["episode_index"] == ep_idx].iloc[0]
            sim_ep_df = sim_data[sim_data["episode_index"] == ep_idx].sort_values("frame_index")
            sim_len = len(sim_ep_df)
            fc_exact = sim_len == real_len
            sim_ts = sim_ep_df["timestamp"].to_numpy(dtype=np.float64)
            n_cmp = min(len(real_ts), len(sim_ts))
            ts_max_diff = float(np.max(np.abs(real_ts[:n_cmp] - sim_ts[:n_cmp]))) if n_cmp > 0 else 999.0
            picks = list(range(0, n_cmp, max(1, args.every)))
            sim_frames = {
                cam: decode_episode_frames(sim_root, sim_ep_row, cam, picks) for cam in ("scene", "wrist")
            }
            sim_static = {
                cam: decode_episode_frames(sim_root, sim_ep_row, cam, list(range(min(8, sim_len))))
                for cam in ("scene", "wrist")
            }
            sim_bitrate = {
                cam: measure_mp4_bitrate_mbps(sim_root, sim_meta[sim_meta["episode_index"] == ep_idx], cam)
                for cam in ("scene", "wrist")
            }
            cam_poses, cfg = get_frame0_camera_poses(args.real, ep_idx, args.scene, args.camera_config)

        real_frames = {
            cam: decode_episode_frames(args.real, real_ep_row, cam, picks) for cam in ("scene", "wrist")
        }
        real_static = {
            cam: decode_episode_frames(args.real, real_ep_row, cam, list(range(min(8, real_len))))
            for cam in ("scene", "wrist")
        }
        real_bitrate = {
            cam: measure_mp4_bitrate_mbps(args.real, real_meta[real_meta["episode_index"] == ep_idx], cam)
            for cam in ("scene", "wrist")
        }

        # Trim to common length
        for cam in ("scene", "wrist"):
            n_c = min(len(real_frames[cam]), len(sim_frames[cam]))
            real_frames[cam] = real_frames[cam][:n_c]
            sim_frames[cam] = sim_frames[cam][:n_c]
        picks = picks[: min(len(real_frames["scene"]), len(real_frames["wrist"]))]

        # §5B Arm Silhouette IoU
        masks_real_s = segment_arm_scene(real_frames["scene"])
        masks_sim_s = segment_arm_scene(sim_frames["scene"])
        masks_real_w = segment_arm_wrist(real_frames["wrist"])
        masks_sim_w = segment_arm_wrist(sim_frames["wrist"])
        arm_ious = {
            "scene": [compute_mask_iou(a, b) for a, b in zip(masks_real_s, masks_sim_s, strict=True)],
            "wrist": [compute_mask_iou(a, b) for a, b in zip(masks_real_w, masks_sim_w, strict=True)],
        }

        # §5B Board Corner Reprojection Error
        board_reproj = {}
        for cam in ("scene", "wrist"):
            cpos, cxmat = cam_poses[cam]
            board_reproj[cam] = compute_board_reprojection(real_frames[cam][0], cam, cpos, cxmat, cfg)

        # §5C Image Quality (sample up to 12 evenly spaced frames per episode for fast, representative stats)
        stat_idx = np.linspace(0, len(picks) - 1, min(12, len(picks))).astype(int).tolist()
        sim_stats = {}
        real_stats = {}
        for cam in ("scene", "wrist"):
            st_r = real_static[cam] if len(real_static[cam]) >= 4 else None
            st_s = sim_static[cam] if len(sim_static[cam]) >= 4 else None
            # Only pass static if stationary
            if st_r is not None and np.abs(np.diff(np.stack(st_r).astype(np.float32), axis=0)).mean() >= 3.5:
                st_r = None
            if st_s is not None and np.abs(np.diff(np.stack(st_s).astype(np.float32), axis=0)).mean() >= 3.5:
                st_s = None
            real_stats[cam] = measure_image_stats([real_frames[cam][i] for i in stat_idx], static=st_r)
            sim_stats[cam] = measure_image_stats([sim_frames[cam][i] for i in stat_idx], static=st_s)

        # §5D Lighting & Artifacts
        white_br_sim = {cam: white_piece_tint_br([sim_frames[cam][i] for i in stat_idx]) for cam in ("scene", "wrist")}
        white_br_real = {cam: white_piece_tint_br([real_frames[cam][i] for i in stat_idx]) for cam in ("scene", "wrist")}
        rect_sim = {cam: rect_artifact_score([sim_frames[cam][i] for i in stat_idx]) for cam in ("scene", "wrist")}
        rect_real = {cam: rect_artifact_score([real_frames[cam][i] for i in stat_idx]) for cam in ("scene", "wrist")}
        sq_m = float(cfg.get("board", {}).get("square_size", 0.0355))
        shadow_sim = estimate_shadow_metrics_on_frame(sim_frames["scene"][0], sq_m=sq_m)
        shadow_real = estimate_shadow_metrics_on_frame(real_frames["scene"][0], sq_m=sq_m)

        ep_results.append({
            "episode": ep_idx,
            "frame_count_exact": fc_exact,
            "timestamp_max_diff": ts_max_diff,
            "arm_ious": arm_ious,
            "board_reproj": {
                cam: {k: v for k, v in board_reproj[cam].items() if k not in ("uv_det", "uv_proj")}
                for cam in ("scene", "wrist")
            },
            "sim_stats": sim_stats,
            "real_stats": real_stats,
            "sim_bitrate": sim_bitrate,
            "real_bitrate": real_bitrate,
            "white_br_sim": white_br_sim,
            "white_br_real": white_br_real,
            "rect_artifact_sim": rect_sim,
            "rect_artifact_real": rect_real,
            "shadow_sim": shadow_sim,
            "shadow_real": shadow_real,
        })

        # Save visuals for the first evaluated episode
        if idx_in_run == 0:
            save_contact_sheet(
                real_frames["scene"],
                sim_frames["scene"],
                real_frames["wrist"],
                sim_frames["wrist"],
                picks,
                args.out / f"episode_{ep_idx:03d}_contact_sheet.png",
            )
            save_diagnostic_overlay(
                real_frames["scene"][0],
                real_frames["wrist"][0],
                masks_real_s[0],
                masks_sim_s[0],
                masks_real_w[0],
                masks_sim_w[0],
                board_reproj["scene"],
                board_reproj["wrist"],
                args.out / f"episode_{ep_idx:03d}_overlay.png",
            )
            if not args.no_video:
                save_side_by_side_video(
                    real_frames["scene"],
                    sim_frames["scene"],
                    real_frames["wrist"],
                    sim_frames["wrist"],
                    picks,
                    args.out / f"episode_{ep_idx:03d}_real_vs_sim.mp4",
                    fps=max(1, round(30 / max(1, args.every))),
                )

    train_eps = [r for r in ep_results if r["episode"] in TRAIN_EPISODES]
    holdout_eps = [r for r in ep_results if r["episode"] in HOLDOUT_EPISODES]

    scoreboard = _round_nested({
        "mode": "replay" if is_replay else "dataset",
        "real_dataset": str(args.real),
        "sim_source": str(args.sim),
        "every": args.every,
        "av1_roundtrip": (not args.no_av1) if is_replay else True,
        "splits": {
            "train_0_5": evaluate_split(train_eps, format_5a),
            "holdout_6_8": evaluate_split(holdout_eps, format_5a),
            "overall": evaluate_split(ep_results, format_5a),
        },
    })

    sb_path = args.out / "scoreboard.json"
    sb_path.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
    ov = scoreboard["splits"]["overall"]["summary"]
    print(f"Scoreboard written: {sb_path}")
    print(f"Overall: {ov['passed']} passed, {ov['failed']} failed, {ov['skipped']} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
