"""Camera & appearance model matching MuJoCo renders to the real 640x480 USB cameras.

Per-frame ISP pipeline (parameters per camera in config/sim_camera.json):

  1. lens      supersampled wide pinhole render (1280x960) -> radial fisheye remap to 640x480
               matching each camera's real field of view, distortion k1 and optical centre
  2. optics    Gaussian lens / demosaicing PSF blur + optional UVC edge peaking (sharpen)
  3. vignette  radial illumination fall-off  1 - v1 * r^2 - v2 * r^4
  4. wb + lut  3x3 white-balance / colour-correction matrix + bias, followed by a smooth
               monotone 256-entry per-channel tone curve (exposure, contrast, black floor,
               and UVC 238 highlight ceiling)
  5. sensor    signal-dependent Bayer shot + read noise + blotchy demosaic chroma noise,
               quantised to uint8 RGB
  6. codec     (for video / dataset output) SVT-AV1 (libsvtav1, crf 30, preset 12, g 2,
               yuv420p), matching LeRobot's exact video encoding

Fit all parameters against a recorded dataset:

    uv run --project plugin --with mujoco python cloud/sim_camera.py fit \
        --dataset ../local/V1SchachBauer_clean --episode 0 --scene ../Schach/chess_scene.xml
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("SVT_LOG", "1")

import av
import cv2
import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "sim_camera.json"
HEIGHT, WIDTH = 480, 640

DEFAULTS: dict = {
    "real_board_layout": True,
    "board": {
        "center_xy": [0.041, -0.2415],
        "surface_z": 0.056,
        "square_size": 0.0355,
    },
    "scene": {
        "pos": [-0.0432, -0.2800, 0.3080],
        "xyaxes": [0.13148, -0.85414, -0.50315, 0.95451, -0.02795, 0.29687],
        "fisheye_hfov_deg": 131.5,
        "distortion_k1": -0.015,
        "principal_point": [320.0, 240.0],
        "render_scale": 2.0,
        "blur_sigma": 0.55,
        "sharpen": 0.15,
        "sharpen_bands": [],
        "sharpen_coring": 0.0,
        "vignette": [0.04, 0.03],
        "radial_gain": None,
        "ccm": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "ccm_bias": [0.0, 0.0, 0.0],
        "lut": None,
        "saturation_scale": 1.0,
        "noise_sigma": 2.2,
        "noise_chroma": 0.9,
        "noise_chroma_sigma": 1.2,
        "noise_bayer_weight": 0.35,
        "noise_luma_corr_sigma": 0.0,
        "noise_luma_corr_weight": 0.0,
        "bayer_scale": [1.12, 0.88, 1.15],
    },
    "wrist": {
        "pos": [0.53937, -0.2065, 0.3785],
        "xyaxes": [-1.0, 0.0, 0.0, 0.0, -0.5850, 0.8110],
        "fisheye_hfov_deg": 116.0,
        "distortion_k1": 0.08,
        "principal_point": [320.0, 240.0],
        "render_scale": 2.0,
        "blur_sigma": 0.38,
        "sharpen": 0.0,
        "sharpen_bands": [],
        "sharpen_coring": 0.0,
        "vignette": [0.20, 0.14],
        "radial_gain": None,
        "ccm": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "ccm_bias": [0.0, 0.0, 0.0],
        "lut": None,
        "saturation_scale": 1.0,
        "noise_sigma": 2.2,
        "noise_chroma": 0.85,
        "noise_chroma_sigma": 1.2,
        "noise_bayer_weight": 0.35,
        "noise_luma_corr_sigma": 0.0,
        "noise_luma_corr_weight": 0.0,
        "bayer_scale": [1.18, 0.86, 1.12],
    },
    "materials": {
        "chess_dark": [0.045, 0.045, 0.050, 1.0],
        "chess_light": [0.80, 0.79, 0.76, 1.0],
        "chess_wood": [0.05, 0.05, 0.055, 1.0],
        "piece_white": [0.95, 0.93, 0.88, 1.0],
        "piece_black": [0.04, 0.04, 0.045, 1.0],
        "accent_blue": [0.10, 0.10, 0.11, 1.0],
        "black_metal": [0.09, 0.09, 0.10, 1.0],
        "dark_bracket": [0.12, 0.12, 0.13, 1.0],
        "gripper_jaw": [0.05, 0.05, 0.055, 1.0],
        "workcell_panel": [0.58, 0.41, 0.27, 1.0],
        "workcell_plate": [0.09, 0.09, 0.10, 1.0],
    },
    "geoms": {
        "floor": [0.56, 0.39, 0.25, 1.0],
        "chessboard_slab": [0.05, 0.05, 0.055, 1.0],
    },
    "headlight": {"diffuse": [0.56, 0.52, 0.46], "ambient": [0.36, 0.33, 0.29]},
}

FILES = "abcdefgh"


def load_config(path: Path | None = None, *, dataset: str | None = None, _allow_base: bool = True) -> dict:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    cfg = json.loads(json.dumps(DEFAULTS))
    if path.is_file():
        user = json.loads(path.read_text(encoding="utf-8"))
        if "base_config" in user:
            base = path.parent / user.pop("base_config")
            if not _allow_base or not base.is_file():
                raise ValueError(f"Expected a standalone base config at {base}")
            # Explicit overrides take precedence over the recording profile.
            cfg = load_config(base, dataset=dataset, _allow_base=False)
            dataset = None
        for key, value in user.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    if dataset:
        center = cfg.get("dataset_board_centers", {}).get(dataset)
        if center is not None:
            cfg["board"]["center_xy"] = list(center)
        profile = cfg.get("dataset_profiles", {}).get(dataset)
        if profile is not None:
            for section, settings in profile.items():
                cfg.setdefault(section, {}).update(settings)
            cfg["active_profile"] = dataset
    for camera in ("scene", "wrist"):
        curve = cfg[camera].pop("tone_curve", None)
        if curve is not None:
            # One row per control point: input code, red, green, blue.
            points = np.asarray(curve, dtype=float)
            if (points.ndim != 2 or points.shape[1] != 4 or len(points) < 2
                    or not np.isfinite(points).all() or points.min() < 0 or points.max() > 255
                    or points[0, 0] != 0 or points[-1, 0] != 255
                    or np.any(np.diff(points[:, 0]) <= 0) or np.any(np.diff(points[:, 1:], axis=0) < 0)):
                raise ValueError(f"{camera}: expected monotonic RGB tone curve spanning 0..255")
            cfg[camera]["lut"] = [
                np.interp(np.arange(256), points[:, 0], values).tolist() for values in points[:, 1:].T
            ]
    return cfg


def apply_appearance(spec, cfg: dict) -> None:
    """Apply real-lab visual environment, board layout, lighting and camera poses to MjSpec."""
    try:
        from sim_lighting import apply_lighting
        from sim_scene import apply_scene
    except ImportError:
        from cloud.sim_lighting import apply_lighting
        from cloud.sim_scene import apply_scene

    apply_scene(spec, cfg)
    apply_lighting(spec, cfg)


class CameraModel:
    """Turns a wide supersampled pinhole render into a real-camera 640x480 RGB frame."""

    def __init__(self, params: dict, seed: int | None = None):
        self.p = params
        self.rng = np.random.default_rng(seed)
        hfov = math.radians(float(params.get("fisheye_hfov_deg", 115.0)))
        k1 = float(params.get("distortion_k1", 0.0))
        cx, cy = params.get("principal_point", [WIDTH / 2.0, HEIGHT / 2.0])
        th_half = hfov / 2.0
        self.f_fish = (WIDTH / 2.0) / (th_half * (1.0 + k1 * th_half**2))

        scale = float(params.get("render_scale", 2.0))
        self.src_w, self.src_h = int(round(WIDTH * scale)), int(round(HEIGHT * scale))

        # Invert r_px(theta) = f_fish * theta * (1 + k1 * theta^2) on every output pixel
        yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
        dx, dy = xx - float(cx) + 0.5, yy - float(cy) + 0.5
        r_px = np.hypot(dx, dy)
        theta = r_px / self.f_fish
        if abs(k1) > 1e-6:
            for _ in range(6):  # Newton-Raphson inversion
                f_val = self.f_fish * theta * (1.0 + k1 * theta**2) - r_px
                df_val = self.f_fish * (1.0 + 3.0 * k1 * theta**2)
                theta = np.clip(theta - f_val / np.maximum(df_val, 1e-4), 0.0, math.radians(84.0))

        max_theta = min(float(theta.max()), math.radians(82.0))
        self.f_pin = math.hypot(self.src_w / 2.0, self.src_h / 2.0) / math.tan(max_theta)
        self.src_fovy = math.degrees(2.0 * math.atan((self.src_h / 2.0) / self.f_pin))

        valid = theta < math.radians(83.5)
        r_src = self.f_pin * np.tan(np.where(valid, theta, 0.0))
        ratio = np.where(r_px > 1e-5, r_src / np.maximum(r_px, 1e-5), self.f_pin / self.f_fish)
        self.map_x = (dx * ratio + self.src_w / 2.0 - 0.5).astype(np.float32)
        self.map_y = (dy * ratio + self.src_h / 2.0 - 0.5).astype(np.float32)
        self.map_x[~valid] = -1.0
        self.map_y[~valid] = -1.0

        rn = r_px / math.hypot(WIDTH / 2.0, HEIGHT / 2.0)
        v1, v2 = params.get("vignette", [0.1, 0.1])
        vig = np.clip(1.0 - v1 * rn**2 - v2 * rn**4, 0.15, 1.0).astype(np.float32)

        radial_gain = params.get("radial_gain")
        if radial_gain is not None and len(radial_gain) >= 2:
            gains = np.asarray(radial_gain, dtype=np.float32).ravel()
            k_bins = len(gains)
            centers = (np.arange(k_bins, dtype=np.float32) + 0.5) / float(k_bins)
            rad_ell = np.sqrt(
                ((yy - HEIGHT / 2.0) / (HEIGHT / 2.0)) ** 2
                + ((xx - WIDTH / 2.0) / (WIDTH / 2.0)) ** 2
            ) / math.sqrt(2.0)
            rg_map = np.interp(rad_ell, centers, gains).astype(np.float32)
            vig = np.clip(vig * rg_map, 0.15, 3.0)

        self.vignette = vig[..., None].astype(np.float32)

        self.ccm = np.asarray(params.get("ccm", np.eye(3)), np.float32)
        self.ccm_bias = np.asarray(params.get("ccm_bias", [0.0, 0.0, 0.0]), np.float32)
        lut = params.get("lut")
        self.lut = None if lut is None else np.asarray(lut, np.float32)
        self.saturation_scale = float(params.get("saturation_scale", 1.0))
        self._luma_w = np.array([[0.299], [0.587], [0.114]], dtype=np.float32)
        self.bayer = np.asarray(params.get("bayer_scale", [1.12, 0.88, 1.14]), np.float32)

    def geometry(self, src: np.ndarray) -> np.ndarray:
        if src.shape[:2] != (self.src_h, self.src_w):
            raise ValueError(f"render must be {self.src_w}x{self.src_h}, got {src.shape[1]}x{src.shape[0]}")
        return cv2.remap(src, self.map_x, self.map_y, cv2.INTER_AREA if False else cv2.INTER_LINEAR, borderValue=(0, 0, 0))

    def optics(self, img: np.ndarray) -> np.ndarray:
        f = img.astype(np.float32)
        s = float(self.p.get("blur_sigma", 0.0))
        if s > 0:
            f = cv2.GaussianBlur(f, (0, 0), s)
        sharp = float(self.p.get("sharpen", 0.0))
        if sharp != 0.0:
            fine = cv2.GaussianBlur(f, (0, 0), 1.15)
            f = f + sharp * (f - fine)
        bands = self.p.get("sharpen_bands")
        if bands:
            base = f
            coring = float(self.p.get("sharpen_coring", 0.0))
            delta = np.zeros_like(base)
            for band_sigma, band_gain in bands:
                bs = float(band_sigma)
                bg = float(band_gain)
                if bs > 0.0 and bg != 0.0:
                    blurred = cv2.GaussianBlur(base, (0, 0), bs)
                    diff = base - blurred
                    if coring > 0.0:
                        diff = np.sign(diff) * np.maximum(np.abs(diff) - coring, 0.0)
                    delta += bg * diff
            f = base + delta
        return np.clip(f, 0.0, 255.0)

    def colour(self, f: np.ndarray) -> np.ndarray:
        f = f * self.vignette
        f = f @ self.ccm.T + self.ccm_bias
        if self.lut is not None:
            idx = np.clip(f, 0.0, 255.0)
            lo = np.floor(idx).astype(np.int32)
            hi = np.minimum(lo + 1, 255)
            w = idx - lo
            out = np.empty_like(f)
            for c in range(3):
                out[..., c] = self.lut[c][lo[..., c]] * (1.0 - w[..., c]) + self.lut[c][hi[..., c]] * w[..., c]
            f = out
        if abs(self.saturation_scale - 1.0) > 1e-4:
            luma = f @ self._luma_w
            f = luma + self.saturation_scale * (f - luma)
        return np.clip(f, 0.0, 255.0)

    def sensor(self, f: np.ndarray) -> np.ndarray:
        sigma = float(self.p.get("noise_sigma", 0.0))
        chroma = float(self.p.get("noise_chroma", 0.0))
        corr_w = float(self.p.get("noise_luma_corr_weight", 0.0))
        corr_s = float(self.p.get("noise_luma_corr_sigma", 0.0))
        if sigma > 0 or chroma > 0 or (corr_w > 0 and corr_s > 0):
            level = np.clip(f.mean(-1, keepdims=True) / 255.0, 0.0, 1.0)
            shot_profile = np.sqrt(0.30 + 0.70 * level)
            if sigma > 0:
                shot = sigma * shot_profile
                bayer_w = float(self.p.get("noise_bayer_weight", 0.35))
                n_luma = self.rng.standard_normal(f.shape[:2] + (1,)).astype(np.float32) * shot
                n_bayer = self.rng.standard_normal(f.shape).astype(np.float32) * (bayer_w * sigma * self.bayer)
                f = f + n_luma + n_bayer
            if chroma > 0:
                chroma_s = float(self.p.get("noise_chroma_sigma", 1.2))
                n_chroma = self.rng.standard_normal(f.shape).astype(np.float32) * chroma
                if chroma_s > 0:
                    n_chroma = cv2.GaussianBlur(n_chroma, (0, 0), chroma_s) * (2.1 * (chroma_s / 1.2))
                f = f + n_chroma
            if corr_w > 0 and corr_s > 0:
                n_corr = self.rng.standard_normal(f.shape[:2]).astype(np.float32)
                n_corr = cv2.GaussianBlur(n_corr, (0, 0), corr_s)
                gain = float(2.0 * math.sqrt(math.pi) * corr_s)
                f = f + n_corr[..., None] * (corr_w * gain * shot_profile)
        return np.clip(np.round(f), 0, 255).astype(np.uint8)

    def __call__(self, src: np.ndarray) -> np.ndarray:
        return self.sensor(self.colour(self.optics(self.geometry(src))))


def codec_roundtrip(frames: list[np.ndarray], fps: int = 30, crf: int = 30) -> list[np.ndarray]:
    """Encode+decode with LeRobot's AV1 parameters (libsvtav1, crf 30, preset 12, g 2, yuv420p).
    Uses lp=1 so SVT-AV1 does not spawn 76 worker threads per short clip on Windows."""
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
    buf.seek(0)
    with av.open(buf) as inp:
        return [f.to_ndarray(format="rgb24") for f in inp.decode(inp.streams.video[0])]


def fit_ccm_and_lut(
    sim_frames: list[np.ndarray],
    real_frames: list[np.ndarray],
    ridge: float = 0.25,
    smooth_sigma: float = 3.5,
    ramp_blend: float = 0.0,
) -> tuple[list[list[float]], list[float], list[list[float]]]:
    """Fit a pure diagonal white-balance matrix (zero off-diagonal channel crosstalk so neutral
    pieces/squares never get colour fringes) + smooth monotone 256-entry tone curve per channel."""
    pct = np.array([
        0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 35.0,
        40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 93.0,
        95.0, 97.0, 98.5, 99.5, 99.9,
    ])
    s_flat = np.stack(sim_frames).reshape(-1, 3).astype(np.float32)
    r_flat = np.stack(real_frames).reshape(-1, 3).astype(np.float32)

    # Diagonal white balance gain anchored on the 92nd percentile (bright neutral board/pieces)
    s_hi = np.maximum(np.percentile(s_flat, 92, axis=0), 10.0)
    r_hi = np.percentile(r_flat, 92, axis=0)
    wb = np.clip(r_hi / s_hi, 0.65, 1.45)
    ccm = np.diag(wb.astype(np.float64)).round(5).tolist()
    bias = [0.0, 0.0, 0.0]

    s_wb = np.clip(s_flat * wb[None, :], 0.0, 255.0)
    lut = []
    x_grid = np.arange(256, dtype=np.float32)
    for c in range(3):
        qs = np.percentile(s_wb[:, c], pct)
        qr = np.percentile(r_flat[:, c], pct)
        qs = np.maximum.accumulate(qs + np.arange(len(qs)) * 1e-3)
        q_curve = np.interp(x_grid, qs, qr)
        if ramp_blend > 0.0:
            lo_r, hi_r = float(qr[2]), float(qr[-3])
            smooth_ramp = lo_r + (hi_r - lo_r) * ((x_grid / 255.0) ** 0.95)
            curve = (1.0 - ramp_blend) * q_curve + ramp_blend * smooth_ramp
        else:
            curve = q_curve
        if smooth_sigma > 0.0:
            curve = cv2.GaussianBlur(curve.reshape(1, -1).astype(np.float32), (0, 0), smooth_sigma).ravel()
        curve = np.maximum.accumulate(np.clip(curve, 0.0, 255.0))
        lut.append(curve.round(2).tolist())
    return ccm, bias, lut


def refine_lut_residual(
    lut: list[list[float]],
    sim_stats: dict,
    real_stats: dict,
    damping: float = 0.80,
) -> list[list[float]]:
    """Apply a smooth post-AV1 residual tone-curve correction matching percentiles + white_ref_rgb."""
    pct_keys = ("1", "5", "25", "50", "75", "95", "99")
    new_lut = []
    for c in range(3):
        xs = [float(sim_stats["percentiles_rgb"][k][c]) for k in pct_keys]
        ys = [float(real_stats["percentiles_rgb"][k][c]) - float(sim_stats["percentiles_rgb"][k][c]) for k in pct_keys]
        if sim_stats.get("white_ref_rgb") and real_stats.get("white_ref_rgb"):
            xs.append(float(sim_stats["white_ref_rgb"][c]))
            ys.append(float(real_stats["white_ref_rgb"][c]) - float(sim_stats["white_ref_rgb"][c]))
        order = np.argsort(xs)
        xs_s = np.maximum.accumulate(np.array([xs[i] for i in order], dtype=np.float32) + np.arange(len(xs)) * 1e-2)
        ys_s = np.array([ys[i] for i in order], dtype=np.float32)
        cur = np.array(lut[c], dtype=np.float32)
        delta = np.interp(cur, xs_s, ys_s)
        delta = cv2.GaussianBlur(delta.reshape(1, -1).astype(np.float32), (0, 0), 4.0).ravel()
        mean_err = float(real_stats["mean_rgb"][c]) - float(sim_stats["mean_rgb"][c])
        updated = np.maximum.accumulate(np.clip(cur + damping * (delta + 0.35 * mean_err), 0.0, 255.0))
        new_lut.append(updated.round(2).tolist())
    return new_lut


def _replay_raw(dataset: Path, episode: int, scene: Path, cfg: dict, every: int):
    import sys
    import mujoco
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from camera_stats import video_path
    from sim import KEYS, MujocoRobot

    meta = pd.read_parquet(dataset / "meta/episodes/chunk-000/file-000.parquet")
    ep = meta[meta["episode_index"] == episode].iloc[0]
    data = pd.read_parquet(dataset / "data/chunk-000/file-000.parquet")
    data = data[data["episode_index"] == episode].sort_values("frame_index")
    actions = np.stack(data["action"].to_numpy())
    states = np.stack(data["observation.state"].to_numpy())
    picks = list(range(0, len(actions), every))

    real = {}
    for cam in ("scene", "wrist"):
        path, start, _ = video_path(dataset, ep, cam)
        want = {start + i: i for i in picks}
        got = {}
        with av.open(str(path)) as container:
            for n, frame in enumerate(container.decode(container.streams.video[0])):
                if n in want:
                    got[want[n]] = frame.to_ndarray(format="rgb24")
                if n >= max(want):
                    break
        real[cam] = [got[i] for i in picks]

    robot = MujocoRobot(scene, camera_config=cfg, raw_render=True)
    robot.connect()
    first = robot.to_sim(list(states[0]))
    robot.data.qpos[robot.qpos] = first
    robot.data.qpos[robot.model.joint("left_jaw_slide_joint").qposadr[0]] = first[5]
    robot.data.ctrl[:] = first
    mujoco.mj_forward(robot.model, robot.data)

    raw = {"scene": [], "wrist": []}
    for i in range(len(actions)):
        if i in picks:
            for cam in raw:
                raw[cam].append(robot.render_source(cam))
        robot.send_action(dict(zip(KEYS, actions[i].tolist(), strict=True)))
    robot.disconnect()
    static_raw = {cam: [raw[cam][0]] * 8 for cam in raw}
    return raw, static_raw, real


def fit(args) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from camera_stats import measure, real_stats

    cfg = load_config(args.config)
    raw, static_raw, real = _replay_raw(args.dataset, args.episode, args.scene, cfg, args.every)
    report = {}

    for cam in ("scene", "wrist"):
        target = real_stats(args.dataset, cam, episodes=[0, 2, 4])
        params = dict(cfg[cam])
        ridge = 0.35 if cam == "scene" else 0.50

        # Stage 1: fit optical blur_sigma / ISP sharpen to match real sharpness (HF energy + Laplacian variance)
        optics_candidates = (
            [(0.0, 0.90)] if cam == "scene" else [(0.38, 0.0)]
        ) if args.fast else [
            (0.0, 1.35),
            (0.0, 0.90),
            (0.0, 0.55),
            (0.0, 0.20),
            (0.38, 0.0),
            (0.70, 0.0),
            (1.10, 0.0),
        ]
        best_blur = None
        for blur, sharp in optics_candidates:
            params.update(
                blur_sigma=blur,
                sharpen=sharp,
                ccm=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                ccm_bias=[0, 0, 0],
                lut=None,
                noise_sigma=1.8,
                noise_chroma=0.7,
            )
            probe = CameraModel(params, seed=0)
            pre_vig = [probe.optics(probe.geometry(f)) * probe.vignette for f in raw[cam]]
            ccm, bias, lut = fit_ccm_and_lut(pre_vig, real[cam], ridge=ridge)
            params.update(ccm=ccm, ccm_bias=bias, lut=lut)
            model = CameraModel(params, seed=0)
            m = measure(codec_roundtrip([model(f) for f in raw[cam]]))
            hf_err = np.abs(
                np.log((np.array(m["hf_energy_25_50_75"]) + 1e-6) / (np.array(target["hf_energy_25_50_75"]) + 1e-6))
            )
            lap_err = abs(math.log(max(m["laplacian_var"], 1.0) / max(target["laplacian_var"], 1.0)))
            b_score = float(hf_err.sum() + 0.8 * lap_err)
            if best_blur is None or b_score < best_blur[0]:
                best_blur = (b_score, blur, sharp, ccm, bias, lut)
            print(
                f"{cam} [blur={blur:.2f}, sharp={sharp:.2f}]: hf_lap_score={b_score:.3f} "
                f"(lap={m['laplacian_var']:.0f}/{target['laplacian_var']:.0f})",
                flush=True,
            )

        _, blur, sharp, ccm, bias, lut = best_blur

        # Stage 2: fit sensor noise_sigma (shot + Bayer + chroma) through AV1 crf=30 codec
        best = None
        for noise in args.noise_grid:
            params.update(
                blur_sigma=blur,
                sharpen=sharp,
                ccm=ccm,
                ccm_bias=bias,
                lut=lut,
                noise_sigma=noise,
                noise_chroma=round(noise * 0.38, 3),
            )
            model = CameraModel(params, seed=0)
            out = codec_roundtrip([model(f) for f in raw[cam]])
            st_out = codec_roundtrip([model(f) for f in static_raw[cam]])
            m = measure(out, static=st_out)
            hf_err = np.abs(
                np.log((np.array(m["hf_energy_25_50_75"]) + 1e-6) / (np.array(target["hf_energy_25_50_75"]) + 1e-6))
            )
            lap_err = abs(math.log(max(m["laplacian_var"], 1.0) / max(target["laplacian_var"], 1.0)))
            sp_err = abs(
                math.log(
                    max(float(np.mean(m["spatial_noise_rgb"])), 0.05)
                    / max(float(np.mean(target["spatial_noise_rgb"])), 0.05)
                )
            )
            tp_err = 0.0
            if "temporal_noise_rgb" in m and "temporal_noise_rgb" in target:
                tp_err = abs(
                    math.log(
                        max(float(np.mean(m["temporal_noise_rgb"])), 0.05)
                        / max(float(np.mean(target["temporal_noise_rgb"])), 0.05)
                    )
                )
            score = float(hf_err.sum() + 0.8 * lap_err + 1.2 * sp_err + 1.0 * tp_err)
            if best is None or score < best[0]:
                best = (score, blur, sharp, noise, ccm, bias, lut, m)
            print(
                f"{cam} [noise={noise:.2f}]: score={score:.3f} "
                f"(sp={np.mean(m['spatial_noise_rgb']):.2f}/{np.mean(target['spatial_noise_rgb']):.2f}, "
                f"tp={np.mean(m.get('temporal_noise_rgb',[0])):.2f}/{np.mean(target.get('temporal_noise_rgb',[0])):.2f})",
                flush=True,
            )

        score, blur, sharp, noise, ccm, bias, lut, m = best
        cfg[cam].update(
            blur_sigma=blur,
            sharpen=sharp,
            noise_sigma=noise,
            noise_chroma=round(noise * 0.38, 3),
            ccm=ccm,
            ccm_bias=bias,
            lut=lut,
        )
        report[cam] = {
            "blur_sigma": blur,
            "sharpen": sharp,
            "noise_sigma": noise,
            "score": round(score, 4),
            "sim": m,
            "real": target,
        }
        print(f"==> {cam}: SELECTED blur={blur} sharp={sharp} noise={noise} score={score:.3f}", flush=True)

    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved calibrated camera config -> {args.config}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--every", type=int, default=14, help="use every n-th frame of the episode")
    p.add_argument("--blur-grid", type=float, nargs="+", default=[0.25, 0.5, 0.8, 1.1, 1.45, 1.85])
    p.add_argument("--noise-grid", type=float, nargs="+", default=[0.6, 1.2, 1.8, 2.5])
    p.add_argument("--fast", action="store_true", help="focused search around pre-calibrated optics")
    args = parser.parse_args()
    if args.cmd == "fit":
        fit(args)


if __name__ == "__main__":
    main()
