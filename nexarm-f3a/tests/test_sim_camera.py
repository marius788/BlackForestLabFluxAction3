"""Unit tests for cloud/sim_camera.py (CameraModel ISP, radial_gain, multi-band MTF, sensor noise, AV1)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

CLOUD_DIR = Path(__file__).resolve().parent.parent / "cloud"
if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))

from camera_stats import measure
from sim_camera import DEFAULTS, HEIGHT, WIDTH, CameraModel, codec_roundtrip, fit_ccm_and_lut


def _make_legacy_params(**overrides) -> dict:
    p = {
        "fisheye_hfov_deg": 96.0,
        "distortion_k1": -0.04,
        "principal_point": [320.0, 240.0],
        "render_scale": 2.0,
        "blur_sigma": 0.0,
        "sharpen": 0.0,
        "vignette": [0.0, 0.0],
        "ccm": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "ccm_bias": [0.0, 0.0, 0.0],
        "lut": None,
        "noise_sigma": 0.0,
        "noise_chroma": 0.0,
        "bayer_scale": [1.12, 0.88, 1.15],
    }
    p.update(overrides)
    return p


def test_scene_tone_curve(tmp_path):
    from sim_camera import load_config

    config = tmp_path / "camera.json"
    config.write_text('{"scene":{"tone_curve":[[0,1,2,3],[100,101,102,103],[255,240,241,242]]}}')
    lut = np.asarray(load_config(config)["scene"]["lut"])
    assert lut.shape == (3, 256)
    np.testing.assert_array_equal(lut[:, 50], [51, 52, 53])
    np.testing.assert_array_equal(lut[:, 255], [240, 241, 242])
    config.write_text('{"scene":{"tone_curve":[[0,1,2,3],[255,0,241,242]]}}')
    with np.testing.assert_raises_regex(ValueError, "monotonic"):
        load_config(config)


def test_backward_compatible_defaults():
    p = _make_legacy_params()
    model = CameraModel(p, seed=123)
    src = np.full((model.src_h, model.src_w, 3), 120, dtype=np.uint8)
    out = model(src)
    assert out.shape == (HEIGHT, WIDTH, 3)
    assert out.dtype == np.uint8
    assert np.allclose(out[100:380, 160:480].mean(), 120.0, atol=1.0)
    # DEFAULTS still contain all expected keys
    for cam in ("scene", "wrist"):
        assert "radial_gain" in DEFAULTS[cam]
        assert "sharpen_bands" in DEFAULTS[cam]
        assert "saturation_scale" in DEFAULTS[cam]
        assert "noise_luma_corr_sigma" in DEFAULTS[cam]


def test_radial_gain_profile():
    gains = [1.0, 1.02, 1.05, 1.08, 1.12, 1.10, 1.04, 0.96, 0.88, 0.80]
    model = CameraModel(_make_legacy_params(radial_gain=gains), seed=0)
    flat = np.full((HEIGHT, WIDTH, 3), 120.0, dtype=np.float32)
    out = np.clip(np.round(model.colour(flat)), 0, 255).astype(np.uint8)
    st = measure([out])
    rad = np.array(st["radial_lum"], dtype=np.float32)
    expected = np.array(gains, dtype=np.float32) / gains[0]
    assert np.max(np.abs(rad - expected)) < 0.03, f"radial_lum mismatch: {rad} vs {expected}"


def test_multiband_optics_mtf():
    # Synthetic multi-frequency pattern (checkerboard + sine waves)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    pat = (
        128.0
        + 40.0 * np.sin(2.0 * np.pi * xx / 16.0)
        + 25.0 * np.sin(2.0 * np.pi * yy / 6.0)
        + 15.0 * np.sin(2.0 * np.pi * (xx + yy) / 3.0)
    )
    img = np.clip(np.repeat(pat[..., None], 3, axis=2), 0, 255).astype(np.uint8)

    m_base = CameraModel(_make_legacy_params(), seed=0)
    m_blur = CameraModel(_make_legacy_params(blur_sigma=1.0), seed=0)
    m_sharp = CameraModel(
        _make_legacy_params(sharpen_bands=[[2.5, 0.4], [1.2, 0.5], [0.6, 0.6]]),
        seed=0,
    )

    st_base = measure([m_base.optics(img).astype(np.uint8)])
    st_blur = measure([m_blur.optics(img).astype(np.uint8)])
    st_sharp = measure([m_sharp.optics(img).astype(np.uint8)])

    assert st_blur["laplacian_var"] < st_base["laplacian_var"] * 0.5
    assert st_sharp["laplacian_var"] > st_base["laplacian_var"] * 1.5
    for b in range(3):
        assert st_sharp["hf_energy_25_50_75"][b] > st_base["hf_energy_25_50_75"][b]


def test_saturation_scale_preserves_luma_and_neutrals():
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    img[:, : WIDTH // 2] = [180.0, 120.0, 70.0]  # warm coloured half
    img[:, WIDTH // 2 :] = [200.0, 200.0, 200.0]  # neutral white/gray half

    m_desat = CameraModel(_make_legacy_params(saturation_scale=0.65), seed=0)
    out = m_desat.colour(img)

    # Neutral half stays strictly neutral
    neutral_patch = out[:, WIDTH // 2 + 10 :]
    assert np.max(np.abs(neutral_patch - 200.0)) < 1e-3

    # Coloured half has lower saturation while preserving luminance
    hsv_in = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV)
    hsv_out = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2HSV)
    assert hsv_out[:, : WIDTH // 2, 1].mean() < hsv_in[:, : WIDTH // 2, 1].mean() * 0.75

    luma_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    luma_in = (img[:, : WIDTH // 2] @ luma_w).mean()
    luma_out = (out[:, : WIDTH // 2] @ luma_w).mean()
    assert abs(luma_in - luma_out) < 0.5


def test_deterministic_seeded_sensor_noise():
    params = _make_legacy_params(
        noise_sigma=2.0,
        noise_chroma=1.0,
        noise_chroma_sigma=1.4,
        noise_luma_corr_sigma=1.1,
        noise_luma_corr_weight=1.5,
    )
    flat = np.full((HEIGHT, WIDTH, 3), 128.0, dtype=np.float32)

    m1 = CameraModel(params, seed=42)
    m2 = CameraModel(params, seed=42)
    m3 = CameraModel(params, seed=99)

    out1 = m1.sensor(flat)
    out2 = m2.sensor(flat)
    out3 = m3.sensor(flat)

    assert np.array_equal(out1, out2), "Same seed must produce bit-identical sensor noise"
    assert not np.array_equal(out1, out3), "Different seeds must produce different noise"
    assert out1.dtype == np.uint8
    assert out1.std() > 1.5

    # Temporal std across 6 frames should be clearly positive
    seq = [m1.sensor(flat) for _ in range(6)]
    st = measure(seq[:2], static=seq)
    assert "temporal_noise_rgb" in st
    assert all(v > 1.0 for v in st["temporal_noise_rgb"])


def test_codec_roundtrip_av1_yuv420p():
    rng = np.random.default_rng(7)
    frames = [rng.integers(40, 210, size=(HEIGHT, WIDTH, 3), dtype=np.uint8) for _ in range(4)]
    dec1 = codec_roundtrip(frames, fps=30, crf=30)
    dec2 = codec_roundtrip(frames, fps=30, crf=30)
    assert len(dec1) == len(frames)
    assert dec1[0].shape == (HEIGHT, WIDTH, 3)
    assert dec1[0].dtype == np.uint8
    for a, b in zip(dec1, dec2, strict=True):
        assert np.array_equal(a, b), "AV1 roundtrip with lp=1 must be deterministic"


def test_fit_ccm_and_lut_monotone_and_bounded():
    rng = np.random.default_rng(0)
    sim = [rng.integers(20, 220, size=(120, 160, 3), dtype=np.uint8) for _ in range(3)]
    real = [np.clip(f.astype(np.float32) * np.array([1.05, 0.95, 0.90]) + 5.0, 0, 255).astype(np.uint8) for f in sim]
    ccm, bias, lut = fit_ccm_and_lut(sim, real)
    ccm_arr = np.asarray(ccm)
    assert ccm_arr.shape == (3, 3)
    assert np.allclose(ccm_arr - np.diag(np.diag(ccm_arr)), 0.0)
    assert len(bias) == 3
    lut_arr = np.asarray(lut)
    assert lut_arr.shape == (3, 256)
    assert np.all(np.diff(lut_arr, axis=1) >= -1e-6), "LUT must be monotone non-decreasing"
    assert lut_arr.min() >= 0.0 and lut_arr.max() <= 255.0
