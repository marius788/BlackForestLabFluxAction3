"""Unit tests for cloud/sim_metrics.py (AGY_SWARM_PROMPT §5 evaluation harness)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
CLOUD_DIR = REPO_DIR / "cloud"
if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))

import sim_metrics as sm  # noqa: E402

REAL_DATASET = REPO_DIR.parent / "local" / "V1SchachBauer_clean"


def test_codec_roundtrip_with_bitrate():
    rng = np.random.default_rng(0)
    frames = [rng.integers(20, 230, size=(480, 640, 3), dtype=np.uint8) for _ in range(4)]
    decoded, bitrate = sm.codec_roundtrip_with_bitrate(frames, fps=30, crf=30)
    assert len(decoded) == 4
    assert decoded[0].shape == (480, 640, 3)
    assert decoded[0].dtype == np.uint8
    assert bitrate > 0.1


def test_mask_iou_and_wrist_segmentation():
    a = np.zeros((100, 100), dtype=bool)
    b = np.zeros((100, 100), dtype=bool)
    a[20:60, 20:60] = True
    b[40:80, 20:60] = True
    assert sm.compute_mask_iou(a, a) == pytest.approx(1.0)
    assert sm.compute_mask_iou(a, ~a) == pytest.approx(0.0)
    assert sm.compute_mask_iou(a, b) == pytest.approx(800 / 2400)

    # Synthetic wrist frame: bright board on top, jet-black gripper jaw touching bottom edge
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    img[300:480, 80:220] = 10  # left jaw
    img[300:480, 420:560] = 10  # right jaw
    img[40:120, 250:350] = 10  # dark board square near top (must be excluded)
    masks = sm.segment_arm_wrist([img])
    m = masks[0]
    assert m[380, 150]
    assert m[380, 490]
    assert not m[80, 300]


def test_scene_arm_segmentation_excludes_static_right_board():
    frames = []
    for t in range(6):
        img = np.full((480, 640, 3), 190, dtype=np.uint8)
        # Static dark board square on right (should be excluded)
        img[180:230, 420:470] = 20
        # Static arm base on left (should be included)
        img[150:260, 40:160] = 18
        # Moving arm link sweeping across middle
        x0 = 150 + t * 25
        img[200:250, x0 : x0 + 60] = 22
        frames.append(img)
    masks = sm.segment_arm_scene(frames)
    assert len(masks) == 6
    # Moving link at t=5 should be detected
    assert masks[5][225, 150 + 5 * 25 + 30]
    # Static arm base on left should be detected
    assert masks[0][200, 100]
    # Static dark square on right should NOT be detected
    assert not masks[0][205, 445]


def test_board_world_and_fisheye_projection():
    board_cfg = {"center_xy": [0.041, -0.2415], "surface_z": 0.056, "square_size": 0.0355}
    grid_fr = np.array([[1.0, 3.0], [4.0, 4.0], [7.0, 5.0]], dtype=np.float64)
    pts_3d = sm.board_grid_to_world(grid_fr, board_cfg)
    assert pts_3d.shape == (3, 3)
    assert np.allclose(pts_3d[:, 2], 0.056)

    # Camera directly above board center looking straight down (-Z)
    cam_pos = np.array([0.041, -0.2415, 0.556], dtype=np.float64)
    cam_xmat = np.eye(3, dtype=np.float64)  # +x right, +y up, -z forward (down)
    cam_params = {"fisheye_hfov_deg": 110.0, "distortion_k1": 0.0, "principal_point": [320.0, 240.0]}
    uv = sm.project_world_to_fisheye(pts_3d, cam_pos, cam_xmat, cam_params)
    assert uv.shape == (3, 2)
    # Center point (4,4) projects to principal point (~319.5, 239.5)
    assert abs(uv[1, 0] - 319.5) < 1.0
    assert abs(uv[1, 1] - 239.5) < 1.0


def test_wrist_board_corner_parity_immune_to_edge_piece():
    # Synthetic top-down 8x4 checkerboard section (files 0..7, ranks 1..4 -> inner corners r=1..3, odd r0=1)
    # where a1=(0,0) is dark -> (f+r)%2 == 1 is light.
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    sq = 50
    x0, y0 = 120, 120
    # Draw 8 files (x: 0..7) x 4 ranks (r=1..4 from bottom to top, so row 0 at bottom is r=1)
    for fi in range(8):
        for ri in range(4):
            r_board = 1 + ri  # r=1..4
            is_light = (fi + r_board) % 2 == 1
            val = 235 if is_light else 20
            px0 = x0 + fi * sq
            py1 = y0 + (4 - ri) * sq
            py0 = py1 - sq
            img[py0:py1, px0 : px0 + sq] = val
    # Place a bright white chess piece on the dark bottom-left corner square (fi=0, r=1)
    # which previously tricked single-corner parity checks.
    img[y0 + 3 * sq + 5 : y0 + 4 * sq - 5, x0 + 5 : x0 + sq - 5] = 245

    uv, grid_fr = sm.detect_board_inner_corners_7x3(img, "wrist")
    assert uv is not None and grid_fr is not None
    assert uv.shape == (21, 2)
    # Inner corners are at rank lines r=2, 3, 4? Wait: squares drawn are r=1, 2, 3, 4
    # so the 3 inner rank lines between them are r=2, 3, 4 -> r0=2 (even)!
    # Check that parity is even (r0 % 2 == 0) despite the bright white piece on (fi=0, r=1).
    assert int(round(float(grid_fr[:, 1].min()))) % 2 == 0


def test_scene_board_corner_parity_immune_to_edge_piece():
    # Synthetic scene-oriented 4-rank x 8-file section inside the scene ROI (x in [305,530], y in [65,430]):
    # In scene view, rank increases RIGHT (+u) and file a->h increases DOWN (+v).
    # Draw ranks r=3..6 (4 square columns -> 3 inner rank lines r=4,5,6 -> even r0=4) x files 0..7.
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    sq = 38
    x0, y0 = 330, 80
    for ri in range(4):
        r_board = 3 + ri  # r=3..6 -> inner rank lines are r=4, 5, 6 (even r0=4)
        for fi in range(8):
            is_light = (fi + r_board) % 2 == 1
            val = 235 if is_light else 20
            px0 = x0 + ri * sq
            py0 = y0 + fi * sq
            img[py0 : py0 + sq, px0 : px0 + sq] = val
    # Corrupt the outer corner square (fi=0, r=3, which is light) with a dark piece/shadow
    # that previously flipped the single-pixel c00 polarity check.
    img[y0 + 4 : y0 + sq - 4, x0 + 4 : x0 + sq - 4] = 15

    uv, grid_fr = sm.detect_board_inner_corners_7x3(img, "scene")
    assert uv is not None and grid_fr is not None
    assert uv.shape == (21, 2)
    assert int(round(float(grid_fr[:, 1].min()))) % 2 == 0


def test_image_quality_5c_pass_and_fail():
    base = {
        "resolution": [640, 480],
        "mean_rgb": [100.0, 90.0, 80.0],
        "percentiles_rgb": {
            "1": [10.0, 10.0, 10.0],
            "5": [20.0, 20.0, 20.0],
            "25": [50.0, 50.0, 50.0],
            "50": [100.0, 90.0, 80.0],
            "75": [150.0, 140.0, 130.0],
            "95": [230.0, 220.0, 210.0],
            "99": [245.0, 240.0, 235.0],
        },
        "white_ref_rgb": [235.0, 225.0, 215.0],
        "black_ref_rgb": [15.0, 15.0, 15.0],
        "saturation_mean": 80.0,
        "laplacian_var": 1000.0,
        "hf_energy_25_50_75": [0.08, 0.03, 0.01],
        "spatial_noise_rgb": [1.1, 1.0, 1.2],
        "temporal_noise_rgb": [1.5, 1.2, 1.6],
        "radial_lum": [1.0, 0.98, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84],
    }
    res_ok = sm.compare_image_quality_5c(base, base, 5.0, 5.0)
    assert all(v["pass"] is True for v in res_ok.values())

    bad = dict(base)
    bad["mean_rgb"] = [105.0, 90.0, 80.0]  # diff 5 > 3
    bad["laplacian_var"] = 500.0  # 50% err > 15%
    res_bad = sm.compare_image_quality_5c(bad, base, 2.0, 5.0)
    assert res_bad["mean_rgb"]["pass"] is False
    assert res_bad["laplacian_var"]["pass"] is False
    assert res_bad["av1_bitrate_mbps"]["pass"] is False


def test_lighting_and_artifact_metrics():
    warm = np.full((480, 640, 3), [235, 220, 195], dtype=np.uint8)
    blue = np.full((480, 640, 3), [200, 220, 245], dtype=np.uint8)
    assert sm.white_piece_tint_br([warm]) < -20.0
    assert sm.white_piece_tint_br([blue]) > 20.0

    # Clean smooth white image vs blocky mid-tone rectangle artifact
    clean = np.full((480, 640, 3), 220, dtype=np.uint8)
    blocky = clean.copy()
    blocky[80:200, 150:320] = 140  # sharp axis-aligned semi-transparent grey rectangle
    assert sm.rect_artifact_score([clean]) == pytest.approx(0.0)
    assert sm.rect_artifact_score([blocky]) > sm.rect_artifact_score([clean])


@pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="Local reference dataset not present")
def test_real_dataset_stream_properties():
    for cam in ("scene", "wrist"):
        mp4 = REAL_DATASET / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        props = sm.inspect_video_stream(mp4)
        assert props["is_av1"] is True
        assert props["profile"] == "Main"
        assert props["width"] == 640 and props["height"] == 480
        assert props["pix_fmt"] == "yuv420p"
        assert abs(props["average_rate"] - 30.0) < 0.05
        assert props["g_all_2"] is True
        assert props["color_range"] == 1
        assert props["colorspace"] == 2
        assert props["color_primaries"] == 2
        assert props["color_trc"] == 2
        assert props["time_base"] == "1/90000"
