"""Unit tests for NexArm MuJoCo kinematics, replay, camera latency, piece layout, and asset sync."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

NEXARM_F3A = Path(__file__).resolve().parents[1]
CLOUD_DIR = NEXARM_F3A / "cloud"
CHESS_SCENE = NEXARM_F3A.parent / "Schach" / "chess_scene.xml"


def _load_sim():
    spec = importlib.util.spec_from_file_location("f3a_cloud_sim_kinematics", CLOUD_DIR / "sim.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sim = _load_sim()


def test_joint_mapping_signs_offsets_and_roundtrip():
    pytest.importorskip("mujoco")
    if not CHESS_SCENE.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    assert sim.SIGN == [1, 1, -1, 1, -1]
    assert len(sim.OFFSET) == 5
    assert sim.DEFAULT_CAMERA_LATENCY_FRAMES == 2

    robot = sim.MujocoRobot(CHESS_SCENE, config_path=NEXARM_F3A / "config" / "inference.yaml", camera_config=False)
    assert robot.normalizer is not None

    # Exact tick-quantized roundtrip across typical Episodes 0-5 poses
    poses = [
        [-6.24, 27.43, -27.60, 68.57, -7.12, 38.77],
        [-9.49, -18.02, -27.60, 38.68, -8.18, 90.54],
        [-3.60, 13.89, -11.08, 64.70, -4.92, 26.37],
    ]
    for pose in poses:
        sim_q = robot.to_sim(pose)
        back = robot.from_sim(sim_q)
        for name, expected, got in zip(sim.JOINT_NAMES, pose, back, strict=True):
            raw = robot.normalizer.unnormalize(name, expected)
            quantized = robot.normalizer.normalize(name, raw)
            assert abs(got - quantized) < 1e-4

    # Gripper monotonicity: 0 = fully open (JAW_OPEN), 100 = fully closed (0.0)
    q_open = robot.to_sim([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q_closed = robot.to_sim([0.0, 0.0, 0.0, 0.0, 0.0, 100.0])
    assert abs(q_open[5] - sim.JAW_OPEN) < 1e-6
    assert abs(q_closed[5] - 0.0) < 1e-6


def test_camera_latency_ring_buffer_exact_frame_count(monkeypatch):
    pytest.importorskip("mujoco")
    if not CHESS_SCENE.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    robot = sim.MujocoRobot(
        CHESS_SCENE,
        config_path=NEXARM_F3A / "config" / "inference.yaml",
        camera_config=False,
        camera_latency_frames=2,
    )
    counter = {"scene": 0, "wrist": 0}

    def fake_render(camera: str) -> np.ndarray:
        val = counter[camera]
        counter[camera] += 1
        return np.full((8, 8, 3), val, dtype=np.uint8)

    monkeypatch.setattr(robot, "render", fake_render)

    out_scene = [int(robot.render_delayed("scene")[0, 0, 0]) for _ in range(6)]
    out_wrist = [int(robot.render_delayed("wrist")[0, 0, 0]) for _ in range(6)]
    # With latency=2, output[i] corresponds to max(0, i - 2)
    assert out_scene == [0, 0, 0, 1, 2, 3]
    assert out_wrist == [0, 0, 0, 1, 2, 3]


def test_camera_latency_preserves_independent_sensor_noise(monkeypatch):
    pytest.importorskip("mujoco")
    if not CHESS_SCENE.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    from sim_camera import CameraModel, load_config

    cfg = load_config(NEXARM_F3A / "config" / "sim_camera.json")
    assert float(cfg["scene"]["noise_sigma"]) > 0.0

    robot = sim.MujocoRobot(
        CHESS_SCENE,
        config_path=NEXARM_F3A / "config" / "inference.yaml",
        camera_config=cfg,
        camera_latency_frames=2,
    )
    # Attach deterministic CameraModel without needing an OpenGL context
    robot.cameras = {"scene": CameraModel(cfg["scene"], seed=0)}
    cam = robot.cameras["scene"]
    # Synthetic pre-ISP sources: frame 0 = mid-gray (120), frame 1+ = brighter (200)
    src_frames = [
        np.full((cam.src_h, cam.src_w, 3), 120, dtype=np.uint8),
        np.full((cam.src_h, cam.src_w, 3), 200, dtype=np.uint8),
        np.full((cam.src_h, cam.src_w, 3), 200, dtype=np.uint8),
        np.full((cam.src_h, cam.src_w, 3), 200, dtype=np.uint8),
    ]
    idx = {"i": 0}

    def fake_render_source(camera: str) -> np.ndarray:
        frame = src_frames[idx["i"]]
        idx["i"] += 1
        return frame

    monkeypatch.setattr(robot, "render_source", fake_render_source)

    out1 = [robot.render_delayed("scene") for _ in range(4)]
    # Frames 0, 1, 2 all come from source 0 (2-frame lag), yet each gets independent sensor noise
    diff_01 = np.abs(out1[1].astype(np.int16) - out1[0].astype(np.int16))
    diff_12 = np.abs(out1[2].astype(np.int16) - out1[1].astype(np.int16))
    assert int(diff_01.max()) > 0 and float(diff_01.mean()) > 0.2
    assert int(diff_12.max()) > 0 and float(diff_12.mean()) > 0.2
    # Frame 3 reflects source 1 (brighter), proving exact 2-frame motion lag
    assert float(out1[3].mean()) > float(out1[2].mean()) + 15.0

    # Determinism: resetting buffer + CameraModel with same seed reproduces identical frames
    robot._frame_buffers.clear()
    robot.cameras["scene"] = CameraModel(cfg["scene"], seed=0)
    idx["i"] = 0
    out2 = [robot.render_delayed("scene") for _ in range(4)]
    for a, b in zip(out1, out2, strict=True):
        assert np.array_equal(a, b)


def _make_synthetic_scene(with_e4_pawn: bool) -> np.ndarray:
    """Create a 640x480 synthetic scene image with warm cardboard + 6-rank achromatic board."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Warm cardboard background (high saturation)
    img[:, :] = (165, 115, 70)
    # 6-rank (ranks 3..8) x 8-file achromatic checkerboard in right half (x: 340..580, y: 80..400)
    x0, y0, sq = 340, 80, 40
    for f_idx in range(8):
        for col in range(6):
            r_idx = col + 2  # rank 3..8 -> 0-based 2..7
            val = 195 if (f_idx + r_idx) % 2 == 1 else 35
            img[y0 + f_idx * sq : y0 + (f_idx + 1) * sq, x0 + col * sq : x0 + (col + 1) * sq] = (val, val, val)
    if with_e4_pawn:
        # Place a 3D-shaded warm ivory pawn on e4 (f_idx=4, rank 4 -> col=1)
        cx = x0 + 1 * sq + sq // 2
        cy = y0 + 4 * sq + sq // 2
        cv2.circle(img, (cx, cy), 13, (90, 80, 65), -1)  # dark base shadow for 3D contrast
        cv2.circle(img, (cx, cy - 2), 10, (225, 208, 170), -1)  # warm ivory head
    return img


def test_detect_initial_piece_layout_and_apply_freejoint():
    pytest.importorskip("mujoco")
    if not CHESS_SCENE.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    empty_board = _make_synthetic_scene(with_e4_pawn=False)
    moved_board = _make_synthetic_scene(with_e4_pawn=True)
    assert sim.detect_initial_piece_layout(empty_board) == {}
    assert sim.detect_initial_piece_layout(moved_board) == {"w_pawn_e2": "e4"}

    robot = sim.MujocoRobot(CHESS_SCENE, config_path=NEXARM_F3A / "config" / "inference.yaml")
    robot.reset()
    detected = robot.initialize_pieces_from_frame(moved_board)
    assert detected == {"w_pawn_e2": "e4"}

    jid = robot.model.joint("w_pawn_e2_joint").id
    qadr = int(robot.model.jnt_qposadr[jid])
    got_xyz = robot.data.qpos[qadr : qadr + 3]
    exp_xyz = sim.square_to_world_xyz("e4", robot.camera_cfg["board"])
    assert np.allclose(got_xyz, exp_xyz, atol=1e-5)


def test_resolve_scene_path_syncs_nested_assets(tmp_path, monkeypatch):
    fake_schach = tmp_path / "Schach"
    fake_mjcf = tmp_path / "mjcf"
    (fake_schach / "meshes").mkdir(parents=True)
    (fake_schach / "textures").mkdir(parents=True)
    fake_mjcf.mkdir(parents=True)

    (fake_schach / "chess_scene.xml").write_text("<mujoco/>", encoding="utf-8")
    (fake_schach / "board.xml").write_text("<mujoco/>", encoding="utf-8")
    (fake_schach / "pieces.xml").write_text("<mujoco/>", encoding="utf-8")
    (fake_schach / "meshes" / "pawn.stl").write_bytes(b"STL-DATA")
    (fake_schach / "textures" / "wood.png").write_bytes(b"PNG-DATA")

    monkeypatch.setattr(sim, "SCHACH_DIR", fake_schach)
    monkeypatch.setattr(sim, "MJCF_DIR", fake_mjcf)

    resolved = sim.resolve_scene_path(fake_schach / "chess_scene.xml")
    assert resolved == fake_mjcf / "chess_scene.xml"
    assert (fake_mjcf / "chess_scene.xml").is_file()
    assert (fake_mjcf / "chess" / "board.xml").is_file()
    assert (fake_mjcf / "chess" / "pieces.xml").is_file()
    assert (fake_mjcf / "chess" / "meshes" / "pawn.stl").read_bytes() == b"STL-DATA"
    assert (fake_mjcf / "chess" / "textures" / "wood.png").read_bytes() == b"PNG-DATA"


def test_replay_episode_preserves_frame_count_and_real_actions():
    pytest.importorskip("mujoco")
    if not CHESS_SCENE.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    robot = sim.MujocoRobot(
        CHESS_SCENE,
        config_path=NEXARM_F3A / "config" / "inference.yaml",
        camera_config=False,
        camera_latency_frames=2,
    )
    states = np.array(
        [[-6.0 + 0.2 * i, 20.0 - 0.5 * i, -25.0, 60.0, -7.0, 38.0] for i in range(10)],
        dtype=np.float32,
    )
    real_actions = states + 1.5

    out = sim.replay_episode(
        robot,
        states,
        real_actions,
        drive_mode="state",
        render_cameras=False,
    )
    assert out["observation.state"].shape == (10, 6)
    assert out["action"].shape == (10, 6)
    assert np.allclose(out["action"], real_actions)
    # Sim tracks state smoothly via actuators (MAE < 1 deg on gentle motion)
    assert float(np.abs(out["observation.state"][:, :5] - states[:, :5]).mean()) < 1.0
