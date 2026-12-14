"""Regression tests for the V2 chess frame, camera scale and RL board offsets."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "cloud"), str(ROOT / "rl")]

import audit_v2_geometry as audit
from sim import DEFAULT_CONFIG, JOINTS, MujocoRobot
from sim_camera import load_config


def test_grid_scale_requires_parallax_or_known_height():
    corners = np.array([[2, 2], [6, 2], [3, 4], [7, 6]], dtype=float)
    angle = np.deg2rad(1.5)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xy = (4 - corners) @ rot.T * 35 + [26, -248]
    points = np.c_[xy, np.full(len(xy), 52)]
    views = []
    for origin in (np.array([20, -120, 208]), np.array([-60, -180, 171])):
        views.append((corners, origin, (points - origin) / (origin[2] - 52)))
    expected = [26, -248, 35, 1.5, 52, 0]
    np.testing.assert_allclose(audit.fit_grid(views), expected, atol=1e-8)
    np.testing.assert_allclose(audit.fit_grid(views[:1], height=52), expected, atol=1e-8)
    with pytest.raises(ValueError, match="constrain"):
        audit.fit_grid(views[:1])


def test_v2_compiled_geometry():
    cfg = load_config(dataset="nexarm_chess_v2_so101")
    robot = MujocoRobot(audit.record.DEFAULT_SCENE, config_path=DEFAULT_CONFIG, camera_config=cfg)
    metrics = audit.geometry(robot)
    for key, expected in {
        "outer_xy_mm": [312, 312], "playing_area_xy_mm": [284, 284],
        "file_step_xyz_mm": [-35.5, 0, 0], "rank_step_xyz_mm": [0, -35.5, 0],
        "center_from_pan_xy_mm": [30.25, -239.5], "near_grid_edge_from_pan_mm": 97.5,
        "surface_above_plate_mm": 26.01, "visible_above_contact_mm": 0.7,
    }.items():
        np.testing.assert_allclose(metrics[key], expected, atol=1e-5)
    assert metrics["max_label_error_mm"] < 1e-5
    assert metrics["piece_count"] == 32 and metrics["max_piece_error_mm"] < 0.01


@pytest.mark.skipif(not (ROOT / "rl/pawn_task.json").is_file(), reason="No local RL setup")
def test_rl_coordinates_and_sign_of_randomization():
    from pawn_env import PawnMoveEnv

    env = PawnMoveEnv(randomize=False, seed=17)
    def board_relative_to_robot():
        d = env.robot.data
        return d.geom("chessboard_slab").xpos[:2] - d.joint(JOINTS[0]).xanchor[:2]

    origin = board_relative_to_robot()
    for move, x in (("d2-d4", 0.125), ("e2-e4", -0.125), ("f2-f4", -0.375)):
        env.randomize = True
        obs = env.reset(move=move, pawn_offset=(0, 0))
        delta = board_relative_to_robot() - origin
        np.testing.assert_allclose(delta, env.params["board_offset_m"], atol=1e-10)
        np.testing.assert_allclose(-delta, env.params["mount_offset_m"], atol=1e-10)
        assert 0 < np.max(np.abs(delta)) <= 0.003
        np.testing.assert_allclose(env.actor_obs(obs)[12:16], [x, 0.625, x, 0.125])
        np.testing.assert_allclose(env.checker.goal - env.checker.start_xyz, [0, -0.071, 0])
        env.randomize = False
        env.reset(move=move)
        np.testing.assert_allclose(board_relative_to_robot(), origin)


@pytest.mark.skipif(not (ROOT / "rl/pawn_task.json").is_file(), reason="No local RL setup")
def test_rl_detects_simulator_reset(monkeypatch):
    from pawn_env import PawnMoveEnv

    env = PawnMoveEnv(randomize=False, seed=7)
    obs = env.reset(move="d2-d4")
    send = env.robot.send_action

    def reset_clock(*args, **kwargs):
        send(*args, **kwargs)
        env.robot.data.time = 0.0

    monkeypatch.setattr(env.robot, "send_action", reset_clock)
    after, reward, done, info = env.step(np.zeros(6))
    assert done and not info["success"] and info["failed_checks"] == "physics_stable"
    assert reward == 0.0
    np.testing.assert_array_equal(after, obs)
    monkeypatch.setattr(env.robot, "send_action", send)
    env.reset(move="d2-d4")
    assert not env.step(np.zeros(6))[2]
