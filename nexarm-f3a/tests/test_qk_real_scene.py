"""The 'real' training scene of 2026-12-23: colours, cameras, board pose and phase-1-only episodes."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))

from qk_env import DR_SCENES, REAL_QK_DR, QueensKissChecker  # noqa: E402
from qk_expert import QKScriptedExpert, QKTracks  # noqa: E402
from qk_residual_env import PHASE1_HOLD, ResidualQueensKissEnv  # noqa: E402


@pytest.fixture(scope="module")
def env():
    e = ResidualQueensKissEnv(render_images=False, seed=0, dr=DR_SCENES["real"])
    yield e
    e.close()


def test_board_offsets_stay_in_the_measured_range(env):
    offsets = []
    for _ in range(12):
        env.reset()
        offsets.append(env.episode_params["board_offset_m"])
    offsets = np.array(offsets)
    assert np.all(np.abs(offsets - REAL_QK_DR["board_center_m"]) <= np.array(REAL_QK_DR["board_offset_m"]) + 1e-9)
    assert offsets[:, 1].mean() > 0.002
    assert env.checker.QUEEN_TARGET_RADIUS_M == 0.015 and QueensKissChecker.QUEEN_TARGET_RADIUS_M == 0.027


def test_joint_shift_moves_the_pinch_sideways(env):
    import mujoco

    e = env.env
    env.reset()
    q = env.ctrl.tracks.command(env.ctrl.track, env.ctrl.split - 5)[:5]
    dq = e.joint_shift(q, (0.008, 0.010))

    def pinch(q5):
        d = e._fk_data
        d.qpos[e._arm_qadr] = e.robot.to_sim([*q5, 0.0])[:5]
        mujoco.mj_kinematics(e.robot.model, d)
        return d.site_xpos[e._pinch].copy()

    np.testing.assert_allclose(pinch(q + dq) - pinch(q), [0.008, 0.010, 0.0], atol=5e-4)


def test_episode_ends_after_the_hold_and_the_expert_reaches_the_shifted_board(env):
    expert = QKScriptedExpert(env.env, QKTracks())
    wins = 0
    for ep in range(6):
        env.env.rng = np.random.default_rng([5, ep])
        env.reset(start_state=env.task["home_pose"])
        expert.reset(env.ctrl.track)
        done = False
        while not done:
            a = np.zeros(6) if env.holding else env.ctrl.residual_for(env.env.t, env.env.cmd, expert.clean_action())
            before = env.env.cmd.copy()
            held = env.holding
            _, _, done, info = env.step(np.ones(6) if held else a)
            if held:
                np.testing.assert_array_equal(env.env.cmd, before)
        assert env.env.t == env.ctrl.split + PHASE1_HOLD
        wins += info["success"]
    assert wins >= 5


def test_default_render_is_unchanged_and_sharp_scene_loads_its_cameras():
    from qk_env import QueensKissEnv

    plain, sharp = QueensKissEnv(randomize=False), QueensKissEnv(randomize=False, dr=DR_SCENES["real_sharp"])
    assert plain._fisheye.raw_w == 160 and sharp._fisheye.raw_w == 480
    assert sharp.reset()["img"].shape == plain.reset()["img"].shape == (6, 84, 84)
    wrist = plain.robot.model.camera("wrist").id
    assert 0.010 < np.linalg.norm(sharp._cam_pos0[wrist] - plain._cam_pos0[wrist]) < 0.020
