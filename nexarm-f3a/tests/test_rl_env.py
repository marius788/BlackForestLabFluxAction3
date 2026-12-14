"""Basic contract of rl/pawn_env.py (needs rl/pawn_task.json from rl/make_demos.py, no dataset)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import common

pytestmark = pytest.mark.skipif(not common.TASK_FILE.is_file(), reason="run rl/make_demos.py first")


@pytest.fixture(scope="module")
def env():
    from pawn_env import PawnMoveEnv

    return PawnMoveEnv(randomize=True, seed=0)


def test_course_interface(env):
    obs = env.reset()
    assert obs.shape == (env.obs_dim,) and obs.dtype == np.float32
    assert env.act_dim == 6 and env.max_action == 1.0 and env.actor_dim < env.obs_dim
    obs, reward, done, info = env.step(np.zeros(env.act_dim))
    assert np.isfinite(obs).all() and np.isfinite(reward) and done is False
    assert {"success", "max_lift"} <= set(info)


def test_commands_stay_inside_the_range_guard(env):
    env.reset()
    for _ in range(5):
        env.step(np.ones(env.act_dim))
    assert np.all(env.cmd <= env.high + 1e-9) and np.all(env.cmd >= env.low - 1e-9)
    env.reset()
    before = env.cmd.copy()
    env.step(np.full(env.act_dim, 0.5))
    assert np.allclose(np.minimum(before + 0.5 * env.max_delta, env.high), env.cmd)


def test_same_seed_same_episode():
    from pawn_env import PawnMoveEnv

    a, b = PawnMoveEnv(seed=3), PawnMoveEnv(seed=3)
    oa, ob = a.reset(), b.reset()
    assert a.move == b.move and a.params == b.params and np.allclose(oa, ob)
    for _ in range(3):
        oa = a.step(np.full(6, 0.2))[0]
        ob = b.step(np.full(6, 0.2))[0]
    assert np.allclose(oa, ob)


def test_episode_ends_at_horizon_with_checks(env):
    env.reset(move="e2-e4")
    done, steps = False, 0
    while not done:
        _, _, done, info = env.step(np.zeros(env.act_dim))
        steps += 1
    assert steps == env.horizon
    assert info["success"] is False and "lift" in info["failed_checks"].split()


def test_mass_randomization_recomputes_derived_constants():
    """Regression: scaling piece masses without mj_setConst left stale invweight0/meaninertia,
    and the gripped pawn blew up in up to half of the episodes."""
    import copy

    import mujoco
    from pawn_env import PawnMoveEnv

    env = PawnMoveEnv(randomize=True, seed=3, dr={"mass": (1.3, 1.3)})
    env.reset()
    m = env.robot.model
    fresh = copy.copy(m)
    mujoco.mj_setConst(fresh, mujoco.MjData(fresh))
    assert env.params["mass"] == pytest.approx(1.3)
    np.testing.assert_allclose(m.body_invweight0, fresh.body_invweight0, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(m.dof_invweight0, fresh.dof_invweight0, rtol=1e-9, atol=1e-12)
    assert m.stat.meaninertia == pytest.approx(fresh.stat.meaninertia)


def test_finite_solver_explosion_discards_invalid_observation(env, monkeypatch):
    first = env.reset(move="e2-e4")
    send = env.robot.send_action

    def explode(*args, **kwargs):
        result = send(*args, **kwargs)
        env.checker.pawn.xpos[1] += 2
        return result

    monkeypatch.setattr(env.robot, "send_action", explode)
    obs, reward, done, info = env.step(np.zeros(6))
    assert done and not info["success"] and info["failed_checks"] == "physics_stable"
    assert reward == 0 and env.ret == 0
    np.testing.assert_array_equal(obs, first)


def test_success_pays_once_and_is_reversed_if_lost(env, monkeypatch):
    env.reset(move="d2-d4")
    checks = {name: True for name in env.checker.checks()}
    monkeypatch.setattr(env.checker, "checks", lambda: checks)
    checks["release"] = False
    env._reward(False)  # establish progress
    checks["release"] = True
    assert env._reward(False)[0] == pytest.approx(1.0)
    assert env._reward(False)[0] == pytest.approx(0.0)
    checks["release"] = False
    env.t = env.horizon
    assert env._reward(False)[0] == pytest.approx(-1.0)
    env.reset()
    assert not env._success_paid


def test_nonfinite_actions_rejected_before_physics(env):
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.full(6, np.nan))
    assert env.frame == 0
