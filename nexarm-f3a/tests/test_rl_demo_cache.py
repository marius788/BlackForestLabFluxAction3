"""rl/common.load_demo_cache must fill the replay buffers exactly like lab12_util.collect_demos."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import common


@pytest.fixture(scope="module")
def course():
    try:
        return common.load_course()
    except (FileNotFoundError, AssertionError, OSError) as exc:
        pytest.skip(f"course files not available: {exc}")


def test_fast_loader_matches_course(course, tmp_path):
    rng = np.random.default_rng(0)
    n, obs, act = 500, 7, 3
    cache = tmp_path / "demos.npz"
    np.savez_compressed(
        cache, s=rng.normal(size=(n, obs)).astype(np.float32), a=rng.normal(size=(n, act)).astype(np.float32),
        a_clean=np.zeros((n, act), np.float32), R=rng.normal(size=n).astype(np.float32),
        s2=rng.normal(size=(n, obs)).astype(np.float32), disc=np.full(n, 0.97, np.float32),
        d=np.zeros(n, np.float32), ok=rng.random(n) < 0.6, n_ep=5, n_ok=3,
    )
    buffers = []
    for fn in (course.collect_demos, common.load_demo_cache):
        buf, ok_buf = course.NStepReplayBuffer(1000, obs, act), course.NStepReplayBuffer(1000, obs, act)
        counts = fn(None, buf, ok_buf, cache=os.fspath(cache), verbose=False)
        buffers.append((counts, buf, ok_buf))
    (c_ref, ref, ref_ok), (c_new, new, new_ok) = buffers
    assert c_ref == c_new == (5, 3)
    for a, b in ((ref, new), (ref_ok, new_ok)):
        assert (a.size, a.ptr) == (b.size, b.ptr)
        for key in ("s", "a", "R", "s2", "disc", "d"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


@pytest.mark.parametrize("fault", ["legacy", "wrong_dr", "nan", "huge_s", "huge_s2", "time"])
def test_reject_bad_cache_before_loading(course, tmp_path, fault):
    env = SimpleNamespace(obs_dim=35, act_dim=6, horizon=4, tracker=True, randomize=False)
    s = np.zeros((4, 35), np.float32)
    s[:, 16] = np.arange(4) / 4
    data = {"s": s, "s2": s.copy(), "a": np.zeros((4, 6)), "R": np.zeros(4), "disc": np.ones(4), "d": np.zeros(4),
                "ok": np.zeros(4, bool), "n_ep": 1, "n_ok": 0, "randomized": False, "replay_version": common.REPLAY_VERSION}
    if fault == "legacy":
        del data["replay_version"]
    elif fault == "wrong_dr":
        data["randomized"] = True
    elif fault == "nan":
        data["R"][1] = np.nan
    elif fault == "time":
        s[1, 16] = 0
    else:
        data[fault.split("_")[1]][1, -9] = 11
    path = tmp_path / "bad.npz"
    np.savez(path, **data)
    buf = course.NStepReplayBuffer(10, 35, 6)
    with pytest.raises(ValueError):
        common.load_demo_cache(env, buf, cache=path)
    assert len(buf) == 0


def test_discard_unstable_prefix_keep_task_failure_and_bootstrap(course):
    from replay import fold_episode

    transitions = [(t, 0, 1, t + 1, t == 4) for t in range(5)]
    assert fold_episode(course, transitions, {"failed_checks": "physics_stable"}) == []
    rows = fold_episode(course, transitions, {"failed_checks": "grasp lift"}, gamma=0.5)
    assert len(rows) == 5
    assert rows[0] == (0, 0, 1.75, 3, 0.125, 0.0)
    assert rows[-1] == (4, 0, 1, 5, 0.5, 0.0)
    assert fold_episode(course, transitions[-1:], {}, gamma=0.5) == rows[-1:]
    with pytest.raises(ValueError):
        fold_episode(course, transitions[:-1], {})


def test_collector_drops_whole_invalid_episode(course):
    from collect_demos import collect_episodes

    class Script:
        obs_dim, act_dim, horizon, randomize, resets = 35, 6, 5, True, 0

        def obs(self):
            state = np.zeros(self.obs_dim)
            state[0], state[16] = self.resets, self.t / self.horizon
            return state

        def reset(self):
            self.t = 0
            self.resets += 1
            return self.obs()

        def scripted_action(self, noise_scale):
            return np.zeros(6)

        def step(self, action):
            self.t += 1
            unstable = self.resets == 1 and self.t == 4
            return self.obs(), 0, unstable or self.t == self.horizon, {
                "success": self.resets == 3, "failed_checks": "physics_stable" if unstable else ""}

    data, episodes, discarded = collect_episodes(Script(), course, 1, 0)
    assert (episodes, discarded) == (2, 1)
    np.testing.assert_array_equal(data["s"][:, 0], [2] * 5 + [3] * 5)
    np.testing.assert_array_equal(data["ok"], [False] * 5 + [True] * 5)
