"""rl/runtime.py must drive the arm exactly like the simulator the policy was trained in,
and cloud/server.py --rl-policy must serve it to the client.

    uv run --project plugin --with mujoco --with pytest --with fastapi --with httpx --with uvicorn ^
        python -m pytest tests/test_rl_runtime.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
RL_DIR = REPO / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import common

pytestmark = pytest.mark.skipif(
    not (common.TASK_FILE.is_file() and (RL_DIR / "demo_tracks.npz").is_file()),
    reason="run rl/make_demos.py and rl/base_policy.py first",
)


def make_policy(tmp_path: Path, kind: str) -> Path:
    """A policy with clearly non-zero outputs, so a wrong input would change the commands."""
    import torch
    from agents import GaussianPolicy, residual_policy, save_policy
    from runtime import ACTOR_DIM

    torch.manual_seed(0)
    if kind == "residual":
        policy = residual_policy(ACTOR_DIM + 6, 6)
        torch.nn.init.normal_(policy.mu.weight, 0.0, 0.3)
    else:
        policy = GaussianPolicy(ACTOR_DIM, 6)
    path = tmp_path / f"{kind}.pt"
    save_policy(policy, path, kind=kind)
    return path


@pytest.mark.parametrize("kind", ["residual", "bc"])
def test_runner_reproduces_the_simulator_step_by_step(tmp_path, kind):
    from agents import load_policy
    from move_checker import task_text
    from pawn_env import PawnMoveEnv
    from residual_env import ResidualPawnEnv
    from runtime import PolicyRunner

    path = make_policy(tmp_path, kind)
    policy = load_policy(path)
    env = ResidualPawnEnv(randomize=False, seed=1) if kind == "residual" else PawnMoveEnv(randomize=False, seed=1)
    inner = env.env if kind == "residual" else env
    runner = PolicyRunner(path)
    obs = env.reset(move="f2-f4")
    runner.reset(task_text("f2", "f4"), inner.cmd)
    if kind == "residual":
        assert runner.tracker.episode == env.tracker.episode   # same demonstration for the base
    for _ in range(25):
        measured = inner._history[0]                          # what the env observes (no latency, no noise)
        np.testing.assert_allclose(runner.observation(measured), env.actor_obs(obs), atol=1e-6)
        commands = runner.step(measured)
        obs = env.step(policy.act(env.actor_obs(obs)))[0]
        assert len(commands) == 3
        np.testing.assert_allclose(commands[-1], inner.cmd, atol=1e-9)
    assert runner.t == inner.t


def test_runner_holds_after_the_episode_and_refuses_unknown_moves(tmp_path):
    from runtime import PolicyRunner

    runner = PolicyRunner(make_policy(tmp_path, "residual"))
    home = json.loads(common.TASK_FILE.read_text(encoding="utf-8"))["home_pose"]
    runner.reset("move the white pawn from e2 to e4", home)
    runner.t = runner.horizon
    assert runner.step(home) == [runner.cmd.tolist()] * 3
    with pytest.raises(ValueError, match="trained for"):
        runner.reset("move the white pawn from a2 to a4", home)


@pytest.mark.parametrize("residual", [-1.0, -0.25, 0.0, 1.0])
def test_reference_bound_even_when_tracker_saturates(residual):
    from base_policy import RES_SCALE, DemoTracker

    task = json.loads(common.TASK_FILE.read_text(encoding="utf-8"))
    low, high, delta = (np.array(task[k]) for k in ("cmd_low", "cmd_high", "max_delta"))
    tracker = DemoTracker()
    # Demo 67 previously accumulated a 9.67 degree shoulder error at frame 213.
    index = tracker.episodes.index(67)
    start = np.clip(tracker.tracks[index][0], low, high)
    assert tracker.select(tracker.moves[index], start, high - low) == 67
    cmd = ref = start
    for t in range(task["horizon"]):
        ref = np.clip(ref + tracker.action(t, ref, delta) * delta, low, high)
        base = tracker.action(t, cmd, delta)
        step = tracker.bounded_step(t, cmd, delta, low, high, base, np.full(6, residual))
        assert np.all(np.abs(step) <= 1)
        cmd = np.clip(cmd + step * delta, low, high)
        assert np.all(np.abs(cmd - ref) <= RES_SCALE * delta + 1e-9)
        if residual == 0:
            np.testing.assert_allclose(cmd, ref, atol=1e-10)
    tracker.select(tracker.moves[index], start, high - low)
    np.testing.assert_array_equal(tracker.reference, start)


def test_client_limits_drop_only_the_frame_marker(tmp_path):
    from runtime import write_client_limits

    source = REPO / "config" / "joint_limits.json"
    out = write_client_limits(source, tmp_path / "limits.json")
    original, written = (json.loads(p.read_text(encoding="utf-8")) for p in (source, out))
    assert "converted_from" not in written and written["frame"] == "robot"
    assert written["joints"] == original["joints"] and written.get("start_pose") == original.get("start_pose")


# --- cloud/server.py --rl-policy ------------------------------------------------------------------------


def load_server():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    spec = importlib.util.spec_from_file_location("f3a_cloud_server_rl", REPO / "cloud" / "server.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_server_serves_the_rl_policy_with_episode_state(tmp_path):
    server = load_server()
    from fastapi.testclient import TestClient

    path = make_policy(tmp_path, "residual")
    home = json.loads(common.TASK_FILE.read_text(encoding="utf-8"))["home_pose"]
    with TestClient(server.create_app(lambda: server.RLStateModel(path), warmup_runs=1,
                                      warmup_task=server.RL_WARMUP_TASK)) as http:
        deadline = time.monotonic() + 30
        while (health := http.get("/health").json())["status"] != "ready":
            assert health["status"] != "error", health["error"]
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert health["joint_map"] is None and health["model"].startswith("rl residual policy")
        frame = {"image_scene": "x", "image_wrist": "y", "state": home}
        task = "move the white pawn from d2 to d4"
        first = http.post("/predict", json={"task": task, "frames": [frame]}).json()["commands"]
        second = http.post("/predict", json={"task": task, "frames": [frame, frame]}).json()["commands"]
        again = http.post("/predict", json={"task": task, "frames": [frame]}).json()["commands"]
        assert len(first) == len(second) == 3
        assert again == first                     # a single frame starts the episode again
        assert second != first                    # the episode went on (t = 1)
        unknown = http.post("/predict", json={"task": "move the white pawn from a2 to a4", "frames": [frame]})
        assert unknown.status_code == 422 and "trained for" in unknown.json()["detail"]


def test_rl_policy_cannot_be_combined_with_an_adapter(tmp_path, monkeypatch, capsys):
    server = load_server()
    path = make_policy(tmp_path, "residual")
    monkeypatch.setattr(sys, "argv", ["server.py", "--rl-policy", str(path), "--adapter", str(tmp_path)])
    with pytest.raises(SystemExit):
        server.main()
    assert "--rl-policy cannot be combined" in capsys.readouterr().err
