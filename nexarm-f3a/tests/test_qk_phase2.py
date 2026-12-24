"""Queens Kiss phase 2 ("model 2"): measurement noise, base stages, replay, hand-over and residual arithmetic."""

from __future__ import annotations

import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

torch = pytest.importorskip("torch")


# ------------------------------------------------------------------------------------------ pure logic
def test_measurement_noise_fixed_and_random_levels():
    pytest.importorskip("mujoco")
    from qk_phase2_env import KingMeasurementNoise

    rng = np.random.default_rng(0)
    xy, ang = KingMeasurementNoise.fixed(0.0, 0.0).draw(rng)
    assert np.allclose(xy, 0.0) and ang == 0.0
    draws = [KingMeasurementNoise.fixed(0.010, 10.0).draw(np.random.default_rng(i)) for i in range(400)]
    sd_xy = np.std([d[0] for d in draws])
    sd_ang = math.degrees(float(np.std([d[1] for d in draws])))
    assert 0.008 < sd_xy < 0.012 and 8.0 < sd_ang < 12.0
    rand = [KingMeasurementNoise(pos_sigma_max=0.012).draw(np.random.default_rng(i))[0] for i in range(400)]
    assert np.abs(rand).max() < 0.012 * 5                      # sigma <= max, no outliers beyond 5 sigma


def test_state_replay_nstep_without_done():
    from qk_phase2_train import StateReplay

    rb = StateReplay(32, 3, 2, "cpu")
    for start, T in ((0.0, 5), (100.0, 4)):
        obs = np.array([[start + t, 0, 0] for t in range(T + 1)], dtype=np.float32)
        rb.add_episode(obs, np.zeros((T, 2)), np.arange(1, T + 1, dtype=np.float32))
    for _ in range(20):
        s, a, R, s2, disc, d = rb.sample(64, 3, 0.9)
        assert (d == 0).all() and (disc > 0).all()                   # time limit only: always bootstrap
        assert ((s2[:, 0] >= 100) == (s[:, 0] >= 100)).all()         # never crosses into the next episode
        k = (s2[:, 0] - s[:, 0]).round()
        assert ((k >= 1) & (k <= 3)).all() and torch.allclose(disc[:, 0], 0.9 ** k)


def test_mixed_batch_is_symmetric_once_online_has_data():
    from qk_phase2_train import StateReplay, mixed_batch

    demo, online = StateReplay(64, 3, 2, "cpu"), StateReplay(512, 3, 2, "cpu")
    demo.add_episode(np.zeros((11, 3), np.float32), np.zeros((10, 2)), np.zeros(10))
    s = mixed_batch(demo, online, 16, 0.5, 3, 0.99)[0]
    assert s.shape == (16, 3)                                       # demos only while online is short
    online.add_episode(np.ones((101, 3), np.float32), np.zeros((100, 2)), np.zeros(100))
    s = mixed_batch(demo, online, 16, 0.5, 3, 0.99)[0]
    assert s.shape == (16, 3) and float(s[:8].sum()) == 0.0 and float(s[8:].min()) == 1.0


def test_residual_regulariser_pulls_actor_to_zero():
    from agents import residual_policy
    from qk_phase2_train import make_agent

    torch.manual_seed(0)
    actor = residual_policy(5, 2)
    torch.nn.init.constant_(actor.mu.bias, 1.0)                         # start far from "no correction"
    agent = make_agent(8, 2, actor, res_reg=5.0, init_alpha=1e-4)
    s = torch.randn(64, 8)
    batch = (s, torch.zeros(64, 2), torch.zeros(64, 1), s, torch.full((64, 1), 0.9), torch.zeros(64, 1))
    before = float(torch.tanh(actor(s[:, :5])[0]).abs().mean().detach())
    for _ in range(300):
        stats = agent.update(batch, train_actor=True)
    after = float(torch.tanh(actor(s[:, :5])[0]).abs().mean().detach())
    assert "res_reg" in stats and after < 0.5 * before
    plain = make_agent(8, 2, residual_policy(5, 2), res_reg=0.0)
    assert "res_reg" not in plain.update(batch, train_actor=True)       # 0 = the unchanged SACAgent update


@pytest.fixture
def measurement_runner():
    pytest.importorskip("cv2")
    from qk_pipeline import QKPipelineRunner
    from vision.inference import ImageProvider, KingPoseEstimate

    pose = KingPoseEstimate(
        True, "lying", (), (), .95, 1., grasp_xyz_m=(.04, -.28, .034), axis_xy=(1., 0.), angle_deg=0.,
        position_uncertainty_mm=2., angle_uncertainty_deg=3., surface="board",
    )

    class Provider(ImageProvider):
        def predict(self, rgb):
            marker = int(rgb[0, 0, 0])
            self.calls.append(marker)
            if marker == 0:
                return replace(pose, state="standing", rejection_reason="standing")
            return pose

    runner = object.__new__(QKPipelineRunner)
    runner.provider = Provider()
    runner.provider.calls = []
    runner._prefetched = []
    runner.bursts = 0
    runner.on_measurement_frame = None
    return runner


@pytest.mark.parametrize("markers,calibrated,reason", [
    ([1, 2, 3, 4], True, None),
    ([1, 2, 3, 0], True, "standing"),
    ([1, 2, 3, 4], False, "calibration"),
    ([1, 0, 3, 4], True, "settling"),
    ([1, 2, 3, 3], True, "duplicate_or_timestamp"),
    ([1, 0, 3, 4, 5, 6], True, None),
])
def test_optimized_burst_matches_chronological_gate(measurement_runner, markers, calibrated, reason):
    runner = measurement_runner
    burst = [(i * .1, np.full((480, 640, 3), marker, np.uint8)) for i, marker in enumerate(markers)]
    for t, frame in burst:
        expected = runner.provider(frame, t, calibrated)
    runner.provider.calls.clear()
    published = []
    runner.on_measurement_frame = lambda rgb, pose, n, i, total, grid, ok: published.append((i, int(rgb[0, 0, 0])))
    result = runner._evaluate_burst(burst, 1., calibrated)
    assert result == expected and result.rejection_reason == reason
    if reason in ("standing", "calibration"):
        assert runner.provider.calls == [markers[-1]]
        assert published == [(len(markers), markers[-1])]
    else:
        assert published == list(enumerate(markers, 1))


def test_capture_overlaps_inference_and_discards_frames_after_a_gap(measurement_runner):
    runner = measurement_runner
    runner.frames = []
    runner.stage = "measure"
    runner.events = []
    runner.park = None
    runner.cam = runner.provider.cam
    runner.calibration_accepted = True
    runner.grid_max_px = 3.
    runner._grid_residual = lambda frame, cam: 1.
    planned = []
    runner._plan = lambda point, axis: planned.append(point)
    with ThreadPoolExecutor(max_workers=1) as runner._worker:
        for t, marker in [(0., 0), (.3, 1), (.35, 1), (.41, 2), (.52, 3), (.63, 4)]:
            runner._measure(np.full((480, 640, 3), marker, np.uint8), t)
            if runner._prefetched:
                runner._prefetched[-1][1].result(timeout=2)
    assert runner.provider.calls == [0, 1, 2, 3, 4]
    assert len(planned) == 1 and runner.measurement["valid"]
    assert not runner._prefetched


def test_return_move_arrives_when_the_real_wrist_stops_early(measurement_runner):
    """qk3_rlpush_01 (2026-12-24): target 97.6 deg, the wrist stopped at 91.5 and the run was aborted."""
    from qk_pipeline import WRIST_REACH_DEG

    runner = measurement_runner
    runner.low, runner.high = np.full(6, -110.), np.full(6, 110.)
    runner.frames, runner.events, runner._worker = [], [], None
    runner.stage, runner.park = "measure", np.array([.53, 37.01, -86.15, -14.15, 4.04])
    runner.cmd = np.array([2.25, -35.49, 44.92, 97.58, -12.77, 4.78])
    runner.sent = np.r_[runner.park, 4.78]
    runner.cam, runner.calibration_accepted, runner.grid_max_px = runner.provider.cam, True, 3.
    runner._grid_residual = lambda frame, cam: 1.
    planned = []
    runner._sync = lambda measured: None
    runner._plan = lambda point, axis: planned.append(point)
    for t, marker in [(.3, 1), (.41, 2), (.52, 3), (.63, 4)]:
        runner._measure(np.full((480, 640, 3), marker, np.uint8), t)
    assert runner.stage == "park_back" and runner.cmd[3] == runner.move["target"][3] == WRIST_REACH_DEG
    stuck = [2.11, -36.40, 42.73, 91.48, -12.84, 4.76]
    for _ in range(100):
        if runner.move is None or runner.stage == "abort":
            break
        runner._move_step(stuck)
    assert runner.stage != "abort" and len(planned) == 1


# ------------------------------------------------------------------------------------------ simulator
@pytest.fixture(scope="module")
def p2env():
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from qk_env import QK_TASK_FILE, QK_TRACKS_FILE

    if not (QK_TASK_FILE.is_file() and QK_TRACKS_FILE.is_file()):
        pytest.skip("qk_task.json / qk_tracks.npz missing")
    from qk_phase2_env import KingMeasurementNoise, Phase2Env

    env = Phase2Env(randomize=True, seed=0, noise=KingMeasurementNoise.fixed(0.006, 8.0))
    yield env
    env.close()


def test_handover_after_phase1(p2env):
    from qk_phase2_env import ACTOR_DIM, PRIV_DIM, STAGES

    p2env.env.rng = np.random.default_rng([4242, 0])
    o = p2env.reset()
    assert o.shape == (ACTOR_DIM + PRIV_DIM,) and np.isfinite(o).all()
    assert p2env.phase1_ok and p2env.env.checker.phase1_done()
    assert p2env.t0 == p2env.env.t and p2env.t0 >= 60
    assert p2env.base.measured is None                               # the King is measured once it lies still
    stage = o[ACTOR_DIM - len(STAGES):ACTOR_DIM]
    assert stage.sum() == 1.0 and STAGES[int(np.argmax(stage))] == "lift"
    assert np.allclose(o[12 + 1:12 + 2 + 7], 0.0)                    # no measurement features yet


def test_zero_residual_executes_base_and_measures_once(p2env):
    from qk_phase2_env import ACTOR_DIM

    p2env.env.rng = np.random.default_rng([4242, 1])
    p2env.reset()
    measured, seen = None, set()
    for _ in range(80):
        base = p2env.base_step
        cmd_before = p2env.env.cmd.copy()
        o, r, done, info = p2env.step(np.zeros(6))
        expected = np.clip(cmd_before + np.clip(base, -1, 1) * p2env.env.max_delta, p2env.env.low, p2env.env.high)
        assert np.allclose(p2env.env.cmd, expected)
        seen.add(info["stage"])
        if p2env.base.measured is not None:
            if measured is None:
                measured = [x.copy() for x in p2env.base.measured]
                true_pt = p2env.base.true_at_measure[0]
                assert np.allclose(measured[0][:2] - true_pt[:2], p2env.base.error_xy)
                assert o[13] == 1.0 and np.allclose(o[14:16], measured[0][:2] / 0.3, atol=1e-5)
            assert all(np.allclose(a, b) for a, b in zip(p2env.base.measured, measured))   # frozen
        assert o[ACTOR_DIM:].shape == (12,)
        if done:
            break
    assert measured is not None and {"lift", "down0"} <= seen


def test_residual_for_inverts_step(p2env):
    p2env.env.rng = np.random.default_rng([4242, 2])
    p2env.reset()
    rng = np.random.default_rng(0)
    for _ in range(15):
        desired = np.clip(p2env.base_step + rng.normal(0.0, 0.05, 6), -1, 1)
        r = p2env.residual_for(desired)
        cmd_before = p2env.env.cmd.copy()
        p2env.step(r)
        expected = np.clip(cmd_before + desired * p2env.env.max_delta, p2env.env.low, p2env.env.high)
        assert np.allclose(p2env.env.cmd, expected, atol=1e-9)


# ------------------------------------------------------------------------------------------ real toss
def test_extract_real_toss_from_synthetic_recording():
    sys.path.insert(0, str(RL_DIR.parent / "tools"))
    from extract_qk_tosses import extract

    n = 330
    t = np.arange(n) / 30.0
    a = np.zeros((n, 6))
    a[:, 5] = 100.0                                           # rest pose: gripper closed at the start
    a[30:90, 5] = 0.0                                         # open at 1.0 s, grasp at 3.0 s
    a[:, 1] = np.where(t < 5.0, 20.0 * t, 100.0)              # wind-up, standstill from 5.0 s ...
    a[180:, 1] = 100.0 - 200.0 * (t[180:] - 6.0)              # ... throw from 6.0 s
    a[195:300, 5] = 0.0                                       # release at 6.5 s, closed again at rest
    toss = extract(a)
    assert toss is not None and toss["close_s"] == 3.0 and toss["release_s"] == 6.5
    assert 5.4 <= toss["windup_s"] <= 6.0 and toss["windup"][1] == 100.0
    throw = np.asarray(toss["throw"])
    w = int(round(toss["windup_s"] * 30))
    assert np.allclose(throw, a[w + 3:w + 3 * (len(throw) + 1):3])  # 10 Hz grid anchored at the wind-up
    assert throw[toss["release_step"], 5] < 50 <= throw[toss["release_step"] - 1, 5]
    dropped = a.copy()
    dropped[120:150, 5] = 0.0                                 # first grasp released at standstill, re-grasped
    again = extract(dropped)
    assert again is not None and again["close_s"] == 5.0 and again["release_s"] == 6.5
    still = a.copy()
    still[180:, 1] = 100.0                                    # no throw at all
    assert extract(still) is None


@pytest.fixture(scope="module")
def p2real():
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from qk_env import QK_TASK_FILE, QK_TRACKS_FILE
    from qk_phase2_env import REAL_TOSS_FILE, KingMeasurementNoise, Phase2Env

    if not (QK_TASK_FILE.is_file() and QK_TRACKS_FILE.is_file() and REAL_TOSS_FILE.is_file()):
        pytest.skip("qk_task.json / qk_tracks.npz / qk_real_tosses.json missing")
    env = Phase2Env(randomize=True, seed=0, noise=KingMeasurementNoise.fixed(0.0, 0.0), toss="real", toss_id=0)
    yield env
    env.close()


def test_real_toss_replays_recorded_throw_with_raised_limit(p2real):
    from qk_phase2_env import FAST_STAGES

    md0 = p2real._max_delta.copy()
    toss = p2real.base.tosses[0]
    p2real.env.rng = np.random.default_rng([4242, 3])
    p2real.reset()
    stages, throw_cmds = [], []
    done = False
    while not done:
        fast = p2real.base.fast()
        target = p2real.base.plan[0] if p2real.base.mode == "pick" else None
        assert np.allclose(p2real.env.max_delta, md0 * (p2real.toss_speed_scale if fast else 1.0))
        o, r, done, info = p2real.step(np.zeros(6))
        stages.append(info["stage"])
        if fast:
            assert target.name in FAST_STAGES
            assert np.allclose(p2real.env.cmd[:5], target.q, atol=1e-6)   # each recorded step is reached
            throw_cmds.append(p2real.env.cmd.copy())
    assert info["toss_used"] == 0 and not info["abort"]
    order = [s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]]
    assert order[-4:] == ["windup", "swing", "release", "hold"]
    assert len(throw_cmds) == len(toss["throw"])
    assert np.allclose(np.asarray(throw_cmds)[:, :5], np.asarray(toss["throw"])[:, :5], atol=1e-6)
    assert np.allclose(p2real.env.max_delta, md0)              # back to the normal limit after the throw


def test_grip_delay_holds_back_only_the_gripper_command():
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from qk_env import QK_TASK_FILE, QK_TRACKS_FILE
    from qk_phase2_env import Phase2Env
    from sim import KEYS

    if not (QK_TASK_FILE.is_file() and QK_TRACKS_FILE.is_file()):
        pytest.skip("qk_task.json / qk_tracks.npz missing")
    env = Phase2Env(randomize=False, seed=0)
    try:
        robot = env.env.robot
        assert env.grip_delay_frames == 0 and "send_action" not in vars(robot)   # default: physics untouched
        sent = []
        robot.send_action = lambda action, **kw: sent.append(dict(action))
        env.grip_delay = 2                                                      # the current episode's delay
        env._delay_gripper_command()
        for i in range(5):
            robot.send_action({k: float(10 * i + j) for j, k in enumerate(KEYS)}, on_substep=None)
        assert [a[KEYS[5]] for a in sent] == [5.0, 5.0, 5.0, 15.0, 25.0]      # frame t gets the target of t - 2
        assert [a[KEYS[0]] for a in sent] == [0.0, 10.0, 20.0, 30.0, 40.0]    # arm not delayed
        env._grip_fifo.clear()                                                 # what reset() does per attempt
        robot.send_action({k: 99.0 for k in KEYS})
        assert sent[-1][KEYS[5]] == 99.0
        with pytest.raises(ValueError):
            Phase2Env(randomize=False, seed=0, grip_delay_frames=-1)
    finally:
        env.close()


def test_grip_delay_range_draws_one_delay_per_episode():
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from qk_env import QK_TASK_FILE, QK_TRACKS_FILE
    from qk_phase2_env import ACTOR_DIM, PRIV_DIM, Phase2Env

    if not (QK_TASK_FILE.is_file() and QK_TRACKS_FILE.is_file()):
        pytest.skip("qk_task.json / qk_tracks.npz missing")
    with pytest.raises(ValueError):
        Phase2Env(randomize=False, seed=0, grip_delay_range=(3, 1))
    with pytest.raises(ValueError):
        Phase2Env(randomize=False, seed=0, grip_delay_frames=2, grip_delay_range=(0, 6))
    env = Phase2Env(randomize=False, seed=0, grip_delay_range=(0, 6))
    try:
        assert env.priv_dim == PRIV_DIM + 1 and env.obs_dim == ACTOR_DIM + PRIV_DIM + 1
        assert "send_action" in vars(env.env.robot)                  # the FIFO is in place for every episode
        seen = []
        for k in range(3):
            env.env.rng = np.random.default_rng([777, k])
            o = env.reset()
            assert 0 <= env.grip_delay <= 6 and o.shape == (env.obs_dim,)
            assert o[-1] == pytest.approx(env.grip_delay / 6)        # the critic sees the drawn delay
            o, _, _, info = env.step(np.zeros(6))
            assert info["grip_delay_frames"] == env.grip_delay
            seen.append(env.grip_delay)
        env.env.rng = np.random.default_rng([777, 0])
        env.reset()
        assert env.grip_delay == seen[0]                             # same scenario, same delay
    finally:
        env.close()


def test_sweep_file_names_and_no_overwrite(tmp_path):
    import argparse

    pytest.importorskip("mujoco")

    from qk_phase2_train import grip_tag, refuse_existing_file, refuse_existing_run, toss_kwargs

    assert grip_tag({"grip_delay_frames": 0}) == ""                  # the names of all earlier results
    assert grip_tag({"grip_delay_frames": 6}) == "_grip6"
    assert grip_tag({"grip_delay_frames": 0, "grip_delay_range": [0, 6]}) == "_griprand0-6"
    ns = argparse.Namespace(toss=None, toss_speed_scale=None, grip_delay_frames=None, grip_delay_range=(0, 6))
    assert toss_kwargs(ns)["grip_delay_range"] == [0, 6] and toss_kwargs(ns)["grip_delay_frames"] == 0
    with pytest.raises(SystemExit):
        toss_kwargs(argparse.Namespace(toss=None, toss_speed_scale=None, grip_delay_frames=3, grip_delay_range=(0, 6)))

    run = tmp_path / "seed0"
    refuse_existing_run(run, overwrite=False)                        # new directory: fine
    run.mkdir()
    refuse_existing_run(run, overwrite=False)                        # empty directory: fine
    (run / "policy.pt").write_bytes(b"x")
    with pytest.raises(SystemExit):
        refuse_existing_run(run, overwrite=False)
    refuse_existing_run(run, overwrite=True)
    with pytest.raises(SystemExit):
        refuse_existing_file(run / "policy.pt", overwrite=False)
    refuse_existing_file(run / "policy_sweep200_grip6.json", overwrite=False)


@pytest.mark.parametrize("x_mm, y_mm, angle_deg, was_aligned", [
    (-71.9, -317.3, 111.4, True),    # qk3_park_17: grasped
    (-94.5, -354.3, 127.8, False),   # qk3_park_16: jaws were 69 deg off, closed empty
    (69.0, -378.0, 36.6, False),     # qk3_park_13
])
def test_pick_plan_turns_jaws_across_a_far_king(monkeypatch, x_mm, y_mm, angle_deg, was_aligned):
    """Beyond ~36 cm the IK drops the vertical gripper; the jaws must still close across the King."""
    pytest.importorskip("mujoco")
    from qk_env import QueensKissEnv
    from qk_expert import QKScriptedExpert, QKTracks

    env = QueensKissEnv(randomize=False, render_images=False)
    try:
        expert = QKScriptedExpert(env, QKTracks())
        a = math.radians(angle_deg)
        axis = np.array([math.cos(a), math.sin(a), 0.0])
        point = np.array([x_mm / 1000, y_mm / 1000, env.checker.surface_z + 0.013])
        monkeypatch.setattr(expert, "_king", lambda: (point, axis))

        def plan(aligned: bool):
            monkeypatch.setattr(QKScriptedExpert, "ALIGN_ROLL_FALLBACK", aligned)
            env.cmd = np.array([3.0, -36.0, 37.0, 87.0, -14.0, 0.0])
            assert expert._plan_king()
            q = expert.plan[2].q.copy()
            return q, expert._jaw_error_deg(q, np.array([-axis[1], axis[0]]))

        q_old, old = plan(False)
        q_new, new = plan(True)
        assert new < 5.0
        assert (env.low[:5] <= q_new).all() and (q_new <= env.high[:5]).all()
        env._set_arm(np.r_[q_new, 0.0])
        import mujoco
        mujoco.mj_forward(env.robot.model, env.robot.data)
        assert np.linalg.norm(expert._pinch() - expert.plan[2].xyz) < 0.004
        if was_aligned:
            assert np.allclose(q_old, q_new)      # plans that were fine stay identical
        else:
            assert old > 30.0
    finally:
        env.close()
