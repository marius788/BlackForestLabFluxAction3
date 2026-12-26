"""Queens Kiss for free squares: environment, computed tracks, goal policy and runtime."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import common  # noqa: E402,F401
import qk_goal_tracks as gt  # noqa: E402

BEFORE = "c1119ab"            # last commit with the squares fixed to d5 and e5
ALL_PAIRS = gt.TRAIN_PAIRS + gt.TEST_PAIRS


@pytest.fixture(scope="module")
def planner():
    return gt.GoalPlanner()


# ------------------------------------------------------------------------------------------ squares
def test_pair_spelling():
    for text in ("d4c5", "D4-c5", "d4,c5", "d4 -> c5", ("d4", "c5")):
        assert gt.split_pair(text) == ("d4", "c5")
    for wrong in ("d4d4", "d4", "d9e5", "d2e5", "e5g1"):
        with pytest.raises(ValueError):
            gt.split_pair(wrong)


def test_training_and_test_pairs_are_separate():
    assert len(gt.TRAIN_PAIRS) == 8 and not set(gt.TRAIN_PAIRS) & set(gt.TEST_PAIRS)
    assert set(gt.TEST_PAIRS) == {"d4c5", "b4d4", "c6c4", "d3e4", "c2c4"}


# ------------------------------------------------------------------------------------------ computed tracks
@pytest.mark.parametrize("pair", ALL_PAIRS)
def test_track_can_be_driven(planner, pair):
    track = planner.plan(pair)
    assert track.ok, track.problems
    rows, arm = track.rows, planner.arm
    np.testing.assert_allclose(rows[0], planner.home)
    assert rows[1:, 3].max() <= gt.WRIST_LIMIT_DEG
    assert (rows[1:] >= planner.low - 1e-9).all() and (rows[1:] <= planner.high + 1e-9).all()
    assert (np.abs(np.diff(rows[:, :5], axis=0)) <= planner.max_delta[:5] + 1e-9).all()

    point, up, _ = arm.fk(rows)
    steps, p = track.info["steps"], planner.p
    grip, still = steps["grip"], track.release
    np.testing.assert_allclose(point[grip + 1], [*arm.square(pair[:2]), p.grasp], atol=0.6)       # on the Queen
    away = planner.push_direction(arm.square(pair[2:]))
    np.testing.assert_allclose(point[still], [*(arm.square(pair[2:]) - p.place_off * away), p.place], atol=0.6)
    lean = arm.lean(point, up)
    assert abs(lean[still] - lean[grip + 1] - p.place_lean) < 0.6                                 # she ends upright
    assert (rows[grip + 1:steps["open"] + 1, 5] == 100.0).all() and rows[track.release + 1, 5] == p.open_to
    # The swing crosses the King from the arm side.
    a, b = track.push
    along = (point[a:b + 1, :2] - arm.square(pair[2:])) @ away
    assert along[0] < -20 and along[-1] > 30

    # No pauses: outside gripping and opening the arm always moves.
    moving = np.abs(np.diff(rows[:, :5], axis=0)).max(1) > 1e-3
    allowed = {"grip", "settle", "open"}
    names = sorted(steps, key=steps.get)
    for name, nxt in zip(names, [*names[1:], None]):
        if name not in allowed:
            assert moving[steps[name]:steps[nxt] if nxt else None].all(), name
    assert track.info["length"] <= 90


def test_track_starts_at_any_pose_and_follows_shifts(planner):
    start = json.loads(gt.GOAL_TASK_FILE.read_text(encoding="utf-8"))["start_poses"][5]
    base = planner.plan("d4c5", start)
    assert base.ok and np.allclose(base.rows[0], np.clip(start, planner.low, planner.high))
    moved = planner.plan("d4c5", start, board=(6.0, -4.0), queen_off=(1.0, 2.0), king_off=(-2.0, 0.0), like=base)
    assert moved.rows.shape == base.rows.shape and moved.release == base.release and moved.push == base.push
    a, b = (planner.arm.fk(t.rows)[0] for t in (base, moved))
    grip = base.info["steps"]["grip"] + 1
    np.testing.assert_allclose(b[grip] - a[grip], [7.0, -2.0, 0.0], atol=0.2)
    np.testing.assert_allclose(b[base.release] - a[base.release], [6.0, -4.0, 0.0], atol=0.2)
    np.testing.assert_allclose(b[base.push[0]] - a[base.push[0]], [4.0, -4.0, 0.0], atol=0.2)


def test_unreachable_pairs_say_why(planner):
    for pair in ("d5h8", "a1h8"):
        track = planner.plan(pair)
        assert not track.ok and track.problems[0]


def test_reachable_list_matches_the_planner(planner):
    listed = json.loads(gt.REACHABLE_FILE.read_text(encoding="utf-8"))
    assert set(ALL_PAIRS) <= set(listed["ok"]) and not set(listed["ok"]) & set(listed["not"])
    assert len(listed["ok"]) + len(listed["not"]) == 61 * 60
    rng = np.random.default_rng(0)
    for pair in [*rng.choice(listed["ok"], 5), *rng.choice(list(listed["not"]), 5)]:
        assert planner.plan(str(pair)).ok == (pair in listed["ok"]), pair


def test_common_clock_gives_every_pair_the_same_timing(planner):
    clock = gt.GoalPlanner(clock=gt.CLOCK)
    sets = json.loads(gt.FREE_PAIRS_FILE.read_text(encoding="utf-8"))
    assert sets["clock"] == gt.CLOCK and [len(sets[k]) for k in ("demo", "practice", "new")] == [200, 1462, 200]
    known, new = set(sets["demo"] + sets["practice"]), set(sets["new"])
    assert len(known) == 1662 and not known & new and not (known | new) & set(gt.TEST_PAIRS) and set(gt.TRAIN_PAIRS) <= known
    timing = set()
    for pair in (*gt.TEST_PAIRS, *sets["demo"][:5], *sets["practice"][:5], *sets["new"][:5]):
        for board in ((0.0, 8.0), (8.0, 17.0), (-8.0, -1.0)):
            plan = clock.plan(pair, board=board)
            assert plan.ok, (pair, board, plan.problems)
            timing.add((len(plan.rows), plan.push, plan.release, plan.hold))
    assert len(timing) == 1
    own, slow = planner.plan("d4c5"), clock.plan("d4c5")           # same way, other timing
    assert len(own.rows) < len(slow.rows) and own.info["choice"] == slow.info["choice"]
    np.testing.assert_allclose(own.rows[slice(*own.push)], slow.rows[slice(*slow.push)], atol=1e-6)
    reachable = json.loads(gt.REACHABLE_FILE.read_text(encoding="utf-8"))["ok"]
    late = [p for p in reachable[::60] if any("common clock" in x for x in clock.plan(p).problems)]
    assert late and all(planner.plan(p).ok for p in late)


def test_goal_tracks_look_like_recorded_tracks(planner):
    tracks = gt.GoalTracks(planner)
    i = tracks.set(planner.plan("c5e5"))
    rows = tracks.plans[i].rows
    assert len(tracks) == 1 and tracks.release[i] == tracks.plans[i].release
    np.testing.assert_allclose(tracks.tracks[i][::gt.FRAME_STRIDE], rows)
    for t in (0, 20, len(rows) + 50):
        np.testing.assert_allclose(tracks.command(i, t), rows[min(t + 1, len(rows) - 1)])


# ------------------------------------------------------------------------------------------ MuJoCo
@pytest.fixture(scope="module")
def env():
    pytest.importorskip("mujoco")
    from qk_env import QueensKissEnv

    e = QueensKissEnv(randomize=False, render_images=False, seed=0)
    yield e
    e.close()


@pytest.fixture(scope="module")
def old_module():
    """rl/qk_env.py as it was before the squares became parameters."""
    pytest.importorskip("mujoco")
    old = subprocess.run(["git", "show", f"{BEFORE}:./qk_env.py"], cwd=RL_DIR, capture_output=True)
    if old.returncode:
        pytest.skip("git history is not available here")
    module = types.ModuleType("qk_env_before")
    module.__file__ = str(RL_DIR / "qk_env.py")
    exec(compile(old.stdout.decode("utf-8"), "qk_env_before.py", "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("scene", ["default", "real"])
def test_default_squares_compute_exactly_as_before(old_module, scene):
    import qk_env
    from qk_expert import QKTracks

    assert "queen_square" not in Path(old_module.__file__).name and not hasattr(old_module, "QUEEN_SQUARE")
    track = QKTracks().tracks[11][::3]
    runs = []
    for module, kwargs in ((old_module, {}), (qk_env, {}), (qk_env, {"queen_square": "d5", "king_square": "e5"})):
        e = module.QueensKissEnv(render_images=False, seed=3, dr=module.DR_SCENES[scene])
        e.rng = np.random.default_rng([5, 1])
        rows = [np.r_[e.reset(**kwargs), 0.0, e.robot.data.qpos]]
        for t in range(110):
            action = np.clip((track[min(t + 1, len(track) - 1)] - e.cmd) / e.max_delta, -1.0, 1.0)
            obs, reward, _, info = e.step(action)
            rows.append(np.r_[obs, reward, e.robot.data.qpos])
        runs.append((np.array(rows), e.checker.result(), info["failed_checks"]))
        e.close()
    assert runs[0][1]["king_lift_mm"] > 5             # the King really was hit
    for rows, result, failed in runs[1:]:
        assert np.array_equal(rows, runs[0][0]) and result == runs[0][1] and failed == runs[0][2]


def test_pieces_and_checks_follow_the_squares(env):
    from sim import square_to_world_xyz

    for queen, king in (("d4", "c5"), ("b4", "d4"), ("d5", "e5")):
        env.reset(queen_square=queen, king_square=king)
        c = env.checker
        for body, square in ((c.queen, queen), (c.king, king)):
            np.testing.assert_allclose(body.xpos[:2], square_to_world_xyz(square, env.board)[:2], atol=5e-4)
        assert (c.queen_square, c.king_square) == (queen, king) == tuple(
            env.episode_params[k] for k in ("queen_square", "king_square"))
        result = c.result()
        expected = 1000 * np.linalg.norm(np.subtract(square_to_world_xyz(queen, env.board),
                                                     square_to_world_xyz(king, env.board))[:2])
        assert result["queen_e5_error_mm"] == pytest.approx(expected, abs=0.6)
        assert not c.phase1_done() and not c.checks()["king_toppled"]


def test_reward_pulls_the_queen_to_the_kings_square(env):
    env.reset(queen_square="d4", king_square="c5")
    before, start, goal = env._potential(), env.checker.start_xyz, env.checker.goal_xyz
    d = env.robot.data
    import mujoco

    env._shift_piece_xy("w_queen_d1", *(0.5 * (goal - start)[:2]))
    mujoco.mj_forward(env.robot.model, d)
    half = env._potential()
    env._shift_piece_xy("w_queen_d1", *(-1.0 * (goal - start)[:2]))
    mujoco.mj_forward(env.robot.model, d)
    assert half > before > env._potential()


def test_wrong_squares_are_refused(env):
    for queen, king in (("d5", "d5"), ("d2", "e5"), ("d5", "g1"), ("g3", "e5")):
        with pytest.raises(ValueError):
            env.reset(queen_square=queen, king_square=king)


def test_kinematics_match_mujoco(env, planner):
    import mujoco

    rng, arm, d = np.random.default_rng(1), planner.arm, mujoco.MjData(env.robot.model)
    limits = np.sort([env.robot.from_sim([*env.robot.limits[:5, j], 0.0])[:5] for j in (0, 1)], axis=0)
    q = rng.uniform(np.maximum(planner.low[:5], limits[0]), np.minimum(planner.high[:5], limits[1]), (200, 5))
    point, up, jaw = arm.fk(q)
    base = [0.0, 0.0, 1000 * env.board["surface_z"]]
    for i, pose in enumerate(q):
        d.qpos[env._arm_qadr] = env.robot.to_sim([*pose, 0.0])[:5]
        mujoco.mj_kinematics(env.robot.model, d)
        rot = d.xmat[env._link6].reshape(3, 3)
        assert np.linalg.norm(1000 * d.site_xpos[env._pinch] - base - point[i]) < 1.0
        assert rot[:, 1] @ up[i] > 0.99999 and rot[:, 0] @ jaw[i] > 0.99999
    from sim import square_to_world_xyz

    for s in gt.SQUARES:
        np.testing.assert_allclose(arm.square(s), 1000 * np.asarray(square_to_world_xyz(s, env.board))[:2], atol=1e-6)


# ------------------------------------------------------------------------------------------ goal environment and runtime
def goal_env(**kwargs):
    pytest.importorskip("mujoco")
    from qk_goal_env import GoalQueensKissEnv

    return GoalQueensKissEnv(ALL_PAIRS, **{"scene": "default", "render_images": False, "seed": 0, **kwargs})


def test_network_input_names_the_pair():
    from qk_goal_env import goal_features

    np.testing.assert_allclose(goal_features("a1h8"), [-1, -1, 1, 1])
    assert len({tuple(goal_features(p)) for p in ALL_PAIRS}) == len(ALL_PAIRS)
    env = goal_env()
    try:
        for pair in ("d4c5", "c6c4"):
            obs = env.reset(pair)
            assert env.prop_dim == 23 and obs.shape == (23,)
            np.testing.assert_allclose(obs[-4:], goal_features(pair))
            assert (env.env.checker.queen_square, env.env.checker.king_square) == (pair[:2], pair[2:])
    finally:
        env.close()


def test_network_without_a_track_reads_a_clock_and_old_pictures_in_the_swing():
    from qk_goal_env import clock_features, goal_features

    assert min(np.abs(clock_features(a) - clock_features(b)).max() for a in range(118) for b in range(a)) > 0.02
    env = goal_env(track=False)
    try:
        seen = [env.reset("c6c4")]
        assert env.prop_dim == 29 and env.plan.push == (92, 94)
        for t in range(96):
            np.testing.assert_allclose(seen[-1][13:], [*clock_features(t), *goal_features("c6c4")], atol=1e-6)
            seen.append(env.step(np.clip((env.plan.rows[t + 1] - env.cmd) / env.max_delta, -1, 1))[0])
        np.testing.assert_array_equal(seen[93][:6], seen[92][:6])           # measured joints stay, the command goes on
        assert np.abs(seen[93][6:12] - seen[92][6:12]).max() > 0.1 and np.abs(seen[94][:6] - seen[93][:6]).max() > 0.1
        full, half = np.ones(6), np.full(6, -0.5)                           # the action is the plain command step
        for action in (half, full):
            before = env.cmd.copy()
            env.step(action)
            np.testing.assert_allclose(env.cmd, np.clip(before + action * env.max_delta, env.env.low, env.env.high))
    finally:
        env.close()


def test_simulation_waits_like_the_real_arm_but_not_inside_the_swing():
    env = goal_env(randomize=False, pause=(1, 2))
    try:
        env.reset("d4c5", start_state=env.planner.home)
        (a, b), clock, seconds = env.plan.push, env.env.robot.data, []
        for t in range(b + 2):
            before = clock.time
            env.step(np.zeros(6))
            seconds.append(clock.time - before)
        expected = [0.1 if t == 0 or a < t < b else 0.1 + 2 / 30 for t in range(b + 2)]
        np.testing.assert_allclose(seconds, expected, atol=1e-4)
        assert b - a == 2
    finally:
        env.close()


def test_expert_knocks_the_king_over_and_places_the_queen():
    from qk_goal_env import ExpertPolicy

    env = goal_env(randomize=False)
    try:
        for pair in ("d4c5", "c5e5"):
            obs, expert, done = env.reset(pair, start_state=env.planner.home), ExpertPolicy(env), False
            while not done:
                obs, _, done, info = env.step(expert.act(obs))
            result = env.env.checker.result()
            assert info["success"] and env.env.checker.king_was_toppled and result["queen_e5_error_mm"] < 8, pair
    finally:
        env.close()


SCENE_IMAGE = np.random.default_rng(3).integers(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.mark.parametrize("track", [True, False])
def test_runner_sends_what_the_simulation_does(tmp_path, monkeypatch, track):
    """Same network, same start: observations and 30 Hz commands are equal, the swing comes in one plan."""
    torch = pytest.importorskip("torch")
    import qk_goal_runtime
    from qk_goal_runtime import QKGoalPolicyRunner
    from qk_vision_models import residual_policy, save_policy

    env = goal_env(randomize=False, track=track)
    inner = env.env
    torch.manual_seed(0)
    policy = residual_policy(23 if track else 29, sigma=0.2)
    torch.nn.init.normal_(policy.mu.weight, 0.0, 0.3)              # a residual that really moves
    monkeypatch.setattr(qk_goal_runtime, "MAX_OFF_MM", np.inf)     # without a track it drives anywhere
    save_policy(policy, tmp_path / "p.pt", kind="goal", track=track, board_mm=list(env.board_mm))
    runner = QKGoalPolicyRunner(tmp_path / "p.pt")
    try:
        prop = env.reset("d4c5", start_state=inner.task["start_poses"][4])
        runner.reset(inner.cmd, "d4c5")
        assert runner.ctrl.split == env.ctrl.split and runner.ctrl.swing == env.plan.push
        done, lengths = False, []
        while not done:
            measured = prop[:6] * inner.scale + inner.center       # randomize=False: no noise, no latency
            obs = runner.observation(measured, SCENE_IMAGE, SCENE_IMAGE)
            if not runner.done:                                    # after phase 1 both only hold still
                np.testing.assert_allclose(obs["prop"], prop, atol=1e-5, err_msg=f"step {inner.t}")
            action = policy.act(obs)
            commands = runner.step(measured, SCENE_IMAGE, SCENE_IMAGE)
            lengths.append(len(commands))
            for part in np.array(commands).reshape(-1, 3, 6):
                before = inner.cmd.copy()
                prop, _, done, _ = env.step(action)
                np.testing.assert_allclose(part, before + np.outer([1 / 3, 2 / 3, 1], inner.cmd - before), atol=1e-6)
                action = np.zeros(6) if track else policy.act({**obs, "prop": prop})     # with a track it is not used
        a = env.plan.push[0]
        assert lengths[a] == 6 and set(lengths[:a] + lengths[a + 1:]) == {3}
        assert runner.done and runner.step(measured, SCENE_IMAGE, SCENE_IMAGE) == [runner.cmd.tolist()] * 3
    finally:
        env.close()


def test_arm_holds_still_when_a_network_without_a_track_leaves_the_way(tmp_path, capsys):
    pytest.importorskip("mujoco")
    from qk_goal_runtime import MAX_OFF_MM, QKGoalPolicyRunner
    from qk_vision_models import residual_policy, save_policy

    save_policy(residual_policy(29), tmp_path / "p.pt", kind="goal", track=False)
    runner = QKGoalPolicyRunner(tmp_path / "p.pt")
    home, rows = runner.planner.home, runner.planner.plan("d4c5", board=runner.board_mm).rows

    def drive(actions):
        runner.policy.act = lambda obs, device: next(actions)
        runner.reset(home, "d4c5")
        sent = []
        while not runner.done:
            sent += runner.step(runner.cmd, SCENE_IMAGE, SCENE_IMAGE)
        return np.array(sent)

    good = drive(np.clip((row - runner.cmd) / runner.max_delta, -1, 1) for row in iter(rows[1:]))
    assert not runner.stopped and len(good) == 3 * runner.ctrl.split
    np.testing.assert_allclose(good[2::3, :5], rows[1:, :5], atol=1e-6)
    drive(itertools.repeat(np.array([1.0, 0, 0, 0, 0, 0])))                       # turns away from the board
    assert "arm holds still" in runner.stopped and runner.stopped in capsys.readouterr().out
    assert runner.off_track_mm() < MAX_OFF_MM and 3 < runner.t < 20
    assert runner.step(home, SCENE_IMAGE, SCENE_IMAGE) == [runner.cmd.tolist()] * 3
    runner.reset(home, "d4c5")                                                  # a new episode may move again
    assert not runner.stopped and not runner.done


def test_runner_without_a_network_drives_the_track(planner):
    pytest.importorskip("mujoco")
    from qk_goal_env import goal_board_mm
    from qk_goal_runtime import QKGoalPolicyRunner

    runner = QKGoalPolicyRunner()
    assert runner.board_mm == goal_board_mm("real_sharp") == (0.0, 8.0)
    runner.reset(planner.home, "d4c5")
    rows, sent = planner.plan("d4c5", board=runner.board_mm).rows, []
    while not runner.done:
        sent += runner.step(runner.cmd, SCENE_IMAGE, SCENE_IMAGE)
    np.testing.assert_allclose(np.array(sent[2::3])[:, :5], rows[1:, :5], atol=1e-6)       # the jaws need three steps


def test_runner_refuses_other_policies_and_unreachable_pairs(tmp_path, planner):
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    from qk_goal_runtime import QKGoalPolicyRunner
    from qk_vision_models import residual_policy, save_policy

    save_policy(residual_policy(19), tmp_path / "old.pt", kind="residual", track_ids=None)
    with pytest.raises(ValueError, match="qk_goal_train"):
        QKGoalPolicyRunner(tmp_path / "old.pt")
    runner = QKGoalPolicyRunner()
    with pytest.raises(ValueError, match="d5h8: "):
        runner.reset(planner.home, "d5h8")
    with pytest.raises(RuntimeError):                              # and no old episode goes on
        runner.step(planner.home, SCENE_IMAGE, SCENE_IMAGE)


def test_pair_comes_from_the_task_text():
    pytest.importorskip("mujoco")
    from qk_goal_runtime import pair_from_task

    for text in ("Queens Kiss d4 c5", "Queens Kiss d4c5", "queens kiss D4->C5"):
        assert pair_from_task(text) == "d4c5"
    for text in ("Queens Kiss", "Queens Kiss d4", "Queens Kiss d4 c5 e5", "Queens Kiss d4 d4", "Queens Kiss d2 e5"):
        with pytest.raises(ValueError):
            pair_from_task(text)


def test_server_answers_for_the_pair_in_the_task():
    pytest.importorskip("mujoco")
    pytest.importorskip("fastapi")
    import importlib.util

    spec = importlib.util.spec_from_file_location("f3a_server_goal", RL_DIR.parent / "cloud" / "server.py")
    server = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    model = server.QKGoalModel()
    assert "computed track only" in model.name
    commands = model.predict(server.warmup_request("Queens Kiss d4 c5", 1))
    assert len(commands) == 3 and model.runner.pair == "d4c5" and model.runner.t == 1
    model.predict(server.warmup_request("Queens Kiss d4 c5", 2))   # two frames: the episode goes on
    assert model.runner.t == 2
    model.predict(server.warmup_request("Queens Kiss c2 c4", 2))   # another pair: a new episode
    assert model.runner.pair == "c2c4" and model.runner.t == 1
    for task in ("Queens Kiss", "Queens Kiss d5 h8"):
        with pytest.raises(server.HTTPException) as refused:
            model.predict(server.warmup_request(task, 1))
        assert refused.value.status_code == 422


def test_client_limits_allow_every_track(planner):
    limits = json.loads((RL_DIR.parent / "config" / "joint_limits_qk_goal.json").read_text(encoding="utf-8"))
    low, high = np.array(list(limits["joints"].values())).T
    assert (low - 5.05 <= planner.low).all() and (high + 5.05 >= planner.high).all()        # --range-margin 5.05
    np.testing.assert_allclose(list(limits["start_pose"].values()), planner.home, atol=0.01)
    for pair in ALL_PAIRS:                                         # the swing is one plan: --chunk-arm-span 55
        track = planner.plan(pair)
        a, b = track.push
        assert np.ptp(track.rows[a:b + 1, :5], axis=0).max() < 50


def test_old_policies_still_load():
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    from qk_runtime import QKVisionPolicyRunner

    path = RL_DIR.parent / "policies" / "queens_kiss_v2" / "qk_real_sharp" / "seed2" / "policy.pt"
    if not path.is_file():
        pytest.skip("policy files are not available here")
    runner = QKVisionPolicyRunner(path)
    runner.reset([0.53, 37.01, -86.15, -14.15, 4.04, 11.42])
    assert runner.kind == "residual" and len(runner.step(runner.cmd, SCENE_IMAGE, SCENE_IMAGE)) == 3


# ------------------------------------------------------------------------------------------ evaluation and training
def test_paired_comparison_counts_single_successes():
    pytest.importorskip("mujoco")
    from qk_goal_env import paired

    def rows(*runs):
        return [{"success": ok, "queen_e5_error_mm": error} for ok, error in runs]

    text = paired("policy", rows((1, 2.0), (1, 3.0), (1, 9.0), (0, 40.0)), "track", rows((1, 5.0), (0, 30.0), (1, 8.0), (1, 4.0)))
    assert "only policy succeeds in 1, only track in 1 (p = 1.00)" in text
    assert "off by 5.5 / 6.5 mm" in text and "closer in 50%" in text
    many = paired("policy", rows(*[(1, 1.0)] * 10), "track", rows(*[(0, 9.0)] * 10))
    assert "only policy succeeds in 10, only track in 0 (p = 0.00)" in many


def test_cloning_without_a_track_also_learns_the_way_back():
    torch = pytest.importorskip("torch")
    from qk_goal_env import clock_features
    from qk_goal_train import shaken

    task = json.loads(gt.GOAL_TASK_FILE.read_text(encoding="utf-8"))
    low, high, full = (np.array(task[k]) for k in ("cmd_low", "cmd_high", "max_delta"))
    center, scale, rng = (low + high) / 2, (high - low) / 2, np.random.default_rng(0)
    cmd, target = rng.uniform(low / 3, high / 3, (500, 6)), rng.uniform(-0.5, 0.5, (500, 6)) * full
    prop = np.concatenate([(cmd - 1 - center) / scale, (cmd - center) / scale, np.tile(clock_features(7), (500, 1))], 1)
    torch.manual_seed(0)
    new, action = shaken("cpu")(*(torch.tensor(v, dtype=torch.float32) for v in (prop, target / full)))
    moved, inside = new.numpy()[:, 6:12] * scale + center, np.abs(action.numpy()) < 1
    np.testing.assert_allclose(new.numpy()[:, :6] * scale + center, moved - 1, atol=1e-4)     # the arm is there as well
    np.testing.assert_allclose(new.numpy()[:, 12:], prop[:, 12:], atol=1e-6)
    np.testing.assert_allclose((moved + action.numpy() * full)[inside], (cmd + target)[inside], atol=1e-3)
    size = np.abs((moved - cmd) / full).mean(1)
    assert np.percentile(size, 20) < 0.05 and np.percentile(size, 90) > 0.15 and inside.mean() > 0.9


def test_training_without_a_track_goes_on_from_the_clone_with_little_noise(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    torch = pytest.importorskip("torch")
    import qk_goal_env
    import qk_goal_train
    import qk_train
    from qk_vision_models import residual_policy, save_policy

    monkeypatch.setattr(qk_goal_env, "GoalEvalPool", lambda *args, **kwargs: None)
    seen = {}

    def run_sac(args, device, ids, out, env, pool, meta, actor):
        seen.update(args=args, env=env, meta=meta, actor=actor)
        env.close()

    monkeypatch.setattr(qk_train, "run_sac", run_sac)
    clones = {}
    for track, size in ((True, 23), (False, 29)):
        clones[track] = tmp_path / f"{track}.pt"
        save_policy(residual_policy(size, sigma=0.05), clones[track], kind="goal", track=track)
    common_args = ["--out-dir", str(tmp_path / "run")]
    qk_goal_train.train(["--no-track", "--init", str(clones[False]), *common_args])
    noise = torch.distributions.Normal(torch.zeros(6), 0.05).entropy().sum().item()
    assert abs(seen["args"].target_entropy - noise) < 0.01 and seen["args"].init_alpha < 0.01
    assert seen["actor"].prop_dim == seen["env"].prop_dim == 29 and len(seen["env"].pairs) == 1662
    assert seen["meta"]["track"] is False and seen["env"].planner.clock == gt.CLOCK
    qk_goal_train.train(common_args)                                       # with the track everything stays as it was
    assert seen["args"].target_entropy is None and seen["args"].init_alpha == 0.01 and seen["actor"] is None
    assert seen["env"].pairs == list(gt.TRAIN_PAIRS) and seen["env"].planner.clock is None
    for wrong in (["--no-track"], ["--no-track", "--init", str(clones[True])], ["--init", str(clones[False])]):
        with pytest.raises(SystemExit):
            qk_goal_train.train([*wrong, *common_args])


def test_practice_misleads_only_goal_and_arm_and_prefers_failed_pairs():
    import qk_goal_practice as practice

    off = np.stack([practice.mislead(np.random.default_rng(k), 0.15, 0.4, 29) for k in range(500)])
    assert off.shape == (500, 3, 29) and not off[..., 12:25].any() and not off[..., [5, 11]].any()    # clock, gripper
    assert abs(3.5 * off[..., 25:].std() - 0.15) < 0.01 and np.array_equal(off[..., :6], off[..., 6:12])
    pairs = [f"{a}{b}e{c}" for a in "abcd" for b in "1234" for c in "567"]
    rng, last = np.random.default_rng(0), {**dict.fromkeys(pairs[:40], True), pairs[0]: False}
    tries = practice.choose(rng, pairs, last, 16)
    assert len(tries) == 16 and sum(not last.get(p) for p in tries) >= 8
    assert len(practice.choose(rng, pairs, dict.fromkeys(pairs, True), 16)) == 16
    assert len(practice.choose(rng, pairs[:3], {}, 16)) == 16                # more tries than pairs


def test_practice_keeps_the_best_successes_and_draws_every_pair_equally_often():
    torch = pytest.importorskip("torch")
    import qk_goal_practice as practice

    own = practice.Successes(5, 4, (6, 2, 2), 29, 2, torch.device("cpu"))
    for value, pair, steps, error in ((1, "d4c5", 4, 9.0), (2, "d4c5", 4, 5.0), (3, "d4c5", 3, 7.0),
                                      (4, "g5e6", 6, 14.0), (5, "d4c5", 4, 8.0)):          # 6 steps: cut to 4
        own.add(pair, error, np.full((steps, 6, 2, 2), value, np.uint8), np.full((steps, 29), value, np.float32),
                np.full((steps, 6), value, np.float32))
    torch.manual_seed(0)
    img, prop, act = own.sampler()(4000)
    share = {v: float((act[:, 0] == v).float().mean()) for v in range(6)}
    assert share[0] == share[1] == share[5] == 0 and all(abs(share[v] - want) < 0.05 for v, want in ((2, 0.25), (3, 0.25), (4, 0.5)))
    assert (img[:, 0, 0, 0] == act[:, 0]).all() and (prop[:, 0] == act[:, 0]).all() and own.used == 3


def test_a_successful_try_is_kept_with_the_true_squares(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    import qk_evaluate
    import qk_goal_env
    import qk_goal_practice as practice

    env = qk_goal_env.GoalQueensKissEnv(["d4c5"], track=False)
    expert, seen = qk_goal_env.ExpertPolicy(env), []

    def act(o, device):
        seen.append(o["prop"])
        return expert.act(o)

    monkeypatch.setitem(qk_evaluate._E, "env", env)
    monkeypatch.setattr(qk_evaluate, "_policy_from_blob", lambda blob: types.SimpleNamespace(act=act))
    e = practice.try_episode((b"", 10_000, 0, "d4c5", 0.15, 0.4, 0.0))
    env.close()
    assert e["ok"] and e["error_mm"] < 10 and e["pair"] == "d4c5" and len(e["img"]) == len(e["prop"]) == len(e["act"]) == len(seen)
    goal = qk_goal_env.goal_features("d4c5")
    assert np.allclose(e["prop"][:, 25:], goal)                              # kept: where the pieces really stood
    wrong = np.array([p[25:] for p in seen]) - goal
    assert len(np.unique(wrong.round(5), axis=0)) == 3 and np.abs(wrong).max() < 0.3       # one mistake per part
    assert e["img"].dtype == np.uint8 and np.abs(e["act"]).max() <= 1.0


def test_practice_learns_from_successes_and_writes_checkpoints(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    import qk_goal_env
    import qk_goal_practice as practice
    import qk_goal_train
    from qk_vision_models import load_policy, residual_policy, save_policy

    rng, right = np.random.default_rng(0), 0.5                                # the action that works in this toy world
    demos = {"img": rng.integers(0, 255, (3, 6, 6, 84, 84), dtype=np.uint8), "prop": rng.normal(size=(3, 6, 29)),
             "act": np.zeros((3, 5, 6)), "clean": np.zeros((3, 5, 6)), "rew": np.zeros((3, 5)),
             "ok": np.array([True, True, False]), "length": np.array([5, 5, 5])}
    np.savez(tmp_path / "demos.npz", **{k: v.astype(np.float32) if v.dtype == float else v for k, v in demos.items()})
    save_policy(residual_policy(29), tmp_path / "clone.pt", kind="goal", track=False)
    asked = []

    class Pool:
        def __init__(self, workers, pairs, **kwargs):
            assert kwargs["track"] is False
            self.pool = self

        def evaluate(self, policy, episodes, seed):
            done = len(asked)
            return {"success": 0.5 + done / 100, "queen_error_mm_median": 9.0, "episodes": episodes}, []

        def imap_unordered(self, work, tasks):
            assert work is practice.try_episode
            for blob, seed, ep, pair, *_ in tasks:
                asked.append(ep)
                yield {"pair": pair, "ok": False} if ep % 4 == 0 else {
                    "pair": pair, "ok": True, "error_mm": 5.0 + ep, "img": demos["img"][0, :5], "prop": np.full((5, 29), 3.0, np.float32),
                    "act": np.full((5, 6), right, np.float32)}

        def close(self):
            pass

    monkeypatch.setattr(qk_goal_env, "GoalEvalPool", Pool)
    practice.main(["--init", str(tmp_path / "clone.pt"), "--demos", str(tmp_path / "demos.npz"), "--rounds", "3",
                   "--episodes", "8", "--updates", "25", "--batch", "16", "--lr", "0.003", "--eval-every", "1", "--pairs",
                   "d4c5", "g5e6",
                   "--out-dir", str(tmp_path / "run")])
    assert asked == list(range(24))
    policy = load_policy(tmp_path / "run" / "policy.pt")
    assert policy.meta["kind"] == "goal" and policy.meta["track"] is False and policy.meta["step"] == 24
    now = policy.act({"img": demos["img"][0, 0], "prop": np.full(29, 3.0)})
    assert np.abs(now - right).max() < 0.2                                    # untrained: 0
    assert qk_goal_train.best_checkpoint(tmp_path / "run").name == "step_000024.pt"
    assert json.loads((tmp_path / "run" / "hist.json").read_text())["hits"] == [0.75] * 3
    asked.clear()                                                             # time is up: one round, then the end
    practice.main(["--init", str(tmp_path / "clone.pt"), "--demos", str(tmp_path / "demos.npz"), "--hours", "0.000001",
                   "--episodes", "8", "--updates", "2", "--batch", "16", "--out-dir", str(tmp_path / "short")])
    assert asked == list(range(8)) and (tmp_path / "short" / "ckpt" / "step_000008.pt").is_file()
    # control run: with --share 0 the same training sees only the demos, the own successes (0.5) have no influence
    practice.main(["--init", str(tmp_path / "clone.pt"), "--demos", str(tmp_path / "demos.npz"), "--rounds", "2",
                   "--share", "0", "--episodes", "8", "--updates", "25", "--batch", "16", "--lr", "0.003",
                   "--pairs", "d4c5", "g5e6", "--out-dir", str(tmp_path / "control")])
    control = load_policy(tmp_path / "control" / "policy.pt").act({"img": demos["img"][0, 0], "prop": np.full(29, 3.0)})
    assert np.abs(control).max() < 0.2


def test_best_checkpoint_ignores_a_lucky_evaluation(tmp_path):
    from qk_goal_train import best_checkpoint

    (tmp_path / "ckpt").mkdir()
    (tmp_path / "args.json").write_text(json.dumps({"actor_delay": "20000"}), encoding="utf-8")

    def write(runs):
        for step, (success, error) in runs.items():
            summary = {"summary": {"success": success, "queen_error_mm_median": error, "episodes": 50}}
            (tmp_path / "ckpt" / f"step_{step:06d}_eval.json").write_text(json.dumps(summary), encoding="utf-8")

    write({0: (1.0, 1.0), 20000: (1.0, 1.0)})                    # the network is still untrained
    with pytest.raises(SystemExit):
        best_checkpoint(tmp_path)
    write({25000: (0.80, 5.0), 30000: (0.98, 2.0), 35000: (0.80, 5.0), 40000: (0.94, 4.0), 45000: (0.96, 3.0),
           50000: (0.94, 5.0), 55000: (0.94, 5.0)})
    assert best_checkpoint(tmp_path).name == "step_045000.pt"
    write({60000: (0.94, 2.0), 65000: (0.94, 2.0), 70000: (0.94, 2.0), 75000: (0.50, 1.0), 80000: (0.50, 1.0)})
    assert best_checkpoint(tmp_path).name == "step_065000.pt"    # as good within one episode, Queen closer


def slurm_jobs(tmp_path, *args, **env) -> list[dict]:
    """Jobs that qk_goal_submit.sh would start: a stand-in for sbatch writes them down."""
    import os
    import shutil
    import subprocess

    bash = shutil.which("bash", path=os.environ["PATH"] + (r";C:\Program Files\Git\bin" if os.name == "nt" else ""))
    if bash is None or "system32" in bash.lower():
        pytest.skip("no bash")
    (tmp_path / "nexarm-f3a/rl/slurm").mkdir(parents=True, exist_ok=True)
    (tmp_path / "jobs").unlink(missing_ok=True)
    (tmp_path / "sbatch").write_text('#!/usr/bin/env bash\necho "${QK_INIT:-}|${QK_TEST_PAIRS:-}|$*" >> "$QK_ROOT/jobs"\n'
                                     'grep -c "" "$QK_ROOT/jobs"\n', encoding="utf-8", newline="\n")
    (tmp_path / "sbatch").chmod(0o755)
    script = (RL_DIR / "slurm" / "qk_goal_submit.sh").as_posix()
    run = subprocess.run([bash, "-c", 'QK_ROOT=$(cd "$1" && pwd); export QK_ROOT PATH="$QK_ROOT:$PATH"; shift; bash "$@"',
                          "_", tmp_path.as_posix(), script, *args], capture_output=True, text=True, timeout=60,
                         env={**{k: v for k, v in os.environ.items() if not k.startswith("QK_")}, **env})
    assert run.returncode == 0, run.stderr
    lines = [line.split("|") for line in (tmp_path / "jobs").read_text(encoding="utf-8").splitlines()]
    return [{"init": a, "tests": b, "options": c.split("qk_goal.sbatch ")[0], "call": c.split("qk_goal.sbatch ")[1]}
            for a, b, c in lines]


def test_slurm_jobs_wait_for_each_other_and_use_known_options(tmp_path):
    import re

    job = (RL_DIR / "slurm" / "qk_goal.sbatch").read_text(encoding="utf-8")
    source = "".join((RL_DIR / name).read_text(encoding="utf-8")
                     for name in ("qk_goal_train.py", "qk_train.py", "qk_goal_practice.py"))
    assert "--gres=gpu:1\n" in job and "\r" not in job
    for env in ({}, {"TRACK": "no"}, {"SEEDS": "1-2", "DEMOS": "outputs/rl/qk_goal_demos.npz"}):
        for smoke in ((), ("smoke",)):
            jobs = slurm_jobs(tmp_path, *smoke, **env)
            for i, one in enumerate(jobs):
                assert i == 0 or f":{i} " in one["options"], "waits for the job before"
                assert "collect" in one["call"] or f"--array={env.get('SEEDS', '0')}%1" in one["options"]
                for flag in re.findall(r"(--[a-z-]+)", one["call"]):
                    assert f'"{flag}"' in source, flag
    with_track, alone = slurm_jobs(tmp_path), slurm_jobs(tmp_path, TRACK="no")
    assert [j["call"].split()[0] for j in with_track] == ["collect", "train", "bc"]
    assert [j["call"].split()[0] for j in alone] == ["collect", "bc", "practice"]
    assert "--steps 100000 " in with_track[1]["call"] and "--rounds 100 " in alone[2]["call"]
    assert with_track[1]["init"] == "" and alone[2]["init"] == "qk_goal_no_track_bc"          # practising starts there
    assert "QK_RUN_NAME=qk_goal_no_track_bc" in alone[1]["options"] and "afterok:2" in alone[2]["options"]
    assert with_track[1]["tests"] == "test train" and alone[2]["tests"] == "test new"
    assert all("--no-track" in j["call"] for j in alone[:2]) and not any("--no-track" in j["call"] for j in with_track)


# ------------------------------------------------------------------------------------------ report of recorded runs
@pytest.fixture
def report(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(RL_DIR.parent / "tools"))
    import qk_goal_report

    return qk_goal_report


def record_run(folder: Path, planner, pair: str, task_pair: str | None = None) -> Path:
    """What cloud/client.py writes when an ideal arm drives the computed track with the pauses of the real one."""
    import cv2

    from qk_goal_runtime import QKGoalPolicyRunner

    (folder / "ticks").mkdir(parents=True)
    cv2.imwrite(str(folder / "ticks/x.jpg"), SCENE_IMAGE)
    runner, state, now, ticks, plans = QKGoalPolicyRunner(None), planner.home.copy(), 1000.0, [], []
    runner.reset(state, pair)
    named = task_pair or pair

    def tick(plan):
        ticks.append({"tick": len(ticks) + 1, "time": now, "plan": plan, "state": list(state), "scene": "ticks/x.jpg",
                      "wrist": "ticks/x.jpg"})

    tick(0)
    while not runner.done:
        commands = runner.step(state, SCENE_IMAGE, SCENE_IMAGE)
        plans.append({"plan": len(plans) + 1, "task": f"Queens Kiss {named[:2]} {named[2:]}", "executed": True,
                      "history_ticks": [len(ticks)], "state": list(state), "commands": commands})
        now += 0.06
        for command in commands:
            now, state = now + 1 / 30, command
            tick(len(plans))
    for name, rows in (("ticks", ticks), ("plans", plans)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


def test_report_reads_push_and_network_from_a_run(tmp_path, planner, report):
    from qk_goal_runtime import NoCorrection, QKGoalPolicyRunner

    run, runner = report.Run(record_run(tmp_path / "run", planner, "d4c5")), QKGoalPolicyRunner(None)
    assert run.pair == "d4c5"
    speed, release = report.push(run, planner.arm, planner, np.asarray(runner.board_mm))
    assert 550 < speed < 900                                        # the swing has no pause
    opened = [t["time"] for t in run.ticks.values() if t["state"][5] < 45 and t["time"] > release - 0.05]
    assert opened[0] == release

    still = report.corrections(run, runner, planner.arm)
    assert set(still) == {"grasp", "push", "place"} and all(np.abs(v).max() < 1e-9 for v in still.values())

    class Pan(NoCorrection):
        def act(self, obs, device="cpu"):
            return np.array([0.5, 0, 0, 0, 0, 0])

    runner.policy = Pan()
    moved = report.corrections(run, runner, planner.arm)
    angle = np.radians(0.5 * runner.ctrl.phase1[0] * runner.max_delta[0])
    radius = np.linalg.norm(planner.arm.square("c5") + runner.board_mm - planner.arm.pan_xy)
    assert np.hypot(*moved["place"][:2]) == pytest.approx(angle * radius, rel=0.05) and abs(moved["place"][2]) < 0.1


def test_report_refuses_a_run_on_another_track(tmp_path, planner, report):
    from qk_goal_runtime import QKGoalPolicyRunner

    run = report.Run(record_run(tmp_path / "run", planner, "d4c5", "c6c4"))
    with pytest.raises(ValueError, match="not on the computed track"):
        report.corrections(run, QKGoalPolicyRunner(None), planner.arm)
