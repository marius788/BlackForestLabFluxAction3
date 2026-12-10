"""Tests for the selectively integrated FLUX-3-Action cloud client, AI Galaxy helper and server."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

NEXARM_F3A = Path(__file__).resolve().parents[1]
CLOUD_DIR = NEXARM_F3A / "cloud"


def load_module(name: str):
    spec = importlib.util.spec_from_file_location(f"f3a_cloud_{name}", CLOUD_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


client = load_module("client")
galaxy = load_module("galaxy")


class DummyRobot:
    def __init__(self, state: list[float] | None = None):
        self.state = list(state or [0.0, 0.0, 0.0, 0.0, 0.0, 50.0])
        self.image = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.sent: list[list[float]] = []

    def get_observation(self) -> dict:
        return {
            **dict(zip(client.KEYS, self.state, strict=True)),
            "scene": self.image,
            "wrist": self.image,
        }

    def send_action(self, action: dict) -> dict:
        cmd = [float(action[key]) for key in client.KEYS]
        self.sent.append(cmd)
        self.state = list(cmd)
        return action


def test_check_plan_accepts_smooth_trajectory():
    state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    commands = [[float(i), 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(1, 33)]
    assert client.check_plan(state, commands, 15.0, 30.0) is None


def test_check_plan_rejects_first_step_jump():
    state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    commands = [[20.0, 0.0, 0.0, 0.0, 0.0, 50.0]] + [[20.0, 0.0, 0.0, 0.0, 0.0, 50.0]] * 31
    problem = client.check_plan(state, commands, 15.0, 30.0)
    assert problem is not None and "shoulder_pan" in problem

    gripper_bad = [[0.0, 0.0, 0.0, 0.0, 0.0, 90.0]] * 32
    problem_g = client.check_plan(state, gripper_bad, 15.0, 30.0)
    assert problem_g is not None and "gripper" in problem_g


def test_check_plan_rejects_mid_chunk_step_jump():
    state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    commands = [list(state) for _ in range(32)]
    commands[11] = [0.0, 20.0, 0.0, 0.0, 0.0, 50.0]
    problem = client.check_plan(state, commands, 15.0, 30.0, step_arm_jump=10.0)
    assert problem is not None
    assert "step 10 -> 11" in problem and "shoulder_lift" in problem


def test_check_plan_rejects_excessive_chunk_excursion():
    state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    commands = [[2.0 * (i + 1), 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(32)]
    problem = client.check_plan(state, commands, 15.0, 30.0, step_arm_jump=10.0, chunk_arm_span=45.0)
    assert problem is not None
    assert "chunk span limit" in problem and "shoulder_pan" in problem


def test_client_dry_run_and_execute_history(tmp_path):
    # Dry-run: sends zero actions and keeps last_command as None
    dry_robot = DummyRobot()
    seen_dry: list[list[dict]] = []

    def predict_dry(task, frames):
        seen_dry.append(frames)
        if len(seen_dry) == 2:
            raise OSError("stop")
        return {"commands": [[1.0, 0.0, 0.0, 0.0, 0.0, 50.0]] * 32, "seconds": 0.1}

    c_dry = client.Client(dry_robot, predict_dry, "stack boxes", execute=False, fps=1000.0)
    assert c_dry.run() == "server: stop"
    assert dry_robot.sent == []
    assert all(frame["last_command"] is None for frame in seen_dry[1])

    # Execute: sends 32 actions and stores last 8 ticks as history
    exec_robot = DummyRobot()
    seen_exec: list[list[dict]] = []

    def predict_exec(task, frames):
        seen_exec.append(frames)
        if len(seen_exec) == 2:
            raise OSError("stop")
        return {"commands": [[float(i) * 0.5, 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(1, 33)], "seconds": 0.1}

    log_file = tmp_path / "client.jsonl"
    c_exec = client.Client(exec_robot, predict_exec, "stack boxes", execute=True, fps=1000.0, log_path=log_file)
    assert c_exec.run() == "server: stop"
    assert len(exec_robot.sent) == 32
    assert len(seen_exec[1]) == client.HISTORY
    assert all(frame["last_command"] is not None for frame in seen_exec[1])
    assert log_file.is_file()


def test_client_rejects_plan_anchored_to_garbled_state(tmp_path):
    # Seen on the real arm (2026-12-10): the first position reply after connect was garbled but
    # in range, so the plan started there and the normal guard compared it with the same value.
    real = [-4.6, 106.5, -86.2, -46.9, -15.2, 38.2]
    garbled = [-49.1, -14.8, -21.4, -2.3, 95.1, 0.0]

    class GarbledFirstRead(DummyRobot):
        def __init__(self):
            super().__init__(real)
            self.reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            observation = super().get_observation()
            if self.reads == 1:
                observation.update(zip(client.KEYS, garbled, strict=True))
            return observation

    robot = GarbledFirstRead()

    def predict(task, frames):  # the model follows the state it was given
        return {"commands": [list(frames[-1]["state"])] * 32, "seconds": 0.1}

    log_file = tmp_path / "client.jsonl"
    c = client.Client(robot, predict, "pawn", execute=True, fps=1000.0, log_path=log_file)
    reason = c.run(duration=5.0)
    assert reason.startswith("fresh state check rejected plan 1: shoulder_pan")
    assert robot.sent == []
    assert "fresh state check" in log_file.read_text(encoding="utf-8")


def test_client_executes_when_fresh_state_agrees():
    robot = DummyRobot([-4.6, 106.5, -86.2, -46.9, -15.2, 38.2])
    calls = 0

    def predict(task, frames):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("stop")
        return {"commands": [list(frames[-1]["state"])] * 32, "seconds": 0.1}

    c = client.Client(robot, predict, "pawn", execute=True, fps=1000.0)
    assert c.run() == "server: stop"
    assert len(robot.sent) == 32


def test_client_records_camera_images_states_and_plans(tmp_path):
    import json

    robot = DummyRobot()
    calls = 0

    def predict(task, frames):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("stop")
        pan = frames[-1]["state"][0]  # continue smoothly from the current pose
        return {"commands": [[pan + 0.5 * i, 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(1, 33)], "seconds": 0.1}

    record = tmp_path / "run"
    c = client.Client(robot, predict, "pawn", execute=True, fps=1000.0, record_dir=record)
    assert c.run() == "server: stop"

    ticks = [json.loads(line) for line in (record / "ticks.jsonl").read_text(encoding="utf-8").splitlines()]
    # 1 initial tick, then per executed plan 1 fresh-state tick and 32 ticks while sending
    assert len(ticks) == 1 + 2 * 33
    assert [t["tick"] for t in ticks] == list(range(1, len(ticks) + 1))
    assert {t["plan"] for t in ticks} == {0, 1, 2}
    for t in ticks:
        for camera in ("scene", "wrist"):
            image = (record / t[camera]).read_bytes()
            assert image[:2] == b"\xff\xd8"  # a JPEG, exactly what was sent to the server
    assert ticks[0]["scene_repeat"] is False and ticks[1]["scene_repeat"] is True  # constant grey image

    plans = [json.loads(line) for line in (record / "plans.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [p.get("plan") for p in plans[:2]] == [1, 2]
    assert len(plans[0]["commands"]) == 32 and plans[0]["history_ticks"] == [1]
    assert len(plans[1]["history_ticks"]) == client.HISTORY
    assert plans[1]["history_ticks"][-1] == ticks[33]["tick"]
    assert plans[-1]["stopped"] == "server: stop"


LIMITS = {"shoulder_pan": (-11.7, 1.6), "shoulder_lift": (-31.6, 36.0), "elbow_flex": (-56.3, 22.2),
          "wrist_flex": (8.8, 86.2), "wrist_roll": (-9.5, 6.1), "gripper": (23.1, 99.8)}


def test_out_of_range_checks_every_step_but_not_the_gripper():
    inside = [-3.6, 20.7, -12.4, 64.7, -4.9, 36.9]
    assert client.out_of_range([inside] * 32, LIMITS, 5.0) is None
    closed = inside[:5] + [0.0]  # fully closed gripper is below the training range but harmless
    assert client.out_of_range([closed] * 32, LIMITS, 5.0) is None
    # Plan 27 of the real run on 2026-12-10 bent the elbow to -62.2 shortly before the arm hit itself.
    creeping = [inside[:2] + [-56.0 - 0.2 * step] + inside[3:] for step in range(32)]
    problem = client.out_of_range(creeping, LIMITS, 5.0)
    assert problem is not None and problem.startswith("step 27 elbow_flex: target -61.4")
    assert client.out_of_range(creeping, LIMITS, 10.0) is None


def test_client_range_guard_stops_before_sending(tmp_path):
    robot = DummyRobot([-16.6, 65.2, -60.0, 9.4, -11.8, 46.9])  # far outside the training range

    def predict(task, frames):
        return {"commands": [list(frames[-1]["state"])] * 32, "seconds": 0.1}

    log_file = tmp_path / "client.jsonl"
    c = client.Client(robot, predict, "pawn", execute=True, fps=1000.0, log_path=log_file, joint_limits=LIMITS)
    reason = c.run(duration=5.0)
    # pan -16.6 is just inside -11.7 - 5; the upright shoulder (65.2 > 36.0 + 5) is the first violation
    assert reason.startswith("range guard rejected plan 1: step 0 shoulder_lift: target 65.2")
    assert robot.sent == []
    assert "range guard" in log_file.read_text(encoding="utf-8")


def test_make_joint_limits_unions_action_and_state():
    make = load_module("make_joint_limits")
    stats = {
        "action": {"min": [-11.7, 1.0], "max": [1.6, 5.0]},
        "observation.state": {"min": [-11.3, 0.5], "max": [1.2, 6.0]},
    }
    ranges = make.joint_ranges(stats, ["shoulder_pan.pos", "gripper.pos"])
    assert ranges == {"shoulder_pan": [-11.7, 1.6], "gripper": [0.5, 6.0]}


def test_make_joint_limits_start_pose_is_median_of_first_frames(tmp_path):
    pd = pytest.importorskip("pandas")
    make = load_module("make_joint_limits")
    assert make.start_pose([[0.0, 10.0], [2.0, 30.0], [100.0, 20.0]]) == [2.0, 20.0]  # one odd episode

    chunk = tmp_path / "data" / "chunk-000"
    chunk.mkdir(parents=True)
    rows = [  # unsorted on purpose: frame 0 of episode 1 comes after its frame 1
        {"episode_index": 0, "frame_index": 0, "observation.state": [1.0, 2.0]},
        {"episode_index": 0, "frame_index": 1, "observation.state": [9.0, 9.0]},
        {"episode_index": 1, "frame_index": 1, "observation.state": [8.0, 8.0]},
        {"episode_index": 1, "frame_index": 0, "observation.state": [3.0, 4.0]},
    ]
    pd.DataFrame(rows).to_parquet(chunk / "file-000.parquet")
    assert make.first_states(tmp_path) == [[1.0, 2.0], [3.0, 4.0]]


START = [-3.6, 20.66, -12.4, 64.7, -4.92, 36.94]  # start_pose of V1SchachBauer_clean
REST = [-4.6, 106.5, -86.2, -46.9, -15.1, 38.2]  # folded rest pose of the real run on 2026-12-10
FAST = {"arm_speed": 1500.0, "gripper_speed": 3000.0, "settle": 0.0}  # ~120 ticks at the tests' 1000 Hz


def test_home_path_is_slow_smooth_and_ends_exactly_on_target():
    path = client.home_path(REST, START, arm_speed=15.0, gripper_speed=30.0, fps=30.0)
    assert path[-1] == START
    # wrist_flex has the longest way (111.6 deg): half-cosine at 15 deg/s peak -> 111.6 / 15 * pi / 2 s
    assert len(path) == pytest.approx(111.6 / 15.0 * np.pi / 2 * 30, abs=1)
    steps = np.diff(np.array([REST, *path]), axis=0)
    assert np.abs(steps[:, :5]).max() * 30 <= 15.0 + 1e-6  # no arm joint faster than 15 deg/s
    assert np.abs(steps[:, 5]).max() * 30 <= 30.0 + 1e-6
    assert np.abs(steps[0]).max() < np.abs(steps[len(steps) // 2]).max() / 10  # starts gently
    assert client.home_path(START, START) == [START]  # already there: one command that holds


def test_parse_and_load_start_pose(tmp_path):
    assert client.parse_pose("-3.6, 20.7,-12.4,64.7,-4.9,36.9") == [-3.6, 20.7, -12.4, 64.7, -4.9, 36.9]
    with pytest.raises(ValueError):
        client.parse_pose("1,2,3")
    limits = tmp_path / "joint_limits.json"
    limits.write_text('{"joints": {}}', encoding="utf-8")
    assert client.load_start_pose(limits) is None
    pose = dict(zip(client.JOINT_NAMES, START, strict=True))
    limits.write_text(json.dumps({"joints": {}, "start_pose": dict(reversed(pose.items()))}), encoding="utf-8")
    assert client.load_start_pose(limits) == START  # JOINT_NAMES order, whatever the file order


def test_client_home_moves_outside_the_model_history(tmp_path):
    robot = DummyRobot(REST)
    record = tmp_path / "run"
    c = client.Client(robot, None, "pawn", execute=True, fps=1000.0, record_dir=record)
    assert c.home(START, **FAST) is None
    assert robot.sent[-1] == START and len(robot.sent) > 100
    assert c.last_command == START  # the first frames of the run show the arm holding this command
    assert len(c.frames) == 0 and c.tick == 0  # not part of the history the model sees
    entry = json.loads((record / "plans.jsonl").read_text(encoding="utf-8"))["home"]
    assert entry["reached"] == START and entry["problem"] is None and entry["executed"] is True


def test_client_home_dry_run_only_prints(capsys):
    robot = DummyRobot(REST)
    c = client.Client(robot, None, "pawn", execute=False, fps=1000.0)
    assert c.home(START) is None
    assert robot.sent == [] and c.last_command is None
    out = capsys.readouterr().out
    assert "largest move wrist_flex +111.6 deg" in out and "skipped in dry-run" in out


def test_client_home_stops_and_holds_when_the_arm_is_blocked():
    class Blocked(DummyRobot):
        def send_action(self, action: dict) -> dict:
            result = super().send_action(action)
            self.state[1] = max(self.state[1], 80.0)  # shoulder_lift cannot get below 80 deg
            return result

    robot = Blocked(REST)
    c = client.Client(robot, None, "pawn", execute=True, fps=1000.0)
    problem = c.home(START, **FAST)
    assert problem is not None and "does not follow: shoulder_lift: measured 80.0" in problem
    assert robot.sent[-1][1] == 80.0  # last command: hold where the arm really is, stop pushing
    assert robot.sent[-1] == c.last_command
    full = client.home_path(REST, START, FAST["arm_speed"], FAST["gripper_speed"], 1000.0)
    assert len(robot.sent) < 0.6 * len(full)  # stopped early (about halfway) instead of finishing the path


def test_client_home_ignores_a_single_garbled_reply():
    class GarbledOnce(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            observation = super().get_observation()
            if self.reads == 50:
                observation["shoulder_pan.pos"] = 95.0
            return observation

    robot = GarbledOnce(REST)
    c = client.Client(robot, None, "pawn", execute=True, fps=1000.0)
    assert c.home(START, **FAST) is None
    assert robot.sent[-1] == START and all(abs(command[0]) < 10 for command in robot.sent)


def test_client_home_reports_pose_not_reached():
    class Sagging(DummyRobot):
        def get_observation(self) -> dict:
            observation = super().get_observation()
            observation["shoulder_lift.pos"] -= 9.0  # gravity: 9 deg below the command, within the lag limit
            return observation

    c = client.Client(Sagging(REST), None, "pawn", execute=True, fps=1000.0)
    assert c.home(START, **FAST) == "home not reached: shoulder_lift at 11.7, target 20.7 (tolerance 8)"


def test_load_follower_uses_user_config_and_port_override():
    robot = client.load_follower(NEXARM_F3A / "config" / "inference.yaml", port="COM99")
    assert robot.config.port == "COM99"
    assert set(robot.cameras) == {"scene", "wrist"}
    assert not robot.is_connected


def test_load_env_file_parses_quotes_comments_and_keeps_os_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "export SSH_HOST='ai.blockelite.cn'\n"
        'SSH_PORT="12345"\n'
        "REMOTE_DIR=/root/data/nexarm # inline comment\n"
        "ALREADY_SET=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ALREADY_SET", "from_os")
    for key in ("SSH_HOST", "SSH_PORT", "REMOTE_DIR"):
        monkeypatch.delenv(key, raising=False)

    galaxy.load_env_file(env_file)
    assert galaxy.os.environ["SSH_HOST"] == "ai.blockelite.cn"
    assert galaxy.os.environ["SSH_PORT"] == "12345"
    assert galaxy.os.environ["REMOTE_DIR"] == "/root/data/nexarm"
    assert galaxy.os.environ["ALREADY_SET"] == "from_os"


def test_galaxy_train_script_batch_sizes_and_custom_remote_dir():
    s1 = galaxy.train_script("my_ds", "run1", steps=None, resume=False, batch_size=1, remote_dir="/root/data/nexarm")
    assert "/workspace" not in s1
    assert "cd /root/data/nexarm/lerobot" in s1
    assert "--dataset.root=/root/data/nexarm/data/my_ds" in s1
    assert "--batch_size=1" in s1
    assert "--accelerator.gradient_accumulation.steps=8" in s1
    assert "--save_freq=1000" in s1
    assert "--eval_steps=1000" in s1
    assert "--steps=20000" in s1

    s2 = galaxy.train_script("my_ds", "run2", steps=None, resume=False, batch_size=2, remote_dir="/root/data/nexarm")
    assert "/workspace" not in s2
    assert "cd /root/data/nexarm/lerobot" in s2
    assert "--batch_size=1" not in s2
    assert "--steps=" not in s2


def test_galaxy_training_table_and_validate_remote_dir():
    log = (
        "INFO step:100 loss:0.542 action_mse:0.120 video_mse:0.422\n"
        "INFO step:200 loss:0.310 action_mse:0.080 video_mse:0.230\n"
        "INFO Eval loss: 0.295\n"
    )
    table = galaxy.training_table(log)
    assert "100" in table and "200" in table and "Eval loss: 0.295" in table

    assert galaxy.validate_remote_dir("/root/data/nexarm/") == "/root/data/nexarm"
    for bad in ("/root/data; rm -rf /", "relative/path", "/root/../etc"):
        with pytest.raises(SystemExit):
            galaxy.validate_remote_dir(bad)


def test_server_models_and_pad_frames():
    pytest.importorskip("fastapi")
    server = load_module("server")

    f1 = server.Frame(image_scene="a", image_wrist="b", state=[0, 0, 0, 0, 0, 10])
    f2 = server.Frame(image_scene="c", image_wrist="d", state=[1, 0, 0, 0, 0, 20])
    padded = server.pad_frames([f1, f2], 4)
    assert len(padded) == 4 and padded[:2] == [f1, f1] and padded[2:] == [f1, f2]
    assert server.pad_frames([f1, f2], 1) == [f2]

    req = server.PredictRequest(task="stack boxes", frames=[f2])
    mock_cmds = server.MockModel().predict(req)
    sweep_cmds = server.SweepModel().predict(req)
    assert len(mock_cmds) == 32 and all(len(c) == 6 for c in mock_cmds)
    assert len(sweep_cmds) == 32 and all(len(c) == 6 for c in sweep_cmds)


def test_sim_web_controller_and_endpoints():
    pytest.importorskip("fastapi")
    sim_web = load_module("sim_web")

    class WebDummyRobot(DummyRobot):
        def connect(self):
            pass

        def disconnect(self):
            pass

    robot = WebDummyRobot([0.0, 10.0, -15.0, 15.0, 0.0, 0.0])
    ctrl = sim_web.SimWebController(robot, connect_on_MainThread=True)

    # Initial snapshot
    snap0 = ctrl.get_snapshot()
    assert snap0["status"] == "idle"
    assert snap0["state"] == [0.0, 10.0, -15.0, 15.0, 0.0, 0.0]
    assert len(ctrl.get_jpeg("dual")) > 100

    # Dry-run with built-in demo_stack backend: should record plan but not send actions
    ctrl.enqueue(
        "control",
        sim_web.ControlRequest(task="pick up the small yellow box", mode="dryrun", backend="demo_stack"),
    )
    ctrl.step_once_in_thread()
    snap_dry = ctrl.get_snapshot()
    assert snap_dry["status"] == "dryrun_done"
    assert snap_dry["task"] == "pick up the small yellow box"
    assert snap_dry["last_plan"] is not None
    assert len(snap_dry["last_plan"]["commands"]) == 32
    assert snap_dry["last_plan"]["guard_ok"] is True
    assert robot.sent == []

    # Execute 1 chunk ('once'): first tick requests plan, next 32 ticks execute commands
    ctrl.enqueue(
        "control",
        sim_web.ControlRequest(task="put the small box on top of the big box", mode="once", backend="demo_sweep"),
    )
    ctrl.step_once_in_thread()  # plans
    for _ in range(32):
        ctrl.step_once_in_thread()  # executes 32 steps
    snap_exec = ctrl.get_snapshot()
    assert len(robot.sent) == 32
    assert snap_exec["mode"] == "pause"
    assert snap_exec["status"] == "idle"
    assert snap_exec["plan_count"] == 2


def test_sim_uses_inference_config_and_follower_calibration():
    pytest.importorskip("mujoco")
    sim = load_module("sim")
    scene = NEXARM_F3A / "third_party" / "khanhthanhdev-lerobot-nexarm" / "sim" / "description" / "mjcf" / "scene.xml"
    if not scene.is_file():
        pytest.skip("MuJoCo scene.xml not present")

    cfg_path = NEXARM_F3A / "config" / "inference.yaml"
    robot = sim.MujocoRobot(scene, config_path=cfg_path)
    assert robot.normalizer is not None
    assert robot.calibration_path == (NEXARM_F3A / "calibration" / "follower" / "follower.json").resolve()

    # Roundtrip within calibrated range matches JointNormalizer tick quantization
    pose = [-14.0, -34.0, -15.0, 48.0, 5.0, 68.0]
    sim_q = robot.to_sim(pose)
    back = robot.from_sim(sim_q)
    for name, expected, got in zip(sim.JOINT_NAMES, pose, back, strict=True):
        raw = robot.normalizer.unnormalize(name, expected)
        quantized = robot.normalizer.normalize(name, raw)
        assert abs(got - quantized) < 1e-4


def test_chess_scene_loads_and_tracks_piece_squares():
    pytest.importorskip("mujoco")
    sim = load_module("sim")
    sim_web = load_module("sim_web")
    chess_scene = NEXARM_F3A.parent / "Schach" / "chess_scene.xml"
    if not chess_scene.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    robot = sim.MujocoRobot(chess_scene, config_path=NEXARM_F3A / "config" / "inference.yaml")
    ctrl = sim_web.SimWebController(robot, connect_on_MainThread=True)
    try:
        assert ctrl.is_chess is True
        snap = ctrl.get_snapshot()
        assert snap["is_chess"] is True
        squares = snap["box_positions"]["squares"]
        assert squares["w_pawn_e2"] == "e2"
        assert squares["w_pawn_d2"] == "d2"
        assert squares["w_knight_g1"] == "g1"
        assert squares["b_pawn_e7"] == "e7"
        assert len(ctrl.get_jpeg("top")) > 100
    finally:
        robot.disconnect()



