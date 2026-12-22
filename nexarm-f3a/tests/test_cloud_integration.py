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


def test_free_record_dir_never_reuses_a_recorded_run(tmp_path):
    wanted = tmp_path / "run"
    assert client.free_record_dir(wanted) == wanted
    assert client.free_record_dir(wanted) == wanted  # still empty, nothing to lose
    (wanted / "run.json").write_text("{}", encoding="utf-8")
    second = client.free_record_dir(wanted)
    assert second == tmp_path / "run_2"
    (second / "ticks").mkdir()
    assert client.free_record_dir(wanted) == tmp_path / "run_3"
    assert (wanted / "run.json").read_text(encoding="utf-8") == "{}"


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


class CameraRobot(DummyRobot):
    """Noisy, different pictures per camera until `fail_at` observations, then `failure` takes over."""

    def __init__(self, failure: str = "", fail_at: int = 10):
        super().__init__()
        self.rng = np.random.default_rng(0)
        self.failure, self.fail_at, self.reads = failure, fail_at, 0
        self.views = {"scene": self.rng.integers(0, 200, (6, 8, 3)), "wrist": self.rng.integers(0, 200, (6, 8, 3))}

    def picture(self, name: str) -> np.ndarray:
        view = np.kron(self.views[name], np.ones((80, 80, 1), dtype=int))
        return (view + self.rng.integers(0, 20, view.shape)).astype(np.uint8)

    def get_observation(self) -> dict:
        self.reads += 1
        failed = bool(self.failure) and self.reads > self.fail_at
        wrist = self.picture("scene" if failed and self.failure == "swapped" else "wrist")
        if failed and self.failure == "frozen":
            wrist = self.frozen
        self.frozen = wrist
        return {**super().get_observation(), "scene": self.picture("scene"), "wrist": wrist}


@pytest.mark.parametrize("failure, words", [
    ("", "duration reached"), ("frozen", "wrist camera frozen"), ("swapped", "same picture"),
])
def test_client_camera_guard_stops_on_a_failed_camera(failure, words):
    def predict(task, frames):
        return {"commands": [list(frames[-1]["state"])] * 32, "seconds": 0.0}

    robot = CameraRobot(failure)
    reason = client.Client(
        robot, predict, "Queens Kiss", execute=True, camera_guard=client.CameraGuard()
    ).run(1.5)
    assert words in reason
    if failure:
        assert len(robot.sent) < 25  # stopped inside the first plan, nothing sent afterwards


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


def test_client_home_starts_from_agreeing_reads_not_a_garbled_first_reply():
    # Seen on the real arm (2026-12-17): the first reply after connect read shoulder_pan -87.0 and
    # gripper 100 while the arm stood near REST; the home path started there and jerked the arm.
    garbled = [-87.0, -33.7, -14.8, -6.4, 3.1, 100.0]

    class GarbledFirstRead(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            observation = super().get_observation()
            if self.reads == 1:
                observation.update(zip(client.KEYS, garbled, strict=True))
            return observation

    robot = GarbledFirstRead(REST)
    c = client.Client(robot, None, "pawn", execute=True, fps=1000.0)
    assert c.home(START, **FAST) is None
    first = robot.sent[0]
    assert all(abs(a - b) < 2.0 for a, b in zip(first, REST, strict=True))  # starts where the arm is
    assert robot.sent[-1] == START


def test_client_home_does_not_move_when_reads_never_agree():
    class Noisy(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            observation = super().get_observation()
            observation["shoulder_pan.pos"] = 40.0 * (self.reads % 2)  # 0, 40, 0, 40, ...
            return observation

    robot = Noisy(REST)
    c = client.Client(robot, None, "pawn", execute=True, fps=1000.0)
    problem = c.home(START, **FAST)
    assert problem is not None and problem.startswith("home not started: no stable position")
    assert robot.sent == [] and c.last_command is None


def test_client_home_waits_out_rejected_replies_after_connect(monkeypatch):
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)

    class SilentAtFirst(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            if self.reads <= 5:  # the bus rejected every reply: read_positions raises
                raise TimeoutError("No position reply from NexArm")
            return super().get_observation()

    robot = SilentAtFirst(REST)
    c = client.Client(robot, None, "pawn", execute=True, fps=1000.0)
    assert c.home(START, **FAST) is None
    assert robot.sent[-1] == START


def test_client_home_reports_missing_servo_power(monkeypatch):
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)

    class NoServoPower(DummyRobot):
        def get_observation(self) -> dict:
            raise TimeoutError("No position reply from NexArm")

    robot = NoServoPower(REST)
    c = client.Client(robot, None, "pawn", execute=True, fps=1000.0)
    problem = c.home(START, **FAST)
    assert problem is not None and "servo power" in problem
    assert robot.sent == []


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
    assert "--max_eval_samples" not in s2  # the recipe's default unless asked for

    s3 = galaxy.train_script("my_ds", "run3", steps=None, resume=False, batch_size=2, max_eval_samples=600)
    assert "--max_eval_samples=600" in s3
    s4 = galaxy.train_script("my_ds", "run3", steps=None, resume=True, batch_size=2, max_eval_samples=600)
    assert "--max_eval_samples" not in s4  # a resumed run keeps its own configuration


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


@pytest.mark.parametrize("backend", ["demo_stack", "demo_sweep", "server"])
def test_sim_web_preserves_startup_backend(backend):
    pytest.importorskip("fastapi")
    sim_web = load_module("sim_web")
    ctrl = sim_web.SimWebController(DummyRobot())
    ctrl.backend = backend
    app = sim_web.create_app(ctrl)
    index = next(route.endpoint for route in app.routes if route.path == "/")
    page = index()
    assert f'<option value="{backend}" selected>' in page
    control_script = page.split("async function sendControl(mode) {")[1].split("async function changeBackend")[0]
    assert "backend" not in control_script
    if backend != "server":
        ctrl.enqueue("control", sim_web.ControlRequest(mode="run"))
        ctrl.step_once_in_thread()
        assert ctrl.get_snapshot()["last_plan"]["backend"] == backend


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





# --- joint frame: datasets converted to SO-101 conventions (meta/so101_mapping.json) -------------------

MAPPING = NEXARM_F3A / "config" / "so101_mapping.json"  # Mario12355/nexarm_chess_v2_so101, unchanged
NEW_HOME = [-2.4, 52.0, -35.9, 13.4, 0.5, 41.4]  # robot frame: median first state of nexarm_chess_v2_so101
NEW_HOME_SO101 = [-1.3, -56.7, 42.9, 13.4, -2.5, 58.6]
joint_map = load_module("joint_map")


def copy_mapping(target: Path) -> None:
    target.write_bytes(MAPPING.read_bytes())


def test_joint_map_round_trip_flips_signs_and_clamps():
    m = joint_map.JointMap.load(MAPPING)
    assert m.to_model(NEW_HOME) == pytest.approx(NEW_HOME_SO101)
    assert m.to_robot(NEW_HOME_SO101) == pytest.approx(NEW_HOME)
    # NexArm gripper 100 (closed) is SO-101 gripper 0 (closed)
    assert m.to_model([0, 0, 0, 0, 0, 100])[5] == pytest.approx(0.0)
    # commands outside the calibrated robot range are clamped on the way back
    clamped = m.to_robot([0.0, -200.0, 0.0, 0.0, 0.0, 150.0])
    assert clamped[1] == pytest.approx(m.high[1])
    assert clamped[5] == 0.0
    # a sign flip swaps the ends of a range
    assert m.robot_interval(1, -88.83, 27.92) == pytest.approx((-32.62, 84.13))
    assert "shoulder_lift, elbow_flex, gripper" in m.describe()


def test_joint_map_rejects_incomplete_files(tmp_path):
    data = json.loads(MAPPING.read_text(encoding="utf-8"))
    del data["joints"]["wrist_roll"]
    bad = tmp_path / "so101_mapping.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="wrist_roll"):
        joint_map.JointMap.load(bad)


def test_find_for_adapter_uses_its_own_file_then_its_training_dataset(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    dataset = tmp_path / "data" / "ds"
    (dataset / "meta").mkdir(parents=True)
    (adapter / "train_config.json").write_text(json.dumps({"dataset": {"root": str(dataset)}}))
    with pytest.raises(LookupError, match="cannot tell"):  # no meta/info.json: e.g. an interrupted upload
        joint_map.find_for_adapter(adapter)
    (dataset / "meta" / "info.json").write_text("{}")
    path, reason = joint_map.find_for_adapter(adapter)  # training data without a mapping
    assert path is None and "robot frame" in reason
    copy_mapping(dataset / "meta" / "so101_mapping.json")
    assert joint_map.find_for_adapter(adapter)[0] == dataset / "meta" / "so101_mapping.json"
    copy_mapping(adapter / "so101_mapping.json")  # galaxy.py fetch puts it there
    assert joint_map.find_for_adapter(adapter)[0] == adapter / "so101_mapping.json"

    elsewhere = tmp_path / "elsewhere"  # neither its own copy nor its training data on this machine
    elsewhere.mkdir()
    (elsewhere / "train_config.json").write_text(
        json.dumps({"dataset": {"root": "/root/flux3/data/ds"}}), encoding="utf-8"
    )
    with pytest.raises(LookupError, match="cannot tell the joint frame"):
        joint_map.find_for_adapter(elsewhere)


def test_make_joint_limits_converts_ranges_and_start_poses_to_the_robot_frame():
    make = load_module("make_joint_limits")
    m = joint_map.JointMap.load(MAPPING)
    ranges = {"shoulder_lift": [-88.83, 27.92], "gripper": [8.91, 99.82]}
    converted, starts = make.to_robot_frame(ranges, [NEW_HOME_SO101], m)
    assert converted["shoulder_lift"] == pytest.approx([-32.62, 84.13])
    assert converted["gripper"] == pytest.approx([0.18, 91.09])
    assert starts[0] == pytest.approx(NEW_HOME)
    stats = {"action": {"q01": [1.0], "q99": [2.0], "min": [0.0], "max": [3.0]}}
    assert make.joint_ranges(stats, ["shoulder_pan.pos"], "q01", "q99") == {"shoulder_pan": [1.0, 2.0]}


def make_dataset(root: Path, rows: list[dict], mapping: bool = True) -> None:
    """A tiny LeRobot v3 dataset (state equals action): meta/info, stats, mapping, one data file."""
    pd = pytest.importorskip("pandas")
    names = [f"{name}.pos" for name in joint_map.JOINTS]
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    features = {"action": {"names": names}, "observation.state": {"names": names}}
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 1, "features": features}))
    frame = pd.DataFrame([{**row, "action": row["observation.state"]} for row in rows])
    values = np.stack(frame["observation.state"].to_numpy())
    low, high = values.min(0).tolist(), values.max(0).tolist()
    stats = {feature: {"min": low, "max": high, "q01": low, "q99": high} for feature in features}
    (root / "meta" / "stats.json").write_text(json.dumps(stats))
    if mapping:
        copy_mapping(root / "meta" / "so101_mapping.json")
    frame.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")


LOW_SO101, HIGH_SO101 = [-20.0, -88.0, 12.0, -3.0, -29.0, 9.0], [14.0, 28.0, 66.0, 81.0, 14.0, 99.0]


def one_task_rows() -> list[dict]:
    """Frame 0 at NEW_HOME_SO101, then 50 frames at each end of the range: q01/q99 are those ends."""
    rows = [{"episode_index": 0, "frame_index": 0, "task_index": 0, "observation.state": NEW_HOME_SO101}]
    for index in range(1, 101):
        state = LOW_SO101 if index <= 50 else HIGH_SO101
        rows.append({"episode_index": 0, "frame_index": index, "task_index": 0, "observation.state": state})
    return rows


def test_make_joint_limits_main_on_an_so101_dataset(tmp_path, monkeypatch):
    make = load_module("make_joint_limits")
    make_dataset(tmp_path, one_task_rows())
    out = tmp_path / "joint_limits.json"
    argv = ["make_joint_limits.py", str(tmp_path), "--out", str(out), "--quantiles"]
    monkeypatch.setattr(sys, "argv", argv)
    make.main()

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["frame"] == "robot" and "so101_mapping.json" in written["converted_from"]
    assert written["note"].startswith("q01/q99 of all frames")
    assert written["joints"]["shoulder_lift"] == pytest.approx([-32.7, 83.3])
    assert written["joints"]["elbow_flex"] == pytest.approx([-59.0, -5.0])
    assert [written["start_pose"][name] for name in client.JOINT_NAMES] == pytest.approx(NEW_HOME)
    # client.py --home refuses a home pose outside the range; this one lies inside
    home = [written["start_pose"][name] for name in client.JOINT_NAMES]
    assert client.out_of_range([home], client.load_joint_limits(out), 0.0) is None


def test_make_joint_limits_finds_the_mapping_from_a_relative_stats_path(tmp_path, monkeypatch):
    make = load_module("make_joint_limits")
    make_dataset(tmp_path / "ds", one_task_rows())
    out = tmp_path / "joint_limits.json"
    monkeypatch.chdir(tmp_path / "ds" / "meta")
    monkeypatch.setattr(sys, "argv", ["make_joint_limits.py", "stats.json", "--out", str(out), "--quantiles"])
    make.main()
    written = json.loads(out.read_text(encoding="utf-8"))
    assert "converted_from" in written  # not the SO-101 values labelled as robot frame
    assert written["joints"]["shoulder_lift"] == pytest.approx([-32.7, 83.3])


def test_make_joint_limits_moves_the_start_pose_into_every_tasks_range():
    pd = pytest.importorskip("pandas")
    make = load_module("make_joint_limits")
    rows = []
    for task, (lo, hi) in enumerate([(-90.0, -40.0), (-60.0, -20.0)]):  # lift ranges overlap in -60..-40
        for lift in np.linspace(lo, hi, 101):
            rows.append({"task_index": task, "observation.state": [0.0, float(lift), 0.0, 0.0, 0.0, 50.0]})
    frames = pd.DataFrame(rows)
    pose, moved = make.common_start_pose([0.0, -70.0, 0.0, 0.0, 0.0, 50.0], frames)
    assert moved == [1] and pose[1] == pytest.approx(np.quantile(np.linspace(-60, -20, 101), 0.01))
    assert make.common_start_pose([0.0, -50.0, 0.0, 0.0, 0.0, 50.0], frames)[1] == []  # already inside


def test_galaxy_preflight_compares_checkpoint_and_dataset_quantiles(tmp_path):
    import subprocess

    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    model, dataset = tmp_path / "model", tmp_path / "ds"
    model.mkdir()
    (dataset / "meta").mkdir(parents=True)
    names = [f"{name}.pos" for name in joint_map.JOINTS]
    info = {"features": {"observation.state": {"names": names}}}
    (dataset / "meta" / "info.json").write_text(json.dumps(info))
    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    current = [mapping["joints"][name]["ckpt_q01_q99"] for name in joint_map.JOINTS]
    files = {
        "pre": "policy_preprocessor_step_3_flux3_observation_history_normalizer.safetensors",
        "target": "policy_preprocessor_step_4_flux3_action_target_normalizer.safetensors",
        "post": "policy_postprocessor_step_0_flux3_action_history_unnormalizer.safetensors",
    }
    pre_steps = [
        {"registry_name": "flux3_observation_history_normalizer", "state_file": files["pre"]},
        {"registry_name": "flux3_action_target_normalizer", "state_file": files["target"]},
    ]
    post_steps = [{"registry_name": "flux3_action_history_unnormalizer", "state_file": files["post"]}]
    (model / "policy_preprocessor.json").write_text(json.dumps({"steps": pre_steps}))
    (model / "policy_postprocessor.json").write_text(json.dumps({"steps": post_steps}))

    def checkpoint(low, high, target_action_q99=1.0):
        action = {"action.q01": torch.zeros(6), "action.q99": torch.ones(6)}
        state = {"state.q01": torch.tensor(low), "state.q99": torch.tensor(high)}
        safetensors_torch.save_file({**state, **action}, str(model / files["pre"]))
        safetensors_torch.save_file(action, str(model / files["post"]))
        mixed = {"action.q01": torch.zeros(6), "action.q99": torch.full((6,), target_action_q99)}
        safetensors_torch.save_file(mixed, str(model / files["target"]))

    def preflight():
        script = galaxy.preflight_script(dataset)  # the dataset's mapping is built into the check
        return subprocess.run([sys.executable, "-", str(model)], input=script, text=True, capture_output=True)

    checkpoint([low for low, _ in current], [high for _, high in current])
    assert preflight().returncode == 0  # no mapping: robot frame, nothing to compare
    copy_mapping(dataset / "meta" / "so101_mapping.json")
    result = preflight()
    assert result.returncode == 0, result.stderr
    assert "OK: checkpoint statistics match" in result.stdout
    # files of two revisions mixed by a partial download: LeRobot would fail only inside tmux
    checkpoint([low for low, _ in current], [high for _, high in current], target_action_q99=2.0)
    result = preflight()
    assert result.returncode == 1 and "disagree" in result.stderr
    # revision c9e13b2a: statistics of the old LeRobot calibration; the training must not start
    checkpoint([-92.02, 84.81, 61.44, -23.99, -124.54, 0.46], [54.14, 184.22, 178.86, 80.6, 60.21, 53.58])
    result = preflight()
    assert result.returncode == 1
    assert "do not match" in result.stderr and "e2584b26" in result.stderr


def test_replay_eval_asks_every_episode_with_its_own_task():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("av")
    replay = load_module("replay_eval")
    episode = pd.Series({"tasks": np.array(["move the white pawn from e2 to e4"], dtype=object)})
    assert replay.episode_task(episode) == "move the white pawn from e2 to e4"
    assert replay.episode_task(pd.Series({"tasks": ["a", "b"]})) == "a"


def test_client_describes_the_servers_joint_frame():
    assert "robot frame" in client.describe_server({"status": "ready", "model": "mock", "joint_map": None})
    frame = "so101_mapping.json (sign flipped: shoulder_lift, elbow_flex, gripper)"
    assert frame in client.describe_server({"status": "ready", "model": "mock", "joint_map": frame})
    assert "unknown" in client.describe_server({"status": "ready", "model": "mock"})  # old server.py
    assert "no answer" in client.describe_server(None)


def test_client_refuses_so101_limits_with_a_server_that_does_not_convert(tmp_path):
    limits = tmp_path / "joint_limits.json"
    limits.write_text(json.dumps({"joints": {}, "converted_from": "SO-101 frame of the dataset via x"}))
    assert client.frame_mismatch(limits, {"status": "ready", "joint_map": None})
    assert client.frame_mismatch(limits, {"status": "ready"})  # old server.py: never converts
    frame = "so101_mapping.json (sign flipped: shoulder_lift, elbow_flex, gripper)"
    assert client.frame_mismatch(limits, {"status": "ready", "joint_map": frame}) is None
    assert client.frame_mismatch(limits, None) is None  # no answer: the first plan fails anyway
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"joints": {}}))
    assert client.frame_mismatch(plain, {"status": "ready", "joint_map": None}) is None


def test_galaxy_fetch_puts_the_training_mapping_next_to_the_adapter(tmp_path, capsys):
    # Stand-in for ssh: runs the remote `cat PATH` / `test -f PATH` locally, with their exit codes.
    fake_ssh = tmp_path / "fake_ssh.py"
    fake_ssh.write_text(
        "import os, shlex, sys\n"
        "words = shlex.split(sys.argv[-1])\n"
        "if words[0] == 'test':\n"
        "    sys.exit(0 if os.path.isfile(words[-1]) else 1)\n"
        "try:\n"
        "    sys.stdout.buffer.write(open(words[-1], 'rb').read())\n"
        "except FileNotFoundError:\n"
        "    sys.stderr.write(f'cat: {words[-1]}: No such file or directory'); sys.exit(1)\n",
        encoding="utf-8",
    )
    deployment = object.__new__(galaxy.GalaxyDeployment)
    deployment.ssh_command = lambda *extra: [sys.executable, str(fake_ssh)]
    so101, robot = tmp_path / "data" / "so101", tmp_path / "data" / "robot"
    for dataset in (so101, robot):
        (dataset / "meta").mkdir(parents=True)
        (dataset / "meta" / "info.json").write_text("{}")
    copy_mapping(so101 / "meta" / "so101_mapping.json")
    out = tmp_path / "lora"

    def fetched(dataset: Path) -> None:  # what download() leaves in out, then fetch_joint_map
        for name in ("pretrained_model", "pretrained_model_ema"):
            (out / name).mkdir(parents=True, exist_ok=True)
            config = {"dataset": {"root": dataset.as_posix()}}
            (out / name / "train_config.json").write_text(json.dumps(config))
        deployment.fetch_joint_map(out)

    fetched(so101)
    assert "copied next to the adapter" in capsys.readouterr().out
    for name in ("pretrained_model", "pretrained_model_ema"):
        assert (out / name / "so101_mapping.json").read_bytes() == MAPPING.read_bytes()
    # a robot-frame run fetched into the same directory must not keep the SO-101 mapping
    fetched(robot)
    assert "robot frame" in capsys.readouterr().out
    assert not list(out.glob("pretrained_model*/so101_mapping.json"))
    # training data not on the instance: no guess, no file
    fetched(tmp_path / "data" / "gone")
    assert "not (completely) on the instance" in capsys.readouterr().out
    assert not list(out.glob("pretrained_model*/so101_mapping.json"))


class FakeGalaxy(galaxy.GalaxyDeployment):
    """No SSH: the model is installed, no server and no training run on the instance."""

    def __init__(self):
        self.host, self.port, self.user, self.key, self.remote_dir = "host", 22, "root", None, "/root/flux3"
        self.commands: list[str] = []

    def connect(self):
        pass

    def ssh(self, command, stdin=None, check=True, quiet=False):
        self.commands.append(command)
        if command.startswith(("tmux has-session", "curl")):
            return 1
        return 0


def test_galaxy_up_needs_an_explicit_frame_for_the_base_checkpoint(tmp_path):
    with pytest.raises(SystemExit, match="explicit joint frame"):
        FakeGalaxy().up(8000, False, None, None)
    with pytest.raises(SystemExit, match="joint-map"):  # a file that is no mapping fails before the upload
        FakeGalaxy().up(8000, False, None, None, joint_map=NEXARM_F3A / "config" / "joint_limits.json")


def test_joint_map_rejects_other_formulas_broken_joints_and_nan(tmp_path):
    data = json.loads(MAPPING.read_text(encoding="utf-8"))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**data, "formula": "q_so101 = s * q_nexarm"}))
    with pytest.raises(ValueError, match="unsupported formula"):
        joint_map.JointMap.load(other)
    del data["joints"]["elbow_flex"]["o"]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="elbow_flex"):
        joint_map.JointMap.load(broken)
    with pytest.raises(ValueError):  # joint limits are no joint map (was a TypeError)
        joint_map.JointMap.load(NEXARM_F3A / "config" / "joint_limits.json")
    m = joint_map.JointMap.load(MAPPING)
    with pytest.raises(ValueError, match="non-finite"):
        m.to_robot([0.0, float("nan"), 0.0, 0.0, 0.0, 50.0])
