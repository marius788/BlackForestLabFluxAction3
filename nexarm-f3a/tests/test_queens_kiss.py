"""Exercise the installed recorder, Parquet shards and both MP4 streams without hardware."""

import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl import queens_kiss as kiss


def test_queens_kiss_round_trip(monkeypatch, tmp_path):
    pytest.importorskip("lerobot_robot_nexarm")
    from lerobot.scripts import lerobot_record as recorder
    from lerobot_robot_nexarm.bus import JOINT_NAMES

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("F3A_RECORD", "python tools/live_view.py record")
    monkeypatch.setenv("F3A_DISPLAY", "--display_data=true")
    monkeypatch.setenv("F3A_FOLLOWER_PORT", "COM24")
    monkeypatch.setenv("F3A_LEADER_PORT", "COM25")
    root = tmp_path / "lab data & video" / "nexarm_queens_kiss_20261216_140000"
    calls = []

    def capture(command, *, check):
        calls.append(command)
        return Mock(returncode=0)

    with monkeypatch.context() as commands:
        commands.setattr(kiss.subprocess, "run", capture)
        assert kiss.record() == 0
        assert kiss.record(root, 2) == 0
    assert "--dataset.num_episodes=70" in calls[0]
    assert "--dataset.num_episodes=68" in calls[1]
    assert "--resume=true" in calls[1] and f"--dataset.root={root}" in calls[1]

    joints = {f"{name}.pos": float for name in JOINT_NAMES}
    robot = Mock(robot_type="nexarm_follower", action_features=joints, cameras={"scene": 0, "wrist": 2})
    robot.observation_features = {**joints, "scene": (480, 640, 3), "wrist": (480, 640, 3)}
    monkeypatch.setattr(recorder, "make_robot_from_config", lambda cfg: robot)
    monkeypatch.setattr(recorder, "make_teleoperator_from_config", lambda cfg: Mock())
    monkeypatch.setattr(recorder, "check_control_rate", lambda *args: None)
    monkeypatch.setattr(recorder, "init_keyboard_listener", lambda: (
        None, {"stop_recording": False, "rerecord_episode": False}
    ))
    monkeypatch.setattr(recorder, "init_logging", lambda: None)
    monkeypatch.setattr(recorder, "log_say", lambda *args, **kwargs: None)

    def feed(single_task, dataset=None, **kwargs):
        if dataset is None:
            return
        for frame in range(8):
            state = np.full(6, dataset.num_episodes * 20 + frame, dtype=np.float32)
            dataset.add_frame({
                "observation.state": state,
                "action": state + 1,
                "observation.images.scene": np.full((480, 640, 3), 40, dtype=np.uint8),
                "observation.images.wrist": np.full((480, 640, 3), 180, dtype=np.uint8),
                "task": single_task,
            })

    monkeypatch.setattr(recorder, "record_loop", feed)
    for i, command in enumerate(calls):
        args = [arg for arg in command[3:] if not arg.startswith(("--display_data=", "--dataset.num_episodes="))]
        if not i:
            args.append(f"--dataset.root={root}")
        monkeypatch.setattr(sys, "argv", ["lerobot-record", *args, f"--dataset.num_episodes={2 - i}"])
        recorder.record()

    dataset, demos = kiss.load_recordings(root)
    assert len(dataset) == 24 and len(demos) == 3
    assert dataset[0]["task"].startswith("Queens Kiss")
    assert dataset[16]["observation.images.scene"].mean() < dataset[16]["observation.images.wrist"].mean()
    for episode, demo in enumerate(demos):
        np.testing.assert_array_equal(demo["index"], episode * 8 + np.array([0, 3, 6]))
        np.testing.assert_array_equal(demo["state"][:, 0], episode * 20 + np.array([0, 3, 6]))
        np.testing.assert_array_equal(demo["target"][:, 0], episode * 20 + np.array([4, 7, 8]))
        np.testing.assert_array_equal(demo["delta"][:, 0], [4, 3, 1])

    dataset.meta.tasks.index = ["put the small box on top of the big box"]
    with pytest.raises(ValueError, match="Aufgaben"):
        kiss.check_schema(dataset)


@pytest.mark.parametrize("fault", ["index", "timestamp", "task_index", "episode_index", "action", "observation.state"])
def test_reject_invalid_frames(fault):
    rows = {
        "index": np.arange(4), "frame_index": np.arange(4), "timestamp": np.arange(4) / 30,
        "task_index": np.zeros(4), "episode_index": np.zeros(4),
        "action": np.zeros((4, 6)), "observation.state": np.zeros((4, 6)),
    }
    rows[fault][1] = np.nan if fault == "action" else 999
    with pytest.raises(ValueError, match="Episode 0"):
        kiss.check_episode(rows, 0, 0, 4)
