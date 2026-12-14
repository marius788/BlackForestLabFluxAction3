"""rl/move_checker.py must judge recorded replays exactly like cloud/check_pawn_replays.py.

Needs the real dataset (NEXARM_V2_SOURCE or the Google Drive default); skipped without it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import common  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (common.DEFAULT_SOURCE / "meta" / "info.json").is_file(), reason="dataset not available"
)


@pytest.mark.parametrize("episode", [33, 3])  # 33 passes, 3 fails (jaw touches the e2 pawn)
def test_checker_matches_screen_move(episode):
    import check_pawn_replays
    import sim_record as record
    from move_checker import MoveChecker, parse_task
    from sim import KEYS, MujocoRobot

    source = common.DEFAULT_SOURCE
    info, episodes, tasks = record.load_reference_metadata(source)
    mapping = record.replay_mapping(source, info)
    row = episodes[episodes.episode_index == episode].iloc[0]
    data = record.load_episode_dataframe(source, row, info)
    task = tasks[int(data.task_index.unique()[0])]
    states = record.robot_values(np.stack(data["observation.state"]), mapping)

    def fresh_robot():
        robot = MujocoRobot(record.DEFAULT_SCENE, fps=info["fps"], config_path=record.DEFAULT_CONFIG,
                            camera_config=record.replay_camera_config(source, record.DEFAULT_CAMERA_CONFIG))
        record._apply_initial_episode_state(robot, episode, states[0])
        return robot

    expected = check_pawn_replays.screen_move(fresh_robot(), task, states)

    robot = fresh_robot()
    checker = MoveChecker(robot, *parse_task(task))
    for frame, command in enumerate(states):
        checker.frame = frame
        robot.send_action(dict(zip(KEYS, command.tolist(), strict=True)), on_substep=checker.observe)
    assert checker.result() == expected
    assert expected["passed"] is (episode == 33)
