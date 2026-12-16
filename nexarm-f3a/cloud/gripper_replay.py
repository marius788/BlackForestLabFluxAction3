"""V2 replay inputs on a common 30 Hz clock, in the NexArm joint frame."""

from dataclasses import dataclass

import numpy as np
import sim_record as record
from pawn_variants import vary_path

MODES = ("state", "action", "hybrid", "calibrated", "hybrid-calibrated")
TRAIN_EPISODES = (*range(40), *range(46, 70), *range(76, 83))


@dataclass(frozen=True)
class Replay:
    state: np.ndarray
    action: np.ndarray
    commands: np.ndarray
    source_frames: np.ndarray


def prepare_replay(frame, mapping, mode, speed=1.0):
    if mode not in MODES or speed not in (0.9, 1.0, 1.1):
        raise ValueError(f"Unsupported replay mode or speed: {mode}, {speed}")
    states = record.robot_values(np.stack(frame["observation.state"]), mapping)
    actions = record.robot_values(np.stack(frame["action"]), mapping)
    if len(states) < 3 or states.shape != actions.shape or states.shape[1:] != (6,):
        raise ValueError("Expected paired (N, 6) states and commands")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite replay inputs")
    source = np.arange(len(states))
    target = np.linspace(0, source[-1], round(source[-1] / speed) + 1)
    state = (
        vary_path(states, speed, 0)
        if mode == "state"
        else np.column_stack([np.interp(target, source, col) for col in states.T])
    )
    # Commands on the physical bus are held until the next write. A time-warped
    # command therefore takes the most recent source value on the output clock.
    action = actions[np.floor(target).astype(int)]
    if mode == "state":
        commands = state
    elif mode in ("hybrid", "hybrid-calibrated"):
        commands = state.copy()
        commands[:, -1] = action[:, -1]
    else:
        commands = action
    return Replay(state, action, commands, target)


def camera_config(source, mode):
    cfg = record.replay_camera_config(source, drive="action" if mode == "calibrated" else "state")
    if mode == "hybrid-calibrated":
        gripper_scale = cfg["action_dynamics"]["servo_kv_scale"][-1]
        cfg["physics"]["servo_kv_scale"] = [1.0] * 5 + [gripper_scale]
    return cfg
