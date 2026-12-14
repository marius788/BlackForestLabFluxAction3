"""Run a trained pawn policy outside the simulator: one 10 Hz step per call, robot frame.

PolicyRunner builds the actor observation exactly like PawnMoveEnv / ResidualPawnEnv (checked step
by step by tests/test_rl_runtime.py) from what the real arm reports: the measured joints. It keeps
the episode state the simulator kept: step counter, commanded pose and, for a residual policy, the
demonstration its base controller follows. cloud/server.py --rl-policy serves it to cloud/client.py.

Each step returns three 30 Hz commands that interpolate to the new pose, as PawnMoveEnv.step sends
them. After the episode length (pawn_task.json horizon) the runner holds the last command.

Also writes the joint limits file the client needs for this policy (see write_client_limits):
    uv run --project plugin --with mujoco python rl/runtime.py --write-client-limits
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common
import numpy as np
from agents import load_policy
from base_policy import FRAME_STRIDE, TRACKS_FILE, DemoTracker

ACTOR_DIM = 17                      # PawnMoveEnv.ACTOR_DIM, without importing the simulator
CLIENT_LIMITS = common.REPO / "config" / "joint_limits_rl.json"


class PolicyRunner:
    def __init__(self, policy_path: Path, task_file: Path = common.TASK_FILE, tracks_file: Path = TRACKS_FILE):
        from sim import DEFAULT_CAMERA_CONFIG, square_to_world_xyz
        from sim_camera import load_config

        self.policy = load_policy(Path(policy_path))
        self.kind = self.policy.meta.get("kind", "bc")
        task = json.loads(Path(task_file).read_text(encoding="utf-8"))
        self.moves = list(task["moves"])
        self.horizon = int(task["horizon"])
        self.max_delta = np.asarray(task["max_delta"], dtype=float)
        self.low = np.asarray(task["cmd_low"], dtype=float)
        self.high = np.asarray(task["cmd_high"], dtype=float)
        self.center = (self.low + self.high) / 2
        self.scale = (self.high - self.low) / 2
        self.board = load_config(DEFAULT_CAMERA_CONFIG, dataset=task["dataset"])["board"]
        self._square_to_world = square_to_world_xyz
        self.residual = self.kind == "residual"
        self.tracker = DemoTracker(tracks_file) if self.residual else None
        expected = ACTOR_DIM + (6 if self.residual else 0)
        if self.policy.obs_dim != expected:
            raise ValueError(f"{policy_path}: a {self.kind} policy should read {expected} values, "
                             f"not {self.policy.obs_dim}")
        self.move: str | None = None
        self.t = 0
        self.cmd = np.zeros(6)
        self.start_xy = self.goal_xy = np.zeros(2)

    def _xy(self, square: str) -> np.ndarray:
        """Same as PawnMoveEnv._xy: square centre relative to the board centre, about [-1, 1]."""
        x, y, _ = self._square_to_world(square, self.board)
        return (np.array([x, y]) - np.asarray(self.board["center_xy"])) / (4 * self.board["square_size"])

    def reset(self, task: str, state) -> None:
        """Start an episode for a task like 'move the white pawn from e2 to e4' at the measured pose."""
        from move_checker import parse_task

        start, end = parse_task(task)
        move = f"{start}-{end}"
        if move not in self.moves:
            raise ValueError(f"this policy was trained for {', '.join(self.moves)}, not {move}")
        self.move, self.t = move, 0
        self.cmd = np.clip(np.asarray(state, dtype=float), self.low, self.high)
        self.start_xy, self.goal_xy = self._xy(start), self._xy(end)
        if self.tracker is not None:
            self.tracker.select(move, self.cmd, self.scale)

    @property
    def done(self) -> bool:
        return self.t >= self.horizon

    def observation(self, measured) -> np.ndarray:
        """The actor's input, as the simulator builds it (float32)."""
        measured = np.asarray(measured, dtype=float)
        actor = np.concatenate([
            (measured - self.center) / self.scale,
            (self.cmd - self.center) / self.scale,
            self.start_xy, self.goal_xy,
            [self.t / self.horizon],
        ]).astype(np.float32)
        if self.tracker is not None:
            base = self.tracker.action(self.t, self.cmd, self.max_delta)
            actor = np.concatenate([actor, base]).astype(np.float32)
        return actor

    def step(self, measured) -> list[list[float]]:
        """Next 10 Hz step as FRAME_STRIDE commands at 30 Hz, in robot units."""
        assert self.move is not None, "call reset() first"
        if self.done:
            return [self.cmd.tolist()] * FRAME_STRIDE
        action = self.policy.act(self.observation(measured))
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("Invalid joint action from policy")
        action = np.clip(action, -1.0, 1.0)
        if self.tracker is not None:
            base = self.tracker.action(self.t, self.cmd, self.max_delta)
            action = self.tracker.bounded_step(self.t, self.cmd, self.max_delta, self.low, self.high,
                                               base, action)
        new = np.clip(self.cmd + action * self.max_delta, self.low, self.high)
        commands = [(self.cmd + (new - self.cmd) * k / FRAME_STRIDE).tolist() for k in range(1, FRAME_STRIDE + 1)]
        self.cmd = new
        self.t += 1
        return commands


def write_client_limits(source: Path = common.REPO / "config" / "joint_limits.json",
                        out: Path = CLIENT_LIMITS) -> Path:
    """Joint limits for cloud/client.py when it runs an rl/ policy.

    config/joint_limits.json is already in the robot frame, but it carries 'converted_from' because
    the dataset was converted to SO-101 conventions. The client then insists on a server that
    converts the joint frame. That is right for the FLUX adapter, but wrong for the rl/ policies,
    which were trained in the robot frame. Same ranges and start pose, without that marker. The
    environment's command limits are exactly these ranges +- the client's default --range-margin 5.
    """
    limits = json.loads(source.read_text(encoding="utf-8"))
    if limits.get("frame") != "robot":
        raise ValueError(f"{source} is not in the robot frame")
    limits.pop("converted_from", None)
    limits["note"] = (f"copy of {source.name} without 'converted_from', for the rl/ policies (trained in the "
                      "robot frame); written by rl/runtime.py --write-client-limits")
    out.write_text(json.dumps(limits, indent=2) + "\n", encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-client-limits", action="store_true", help=f"write {CLIENT_LIMITS.name}")
    args = parser.parse_args()
    if args.write_client_limits:
        print(f"-> {write_client_limits()}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
