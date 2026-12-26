"""Queens Kiss on free squares on the real NexArm (phase 1): QKVisionPolicyRunner with a computed base track.

The pair of squares comes with the task text ("Queens Kiss d4 c5"). The track is computed from the measured start pose
and the network reads the pair as four extra values, with the same code as GoalQueensKissEnv (tests/test_qk_goal.py
compares both step by step). After phase 1 the arm holds still above the pieces. Without a network the arm drives the
computed track alone, for the first runs and as the comparison with the network.

A network that was trained without the base track drives alone. The computed track then only watches: when the gripper
gets further than MAX_OFF_MM away from it, the arm holds still for the rest of the episode.

    cloud/server.py --qk-goal --qk-policy outputs/rl/qk_goal/seed0/best.pt          # or only --qk-goal: track alone
    cloud/client.py --joint-limits config/joint_limits_qk_goal.json --range-margin 5.05 --task "Queens Kiss d4 c5"
    tools/run_qk_goal.ps1 -Pair d4c5 -DryRun                                           # both together
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from qk_goal_env import (goal_board_mm, goal_controller, goal_features, goal_planner, prop_dim,
                         start_goal_episode)
from qk_goal_tracks import GOAL_TASK_FILE, GoalTracks, split_pair
from qk_runtime import QKVisionPolicyRunner

MAX_OFF_MM = 60.0


def pair_from_task(task: str) -> str:
    """'Queens Kiss d4 c5' -> 'd4c5': first the Queen's square, then the King's."""
    squares = re.findall(r"(?<![a-z0-9])(?:[a-h][1-8]){1,2}(?![a-z0-9])", task.lower())
    if len("".join(squares)) != 4:
        raise ValueError(f"task {task!r}: needs the Queen's and the King's square, for example 'Queens Kiss d4 c5'")
    return "".join(split_pair("".join(squares)))


class NoCorrection:
    """Stands in for a network: the residual is zero."""

    meta = {"kind": "goal", "track": True}
    prop_dim, img_shape = prop_dim(track=True), (6, 84, 84)

    def act(self, obs, device="cpu") -> np.ndarray:
        return np.zeros(6)


class QKGoalPolicyRunner(QKVisionPolicyRunner):
    def __init__(self, policy_path: Path | None = None, device: str = "cpu"):
        from qk_vision_models import load_policy

        self.policy = NoCorrection() if policy_path is None else load_policy(Path(policy_path), device)
        self.device = device
        meta = self.policy.meta
        self.kind, self.track = meta.get("kind"), meta.get("track", True)
        if (self.kind, self.policy.prop_dim, tuple(self.policy.img_shape)) != ("goal", prop_dim(self.track), (6, 84, 84)):
            raise ValueError(f"{policy_path}: not a policy of rl/qk_goal_train.py (kind {self.kind}, "
                             f"{self.policy.prop_dim} values)")
        self.read_task(GOAL_TASK_FILE)
        self.planner = goal_planner(self.track)
        self.board_mm = tuple(meta.get("board_mm") or goal_board_mm("real_sharp"))
        self.ctrl = goal_controller(GoalTracks(self.planner), self.max_delta, self.low, self.high, self.track)
        self.pair, self.stopped = "", ""

    def reset(self, state, pair: str | None = None) -> None:
        """Start an episode at the measured pose. Raises ValueError with the reason if the arm cannot do the pair."""
        self.started, self.stopped = False, ""
        self.pair = "".join(split_pair(pair or self.pair))
        self.t = 0
        self.cmd = np.clip(np.asarray(state, dtype=float), self.low, self.high)
        plan = self.planner.plan(self.pair, self.cmd, board=self.board_mm)
        if not plan.ok:
            raise ValueError(f"{self.pair}: {'; '.join(plan.problems)}")
        start_goal_episode(self.ctrl, plan, self.cmd, self.scale)
        self.goal = goal_features(self.pair)
        self.way = self.planner.arm.fk(plan.rows)[0]
        self.started = True

    @property
    def done(self) -> bool:
        """Phase 1 ends when the arm has risen above the pieces; from there on it holds still, as in the simulation."""
        return bool(self.stopped) or self.t >= min(self.horizon, self.ctrl.split)

    def observation(self, measured, scene_rgb, wrist_rgb) -> dict:
        obs = super().observation(measured, scene_rgb, wrist_rgb)
        return {**obs, "prop": np.concatenate([obs["prop"], self.goal])}

    def step(self, measured, scene_rgb, wrist_rgb) -> list[list[float]]:
        if not self.track:
            return self.step_alone(measured, scene_rgb, wrist_rgb)
        base = None if not self.started or self.done else self.ctrl.base(self.t, self.cmd)
        commands = super().step(measured, scene_rgb, wrist_rgb)
        self.last_base_step = base                       # the parent class reads the last six values
        while self.ctrl.in_swing(self.t):                # the whole swing in one plan, a pause would brake the Queen
            commands += self.advance(self.ctrl.step(self.t, self.cmd, self.last_policy_action))
        return commands

    def step_alone(self, measured, scene_rgb, wrist_rgb) -> list[list[float]]:
        """Step of a network without base track. Inside the swing it answers again from the same pictures."""
        before, commands = self.cmd.copy(), super().step(measured, scene_rgb, wrist_rgb)
        while self.started and not self.done and self.ctrl.in_swing(self.t):
            commands += super().step(measured, scene_rgb, wrist_rgb)
        off = self.off_track_mm()
        if not self.done and off > MAX_OFF_MM:
            self.stopped = f"{self.pair}: network {off:.0f} mm away from the computed track at step {self.t}, arm holds still"
            print(self.stopped, flush=True)
            self.cmd = before
            return [before.tolist()] * len(commands)
        return commands

    def off_track_mm(self) -> float:
        """Distance of the commanded gripper position from the computed track, up to three steps early or late."""
        near = self.way[max(self.t - 3, 0):self.t + 4]
        return float(np.linalg.norm(near - self.planner.arm.fk(self.cmd[None])[0], axis=1).min())
