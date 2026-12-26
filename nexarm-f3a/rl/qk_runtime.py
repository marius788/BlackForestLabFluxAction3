"""Run a Queens Kiss vision policy on the real NexArm: one 10 Hz step per call, robot frame.

QKVisionPolicyRunner builds the observation exactly like QueensKissEnv / ResidualQueensKissEnv
(checked step by step by tests/test_qk_rl.py):
  img  = [scene, wrist] camera frames, each resize_real_frame_84 (cv2 INTER_AREA) -> (6, 84, 84) uint8
  prop = (measured - center) / scale, (cmd - center) / scale, t / horizon   (13,)
         + base action of QKResidualController for a residual policy             (19,)
It keeps the episode state the simulator kept (step counter, commanded pose, residual reference) and
returns each step as three 30 Hz commands interpolating to the new pose, as QueensKissEnv.step sends
them. After the horizon it holds the last command. Commands stay inside qk_task.json cmd_low..cmd_high,
i.e. config/joint_limits_qk.json +- 5 (the client's default --range-margin).

    cloud/server.py --qk-policy outputs/rl/qk_sac/seed0/policy.pt
    cloud/client.py --joint-limits config/joint_limits_qk.json --task "Queens Kiss"
"""

from __future__ import annotations

import json
from pathlib import Path

import common
import numpy as np

FRAME_STRIDE = 3
QK_TASK_FILE = common.RL_DIR / "qk_task.json"


def resize_84(rgb: np.ndarray) -> np.ndarray:
    from qk_env import resize_real_frame_84

    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {rgb.shape} {rgb.dtype}")
    return resize_real_frame_84(rgb)


class QKVisionPolicyRunner:
    def __init__(self, policy_path: Path, task_file: Path = QK_TASK_FILE, device: str = "cpu",
                 push_steps: tuple[int, int] | None = None):
        from qk_vision_models import load_policy

        self.policy = load_policy(Path(policy_path), device)
        self.device = device
        self.kind = self.policy.meta.get("kind", "bc")
        self.read_task(task_file)
        self.residual = self.kind == "residual"
        self.ctrl = None
        if self.residual:
            from qk_expert import QKTracks
            from qk_residual_env import QKResidualController

            self.ctrl = QKResidualController(QKTracks(), self.max_delta, self.low, self.high,
                                             self.policy.meta.get("track_ids"), push_steps=push_steps)
        elif push_steps is not None:
            raise ValueError("push_steps needs a residual policy (there is no recorded track to return to)")
        expected = 13 + (6 if self.residual else 0)
        if self.policy.prop_dim != expected or tuple(self.policy.img_shape) != (6, 84, 84):
            raise ValueError(f"{policy_path}: a {self.kind} policy should read (6, 84, 84) + {expected} values, "
                             f"not {self.policy.img_shape} + {self.policy.prop_dim}")

    def read_task(self, task_file: Path) -> None:
        """Command range, step size and horizon of the task; no episode is running yet."""
        task = json.loads(Path(task_file).read_text(encoding="utf-8"))
        if task.get("task_name") != "queens_kiss":
            raise ValueError(f"{task_file} is not the Queens Kiss task")
        self.horizon = int(task["horizon"])
        self.max_delta = np.asarray(task["max_delta"], dtype=float)
        self.low = np.asarray(task["cmd_low"], dtype=float)
        self.high = np.asarray(task["cmd_high"], dtype=float)
        self.center = (self.low + self.high) / 2.0
        self.scale = np.maximum((self.high - self.low) / 2.0, 1e-3)
        self.t = 0
        self.cmd = np.zeros(6)
        self.started = False

    def reset(self, state) -> None:
        """Start an episode at the measured pose (the simulator starts with cmd = start pose)."""
        self.t = 0
        self.cmd = np.clip(np.asarray(state, dtype=float), self.low, self.high)
        if self.ctrl is not None:
            self.ctrl.reset(self.cmd, self.scale)
        self.started = True

    @property
    def done(self) -> bool:
        return self.t >= self.horizon

    def observation(self, measured, scene_rgb, wrist_rgb) -> dict:
        measured = np.asarray(measured, dtype=float)
        prop = np.concatenate([(measured - self.center) / self.scale, (self.cmd - self.center) / self.scale,
                               [self.t / self.horizon]])
        if self.ctrl is not None:
            prop = np.concatenate([prop, self.ctrl.base(self.t, self.cmd)])
        img = np.concatenate([resize_84(scene_rgb), resize_84(wrist_rgb)], axis=2).transpose(2, 0, 1)
        return {"img": np.ascontiguousarray(img), "prop": prop.astype(np.float32)}

    def step(self, measured, scene_rgb, wrist_rgb) -> list[list[float]]:
        """Next 10 Hz step as FRAME_STRIDE commands at 30 Hz, robot units (degrees, gripper 0..100)."""
        if not self.started:
            raise RuntimeError("call reset() first")
        if self.done:
            return [self.cmd.tolist()] * FRAME_STRIDE
        obs = self.observation(measured, scene_rgb, wrist_rgb)
        action = self.policy.act(obs, self.device)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("Invalid joint action from policy")
        action = np.clip(action, -1.0, 1.0)
        self.last_policy_action = action
        self.last_base_step = None
        if self.ctrl is not None:
            self.last_base_step = obs["prop"][-6:]
            action = self.ctrl.step(self.t, self.cmd, action)
        return self.advance(action)

    def advance(self, action) -> list[list[float]]:
        """Execute one normalised command step."""
        new = np.clip(self.cmd + action * self.max_delta, self.low, self.high)
        commands = [(self.cmd + (new - self.cmd) * k / FRAME_STRIDE).tolist() for k in range(1, FRAME_STRIDE + 1)]
        self.cmd = new
        self.t += 1
        return commands
