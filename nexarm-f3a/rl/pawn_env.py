"""RL environment: move a white pawn two squares forward in the calibrated MuJoCo twin (V2).

The interface matches the course environment (Lab 12, ``NexArmCubeEnv``):

    obs = env.reset()
    obs, reward, done, info = env.step(action)      # action in [-1, 1]^6, info["success"]
    env.obs_dim, env.act_dim, env.max_action

Units are those of the real arm (robot frame of the NexArm, degrees; gripper 0 = open,
100 = closed), so a trained policy talks to cloud/client.py without conversion.

Control runs at 10 Hz. One step moves the commanded joint targets by ``action * max_delta`` and
streams them to the simulated servos in three 30 Hz frames, like the real client does.

Observation = [actor part | privileged part]. The actor part (``actor_dim`` values) only holds
what the real robot also knows: measured joints, commanded joints, start and target square
from the command, and time. The privileged part (pawn pose, jaw contacts, ...) exists only in
simulation and is meant for the critic (asymmetric actor-critic, Pinto et al. 2018).
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import common
import mujoco
import numpy as np
from move_checker import LIFT_M, MoveChecker
from sim import (
    DEFAULT_CAMERA_CONFIG,
    DEFAULT_CONFIG,
    KEYS,
    SCHACH_DIR,
    MujocoRobot,
    square_to_world_xyz,
)
from sim_camera import load_config

SCENE = SCHACH_DIR / "chess_scene.xml"
FRAMES_PER_STEP = 3        # 30 Hz simulator frames per 10 Hz control step

# Domain randomization. Ranges cover what simulation_data/V2.md lists as unmeasured or uncertain.
DEFAULT_DR = {
    "pawn_offset_m": 0.003,      # hand placement of the pawn on its start square, +- in x and y
    "board_offset_m": 0.003,     # board relative to the robot (V2.md: estimates coupled to a few mm)
    "friction": (0.6, 1.2),      # board_friction 1.0 is unmeasured
    "mass": (0.67, 1.33),        # 12 g per piece is an estimate
    "obs_latency_frames": (0, 2),  # extra delay of the joint read-back, in 30 Hz frames
    "joint_noise_deg": 0.3,      # read-back noise
    "start_noise_deg": 2.0,      # around the sampled start pose
}


class PawnMoveEnv:
    REWARD_SCALE = 0.1   # as in the course environment: keeps Q values in a range the critic fits well
    ACTOR_DIM = 17       # measured joints 6, commanded joints 6, start xy 2, target xy 2, time 1
    OBS_DIM = 29         # + privileged: pawn-to-pinch 3, pawn-to-target 3, upright 1, contacts 5

    def __init__(
        self,
        moves: list[str] | None = None,
        randomize: bool = True,
        seed: int | None = None,
        task_file: Path = common.TASK_FILE,
        camera_config: Path = DEFAULT_CAMERA_CONFIG,
        p_home: float = 0.25,
        dr: dict | None = None,
    ):
        task = json.loads(Path(task_file).read_text(encoding="utf-8"))
        self.task = task
        self.moves = moves or task["moves"]
        self.randomize = randomize
        self.p_home = p_home
        self.dr = {**DEFAULT_DR, **(dr or {})}
        self.rng = np.random.default_rng(seed)
        self.horizon = int(task["horizon"])
        self.max_delta = np.asarray(task["max_delta"], dtype=float)
        self.low = np.asarray(task["cmd_low"], dtype=float)
        self.high = np.asarray(task["cmd_high"], dtype=float)
        self.center = (self.low + self.high) / 2
        self.scale = (self.high - self.low) / 2
        self.grasp_offset = np.asarray(task.get("grasp_offset", [0.0, 0.0, 0.02]), dtype=float)

        cfg = load_config(camera_config, dataset=task["dataset"])
        if task["dynamics"] == "action":
            # Commands (not measured states) drive the servos: use the calibrated motor response.
            cfg.setdefault("physics", {}).update(cfg["action_dynamics"])
        self.robot = MujocoRobot(SCENE, fps=30, config_path=DEFAULT_CONFIG, camera_config=cfg)
        robot, m = self.robot, self.robot.model
        self.board = robot.camera_cfg["board"]
        robot.reset()  # arm in the ready pose, all pieces settled on the board
        d = robot.data
        self._snapshot = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.ctrl.copy())
        self._mount = m.body("nexarm_mount").id
        self._mount_pos = m.body_pos[self._mount].copy()
        pieces = [i for i in range(m.nbody) if m.body(i).name.startswith(("w_", "b_"))]
        self._pieces = np.array(pieces)
        self._piece_geoms = np.flatnonzero(np.isin(m.geom_bodyid, pieces))
        self._slab = m.geom("chessboard_slab").id
        self._friction0 = m.geom_friction[:, 0].copy()
        self._mass0 = m.body_mass.copy()
        self._inertia0 = m.body_inertia.copy()
        self._pinch = m.site("pinch_site").id

        self.actor_dim = self.ACTOR_DIM
        self.obs_dim = self.OBS_DIM
        self.act_dim = 6
        self.max_action = 1.0
        self.checker: MoveChecker = None  # type: ignore[assignment]  # set by reset()
        self._rendering = False
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _xy(self, square: str) -> np.ndarray:
        """Nominal square centre relative to the board centre, scaled to about [-1, 1]."""
        x, y, _ = square_to_world_xyz(square, self.board)
        return (np.array([x, y]) - np.asarray(self.board["center_xy"])) / (4 * self.board["square_size"])

    def _measured(self) -> np.ndarray:
        return np.asarray(self.robot.from_sim(self.robot.data.qpos[self.robot.qpos]))

    def _apply_randomization(self) -> None:
        m, dr, rng = self.robot.model, self.dr, self.rng
        if self.randomize:
            mount_delta = rng.uniform(-dr["board_offset_m"], dr["board_offset_m"], 2)
            friction = rng.uniform(*dr["friction"])
            mass = rng.uniform(*dr["mass"])
        else:
            mount_delta, friction, mass = np.zeros(2), 1.0, 1.0
        # Moving the robot mount is the same as moving the board the other way round, and keeps
        # the square coordinates (and the success check) in the world frame unchanged.
        m.body_pos[self._mount] = self._mount_pos + np.array([*mount_delta, 0.0])
        m.geom_friction[:, 0] = self._friction0
        m.geom_friction[self._piece_geoms, 0] *= friction
        m.geom_friction[self._slab, 0] *= friction
        m.body_mass[:] = self._mass0
        m.body_inertia[:] = self._inertia0
        m.body_mass[self._pieces] *= mass
        m.body_inertia[self._pieces] *= mass
        # Refresh derived inverse weights after changing masses and inertias.
        # mj_setConst overwrites the data, which reset() restores right afterwards.
        mujoco.mj_setConst(m, self.robot.data)
        # Report the board relative to the first robot axis, not the mount in world coordinates.
        self.params = {"board_offset_m": (-mount_delta).tolist(), "mount_offset_m": mount_delta.tolist(),
                       "friction": friction, "mass": mass}

    # ------------------------------------------------------------------ gym interface
    def reset(self, move: str | None = None, start_state=None, pawn_offset=None) -> np.ndarray:
        """move like 'e2-e4' (default: random), start_state in robot units (default: sampled)."""
        robot, m, d, rng = self.robot, self.robot.model, self.robot.data, self.rng
        self.move = move or self.moves[rng.integers(len(self.moves))]
        start_sq, end_sq = self.move.split("-")
        self._apply_randomization()
        qpos, qvel, act, ctrl = self._snapshot
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = qpos, qvel, act, ctrl

        if pawn_offset is None:
            r = self.dr["pawn_offset_m"] if self.randomize else 0.0
            pawn_offset = rng.uniform(-r, r, 2)
        joint = m.joint(f"w_pawn_{start_sq}_joint")
        d.qpos[joint.qposadr[0]:joint.qposadr[0] + 2] += np.asarray(pawn_offset, dtype=float)
        self.params["pawn_offset_m"] = np.asarray(pawn_offset, dtype=float).tolist()

        if start_state is None:
            if rng.random() < self.p_home:
                start_state = np.asarray(self.task["home_pose"], dtype=float)
            else:
                poses = self.task["start_poses"][self.move]
                start_state = np.asarray(poses[rng.integers(len(poses))], dtype=float)
            if self.randomize:
                start_state = start_state + np.r_[rng.normal(0, self.dr["start_noise_deg"], 5), 0.0]
        start_state = np.clip(np.asarray(start_state, dtype=float), self.low, self.high)
        robot.set_initial_pose(start_state.tolist())   # also runs mj_forward
        robot._frame_buffers.clear()

        self.checker = MoveChecker(robot, start_sq, end_sq)
        self.cmd = start_state.copy()
        lo, hi = self.dr["obs_latency_frames"] if self.randomize else (0, 0)
        self.latency = int(rng.integers(lo, hi + 1))
        self._history = collections.deque([self._measured()] * (self.latency + 1), maxlen=self.latency + 1)
        self.start_xy, self.goal_xy = self._xy(start_sq), self._xy(end_sq)
        self.t = 0
        self.frame = 0
        self.max_lift = 0.0
        self.violations = set()
        self._progress = 0.0
        self._success_paid = False
        self.ret = 0.0
        self._last_valid_obs = self._obs()
        return self._last_valid_obs.copy()

    def physics_stable(self, expected_time: float) -> bool:
        """Detect auto-resets, solver warnings and finite but impossible pawn positions."""
        data, checker = self.robot.data, self.checker
        return bool(math.isclose(data.time, expected_time, abs_tol=1e-8)
                    and not data.warning.number.any()
                    and np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                    and np.isfinite(data.qacc).all()
                    and checker.peak - checker.goal[2] <= common.PAWN_LIMIT_M
                    and np.max(np.abs(checker.pawn.xpos - checker.goal)) <= common.PAWN_LIMIT_M)

    def step(self, action):
        a = np.asarray(action, dtype=float)
        if a.shape != (self.act_dim,) or not np.isfinite(a).all():
            raise ValueError("Expected six finite joint actions")
        a = np.clip(a, -self.max_action, self.max_action)
        new_cmd = np.clip(self.cmd + a * self.max_delta, self.low, self.high)
        touched = False

        def observe():
            nonlocal touched
            self.checker.observe()
            touched |= self.checker.touched_now

        for k in range(1, FRAMES_PER_STEP + 1):
            target = self.cmd + (new_cmd - self.cmd) * k / FRAMES_PER_STEP
            self.checker.frame = self.frame
            data = self.robot.data
            expected_time = data.time + 1 / self.robot.fps
            self.robot.send_action(dict(zip(KEYS, target.tolist(), strict=True)), on_substep=observe)
            self.frame += 1
            # MuJoCo can reset the scene automatically after a numerical failure.
            # A reset board must not be counted as a continuation of the move.
            if not self.physics_stable(expected_time):
                self.t += 1
                return self._last_valid_obs.copy(), 0.0, True, {
                    "success": False, "move": self.move, "max_lift": self.max_lift,
                    "checks": {"physics_stable": False}, "failed_checks": "physics_stable",
                    "params": self.params, "warning_counts": data.warning.number.tolist(),
                    "frame": self.frame,
                }
            self._history.append(self._measured())
            if self._rendering:
                self._frames.append(self.robot.render("scene"))
        self.cmd = new_cmd
        self.t += 1

        reward, info = self._reward(touched)
        self.ret += reward
        done = self.t >= self.horizon
        info.update({"success": self.checker.success(), "max_lift": self.max_lift, "move": self.move})
        if done:
            info["checks"] = self.checker.checks()
            info["failed_checks"] = " ".join(k for k, ok in info["checks"].items() if not ok)
            info["params"] = self.params
        self._last_valid_obs = self._obs()
        return self._last_valid_obs.copy(), float(reward), done, info

    def _reward(self, touched: bool) -> tuple[float, dict]:
        """Staged shaping as in the course environment: reach, grasp, lift, carry, place, success."""
        c, d = self.checker, self.robot.data
        pawn = c.pawn.xpos
        pinch = d.site_xpos[self._pinch]
        both = c.left_touch and c.right_touch
        lift = float(pawn[2] - c.goal[2])
        self.max_lift = max(self.max_lift, lift)
        r = 0.0
        if not both:     # reach: bring the pinch point to the grasp point on the pawn
            r += 0.5 * (1.0 - math.tanh(20.0 * np.linalg.norm(pinch - (pawn + self.grasp_offset))))
        else:            # grasp, then lift
            r += 0.25 + 2.0 * min(max(lift / LIFT_M, 0.0), 1.0)
        if c.held:       # carry: pawn towards the target square
            r += 1.0 - math.tanh(20.0 * np.linalg.norm(pawn[:2] - c.goal[:2]))
        on_target = (np.max(np.abs(pawn[:2] - c.goal[:2])) < c.half and abs(lift) < 0.003
                     and pawn_upright(c))
        if on_target:
            r += 1.0
        checks = c.checks()
        # Pay for progress once. Holding a pawn indefinitely must not outscore placing it.
        progress = r
        r = progress - self._progress
        self._progress = progress
        success = all(checks.values())
        if success and not self._success_paid:
            r += 10.0
            self._success_paid = True
        elif self.t == self.horizon and self._success_paid and not success:
            r -= 10.0  # a transient placement did not survive the final checks
        # Penalties: every step with an arm contact on another piece, and once for each lasting damage.
        if touched:
            r -= 5.0
        for name in ("neighbors", "board_penetration"):
            if not checks[name] and name not in self.violations:
                self.violations.add(name)
                r -= 5.0
        return r * self.REWARD_SCALE, {"lift": lift, "both_jaws": both, "on_target": on_target}

    def _obs(self) -> np.ndarray:
        rng, c, d = self.rng, self.checker, self.robot.data
        measured = self._history[0].copy()
        if self.randomize:
            measured[:5] += rng.normal(0, self.dr["joint_noise_deg"], 5)
        actor = np.concatenate([
            (measured - self.center) / self.scale,
            (self.cmd - self.center) / self.scale,
            self.start_xy, self.goal_xy,
            [self.t / self.horizon],
        ])
        pawn = c.pawn.xpos
        pinch = d.site_xpos[self._pinch]
        privileged = np.concatenate([
            (pawn + self.grasp_offset - pinch) * common.PAWN_FEATURE_SCALE,
            (pawn - c.goal) * common.PAWN_FEATURE_SCALE,
            [c.pawn.xmat[8]],
            [c.left_touch, c.right_touch, c.held, c.settled, bool(c.touched)],
        ])
        return np.concatenate([actor, privileged]).astype(np.float32)

    # ------------------------------------------------------------------ helpers for policies and videos
    def actor_obs(self, obs: np.ndarray) -> np.ndarray:
        return obs[..., :self.actor_dim]

    def start_recording(self) -> None:
        """Render the calibrated scene camera for every 30 Hz frame from now on (slow)."""
        robot = self.robot
        if robot.renderer is None:
            d = robot.data
            saved = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.ctrl.copy())
            robot.connect()   # creates the renderers and resets the scene ...
            d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = saved   # ... so put the episode back
            mujoco.mj_forward(robot.model, d)
        self._rendering, self._frames = True, []

    def stop_recording(self) -> list[np.ndarray]:
        self._rendering = False
        return self._frames


def pawn_upright(checker: MoveChecker) -> bool:
    return bool(checker.pawn.xmat[8] >= checker.upright_cos)
