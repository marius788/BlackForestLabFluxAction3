"""Queens Kiss in three stages on the real NexArm (the split pipeline of qk_phase2_env.py, robot frame).

  stage 1  model 1, a phase-1 vision policy (rl/qk_runtime.QKVisionPolicyRunner), until the hand-over
           step `split` (the base track's Queen release + RELEASE_HOLD + 1, as Phase2Env and
           vision.pipeline_demo use it).
  stage 2  model 2's base lifts the pinch 6 cm (QKScriptedExpert._plan_lift) and waits `wait_steps`
           10 Hz steps, both with model 2's residual (as Phase2Env). Then the arm holds still while the
           board camera measures the King: vision.inference.NeuralPoseProvider (Multi48) on a burst of
           native 640x480 scene frames with the Stability gate (4 frames over >= 0.3 s, <= 3 mm, <= 7 deg).
           The burst is collected first and measured afterwards, so the ~0.5 s per frame of the laptop CPU
           does not break the gate's 0.16 s frame spacing. No valid measurement -> stop before the grasp.
           With a park pose (server --qk-park, default the training start pose) the arm first moves out of
           the camera's view of the board, measures there and returns to the lifted pose; model 2 and its
           progress counter are paused meanwhile. An abort holds the last command (the park pose).
  stage 3  model 2 (rl/qk_phase2_train.py, state residual SAC): QKPhase2Base plans the IK pick-and-toss
           from the measured pose; the 38-D actor observation is built exactly as Phase2Env._obs.

Model 2's base needs forward kinematics (pinch site) and IK. A MuJoCo QueensKissEnv serves as a
kinematic shadow: before every step its arm is set to the measured real joints. Its physics never runs.

Every step returns robot-frame commands (degrees, gripper 0..100): three 30 Hz commands per 10 Hz step,
one command per request while measuring (fast requests = densely spaced frames).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import common  # noqa: F401  (sys.path for cloud/ and rl/)

ROOT = Path(__file__).resolve().parents[1]
FRAME_STRIDE = 3
MEASURE_MIN_FRAMES = 4
MEASURE_MIN_SPAN_S = 0.32      # the gate wants >= 0.3 s
MEASURE_MAX_GAP_S = 0.15       # the gate resets above 0.16 s between frames
MEASURE_WINDOW_S = 0.44        # the gate keeps 0.45 s
# Parking for the measurement: with the arm above e5 Multi48 put King keypoints onto the arm
# (qk3_real_01, 2026-12-21: 8/8 bursts ambiguous_support). The arm moves to a park pose outside the board
# (default: the training start pose), the camera measures, then the arm returns to the lifted pose and
# model 2 goes on exactly as in Phase2Env. Joint-space min-jerk moves; lift pose -> start pose keeps every
# arm geom >= 77 mm above the board surface (MuJoCo bounding spheres).
PARK_SPEED_DEG_S = 35.0        # peak joint speed of the park moves
PARK_TOL_DEG = 3.0             # max |measured - target| over the five arm joints to count as arrived
PARK_SETTLE_STEPS = 5          # 10 Hz steps to hold the target before measuring / handing back
PARK_TIMEOUT_STEPS = 40        # 10 Hz steps after the move without arriving -> abort


class QKPipelineRunner:
    def __init__(self, model1: Path, model2: Path, weights: Path, calibration: Path, wait_steps: int = 12,
                 max_bursts: int = 8, grid_max_px: float = 3.0, device: str = "cpu", park=None,
                 push_steps: tuple[int, int] | None = None):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import mujoco
        from agents import load_policy
        from qk_env import QueensKissEnv
        from qk_expert import QKTracks
        from qk_phase2_env import ACTOR_DIM, RES_SCALE, STAGES, TOSS_SPEED_SCALE
        from qk_runtime import QKVisionPolicyRunner
        from vision.geometry import SceneCamera
        from vision.inference import NeuralPoseProvider, grid_residual

        self._mujoco = mujoco
        self._grid_residual = grid_residual
        self.stages = STAGES
        self.m1 = QKVisionPolicyRunner(Path(model1), device=device, push_steps=push_steps)
        self.policy2 = load_policy(Path(model2))
        if self.policy2.obs_dim != ACTOR_DIM:
            raise ValueError(f"{model2}: expected the {ACTOR_DIM}-D phase-2 actor, got {self.policy2.obs_dim}")
        meta = self.policy2.meta
        self.res_scale = np.asarray(meta.get("res_scale") or RES_SCALE, dtype=float)
        self.toss_speed_scale = float(meta.get("toss_speed_scale") or TOSS_SPEED_SCALE)
        self.shadow = QueensKissEnv(randomize=False, render_images=False)
        self.base = _real_base_class()(self.shadow, QKTracks(), meta.get("track_ids"), toss=meta.get("toss", "scripted"))
        e = self.shadow
        self.max_delta = np.asarray(e.max_delta, dtype=float).copy()
        self.low, self.high, self.center, self.scale = e.low, e.high, e.center, e.scale
        self.horizon = int(e.horizon)
        if not 3 <= int(wait_steps) <= 30:
            raise ValueError("wait_steps must be 3..30 (10 Hz steps)")
        self.wait_steps = int(wait_steps)
        self.max_bursts = int(max_bursts)
        self.grid_max_px = float(grid_max_px)
        if calibration is None:  # the simulator's nominal V3 camera (tests in MuJoCo)
            from vision.geometry import params

            self.calibration_accepted, self.cam = True, SceneCamera(params())
        else:
            report = json.loads(Path(calibration).read_text(encoding="utf-8"))
            self.calibration_accepted = bool(report.get("accepted"))
            self.cam = SceneCamera(report["camera"])
        self.provider = NeuralPoseProvider(str(weights), self.cam)
        if park is None:
            self.park = None
        else:
            self.park = np.asarray(park, dtype=float)[:5]
            if self.park.shape != (5,) or not np.isfinite(self.park).all():
                raise ValueError("park needs five arm joint angles (degrees)")
            if np.any(self.park < self.low[:5]) or np.any(self.park > self.high[:5]):
                raise ValueError(f"park pose {self.park.tolist()} outside the command limits")
        self.names = {"model1": str(model1), "model2": str(model2), "weights": str(weights),
                      "calibration": str(calibration), "park": None if self.park is None else self.park.tolist()}
        self.events: list[dict] = []
        self.started = False

    # ------------------------------------------------------------------ episode
    def reset(self, state) -> None:
        self.m1.reset(state)
        ctrl = self.m1.ctrl
        if ctrl is not None:
            self.split = int(ctrl.split)
            self.track = int(ctrl.track)
        else:  # a BC / SAC model 1 has no base track: the task's mean hand-over step
            task = json.loads((common.RL_DIR / "qk_task.json").read_text(encoding="utf-8"))
            self.split = int(task["phase2_split_step"])
            self.track = -1
        self.stage = "model1"
        self.cmd = np.asarray(self.m1.cmd, dtype=float).copy()
        self.t = 0
        self.t0 = 0
        self.frames: list[tuple[float, np.ndarray]] = []
        self.bursts = 0
        self.measurement: dict | None = None
        self.pending: tuple[np.ndarray, np.ndarray] | None = None  # valid measurement, planned after the return
        self.sent = self.cmd.copy()  # last command sent: held while measuring and after an abort
        self.move: dict | None = None
        self.abort_reason = ""
        self.events = []
        self.started = True
        self._event("start", state=[round(float(v), 2) for v in state], track=self.track, split=self.split)

    def _event(self, kind: str, **info) -> None:
        row = {"event": kind, "t": int(getattr(self, "t", 0)), "stage": getattr(self, "stage", ""), **info}
        self.events.append(row)
        print("qk pipeline:", json.dumps(row), flush=True)

    @property
    def done(self) -> bool:
        return self.stage in ("abort", "done")

    def step(self, measured, scene_rgb, wrist_rgb, now: float | None = None) -> list[list[float]]:
        if not self.started:
            raise RuntimeError("call reset() first")
        measured = np.asarray(measured, dtype=float)
        now = time.perf_counter() if now is None else float(now)
        commands = self._step(measured, scene_rgb, wrist_rgb, now)
        self.sent = np.asarray(commands[-1], dtype=float).copy()
        return commands

    def _step(self, measured, scene_rgb, wrist_rgb, now: float) -> list[list[float]]:
        if self.stage == "model1":
            if self.m1.t < self.split:
                commands = self.m1.step(measured, scene_rgb, wrist_rgb)
                self.cmd, self.t = np.asarray(self.m1.cmd, dtype=float).copy(), int(self.m1.t)
                return commands
            self._handover(measured)
        if self.stage in ("lift", "settle"):
            commands = self._model2_step(measured)
            b = self.base
            if self.stage == "lift" and b._lift_done:
                self.stage = "settle"
                self._event("lifted", pinch=np.round(b._pinch(), 4).tolist())
            if self.stage == "settle" and b._settle_t > self.wait_steps:
                if self.park is not None:
                    self._start_move(np.r_[self.park, commands[-1][5]], "park_out", start=commands[-1])
                else:
                    self._start_measure()
            return commands
        if self.stage in ("park_out", "park_back"):
            return self._move_step(measured)
        if self.stage == "measure":
            self._measure(scene_rgb, now)
            if self.stage in ("measure", "abort", "park_back"):
                return [self.sent.tolist()]
        if self.stage == "model2":
            if self.t >= self.horizon:
                self.stage = "done"
                self._event("horizon")
            else:
                return self._model2_step(measured)
        return [self.sent.tolist()] * FRAME_STRIDE

    def _start_measure(self) -> None:
        self.stage = "measure"
        self.frames = []
        self._event("measure_start")

    # ------------------------------------------------------------------ park moves (model 2 paused)
    def _start_move(self, target, stage: str, start=None) -> None:
        """Min-jerk joint move from the last sent command to target; t and model 2's base stay frozen."""
        start = np.asarray(self.sent if start is None else start, dtype=float).copy()
        target = np.clip(np.asarray(target, dtype=float), self.low, self.high)
        span = float(np.max(np.abs(target[:5] - start[:5])))
        steps = max(5, int(np.ceil(1.875 * span / PARK_SPEED_DEG_S / 0.1)))  # 10 Hz steps
        self.move = dict(start=start, target=target, steps=steps, k=0, hold=0)
        self.stage = stage
        self._event(stage, target=np.round(target, 2).tolist(), seconds=round(steps * 0.1, 1))

    def _move_step(self, measured) -> list[list[float]]:
        m = self.move
        assert m is not None
        if m["k"] < m["steps"]:
            commands = []
            for j in range(1, FRAME_STRIDE + 1):
                s = (m["k"] * FRAME_STRIDE + j) / (m["steps"] * FRAME_STRIDE)
                blend = s ** 3 * (10 - 15 * s + 6 * s * s)
                commands.append((m["start"] + (m["target"] - m["start"]) * blend).tolist())
            m["k"] += 1
            return commands
        error = float(np.max(np.abs(np.asarray(measured, dtype=float)[:5] - m["target"][:5])))
        m["hold"] += 1
        if error <= PARK_TOL_DEG and m["hold"] >= PARK_SETTLE_STEPS:
            self._event("arrived", error_deg=round(error, 2), hold_steps=m["hold"])
            if self.stage == "park_out":
                self._start_measure()
            else:
                self.move = None
                self._sync(measured)
                assert self.pending is not None
                point, axis = self.pending
                self._plan(point, axis)
        elif m["hold"] > PARK_TIMEOUT_STEPS:
            self._abort(f"{self.stage}: arm did not reach the target (max error {error:.1f} deg)")
        return [m["target"].tolist()] * FRAME_STRIDE

    # ------------------------------------------------------------------ stage 1 -> 2
    def _handover(self, measured) -> None:
        e, b = self.shadow, self.base
        self.cmd = np.asarray(self.m1.cmd, dtype=float).copy()
        self.t = self.t0 = int(self.m1.t)
        self._sync(measured)
        b.reset()
        b.mode, b._settle_t, b._lift_done = "lift", 0, False
        b._plan_lift()
        self.stage = "lift"
        self._event("handover", cmd=np.round(self.cmd, 2).tolist(), pinch=np.round(b._pinch(), 4).tolist(),
                    lift_target=np.round(b.plan[0].q, 2).tolist())

    def _sync(self, measured) -> None:
        """Shadow arm = measured real joints; shadow cmd / t = the runner's."""
        e = self.shadow
        e._set_arm(np.asarray(measured, dtype=float))
        self._mujoco.mj_forward(e.robot.model, e.robot.data)
        e.cmd = self.cmd.copy()
        e.t = self.t
        e.max_delta = self.max_delta.copy()

    # ------------------------------------------------------------------ stage 2: measurement
    def _measure(self, scene_rgb, now: float) -> None:
        rgb = np.asarray(scene_rgb)
        if rgb.shape != (480, 640, 3):
            self._abort(f"scene frame {rgb.shape}, the King measurement needs native 640x480 "
                        "(client --scene-size 640x480)")
            return
        if self.frames and np.array_equal(rgb, self.frames[-1][1]):
            return  # same camera frame twice: wait for a new one (a frozen camera ends in the timeout)
        if self.frames and now - self.frames[-1][0] > MEASURE_MAX_GAP_S:
            self.frames = []
        self.frames.append((now, rgb.copy()))
        while now - self.frames[0][0] > MEASURE_WINDOW_S:
            self.frames.pop(0)
        if len(self.frames) < MEASURE_MIN_FRAMES or now - self.frames[0][0] < MEASURE_MIN_SPAN_S:
            return
        from vision.inference import Stability

        burst = pick_burst(self.frames)
        tic = time.perf_counter()
        grid = float(self._grid_residual(burst[-1][1], self.cam))
        calibration_ok = self.calibration_accepted and grid < self.grid_max_px
        self.provider.gate = Stability()
        self.provider.last = None
        pose = None
        for t_frame, frame in burst:
            pose = self.provider(frame, t_frame, calibration_ok)
        assert pose is not None
        self.bursts += 1
        info: dict = dict(burst=self.bursts, frames=len(burst),
                    span_s=round(burst[-1][0] - burst[0][0], 3), grid_px=round(grid, 2),
                    state=pose.state, confidence=round(float(pose.confidence), 3), valid=bool(pose.valid),
                    reason=pose.rejection_reason, seconds=round(time.perf_counter() - tic, 2))
        if pose.grasp_xyz_m is not None:
            info.update(xyz_mm=[round(v * 1000, 1) for v in pose.grasp_xyz_m],
                        angle_deg=round(float(pose.angle_deg), 1),
                        sigma_mm=round(float(pose.position_uncertainty_mm), 1),
                        sigma_deg=round(float(pose.angle_uncertainty_deg), 1), surface=pose.surface)
        self._event("measure", **info)
        self.frames = []
        if pose.valid:
            point, axis = pose.measurement()
            self.measurement = info
            if self.park is not None:  # back to the lifted pose first; planned there (as in Phase2Env)
                self.pending = (np.asarray(point, dtype=float), np.asarray(axis, dtype=float))
                self._start_move(self.cmd, "park_back")
            else:
                self._plan(point, axis)
        elif self.bursts >= self.max_bursts:
            self._abort(f"no valid King measurement in {self.bursts} bursts (last: {pose.rejection_reason})")

    def _plan(self, point, axis) -> None:
        b = self.base
        # The scene frames came with the arm still; plan from the arm pose of the last request.
        b.measured = (np.asarray(point, dtype=float), np.asarray(axis, dtype=float))
        b.true_at_measure = None
        if not b._plan_king():
            self._abort(f"pick not planned: {b.abort_reason}")
            return
        b.mode = "pick"
        self.stage = "model2"
        self._event("planned", waypoints=[wp.name for wp in b.plan],
                    grasp_q=np.round(b.plan[2].q, 2).tolist())

    def _abort(self, reason: str) -> None:
        self.stage = "abort"
        self.abort_reason = reason
        self._event("abort", reason=reason)

    # ------------------------------------------------------------------ model 2 step (Phase2Env order)
    def _model2_step(self, measured) -> list[list[float]]:
        e, b = self.shadow, self.base
        self._sync(measured)
        base_step = b.clean_action()
        if b.fast():
            e.max_delta = self.max_delta * self.toss_speed_scale
            wp = b.plan[0]
            base_step = b._step_to(wp.q, wp.grip, wp.speed)
        obs = self.observation(measured, base_step)
        r = np.asarray(self.policy2.act(obs), dtype=float)
        if r.shape != (6,) or not np.isfinite(r).all():
            raise ValueError("invalid residual from model 2")
        a = np.clip(base_step + self.res_scale * np.clip(r, -1.0, 1.0), -1.0, 1.0)
        new = np.clip(self.cmd + a * e.max_delta, self.low, self.high)
        commands = [(self.cmd + (new - self.cmd) * k / FRAME_STRIDE).tolist() for k in range(1, FRAME_STRIDE + 1)]
        self.last_obs, self.last_residual, self.last_base_step = obs, r, np.asarray(base_step, dtype=float)
        self.cmd = new
        self.t += 1
        return commands

    def observation(self, measured, base_step) -> np.ndarray:
        """Phase2Env._obs actor part: prop (12), progress, measurement (8), base step (6), stage (11)."""
        from qk_phase2_env import _axis_feature

        b = self.base
        measured = np.asarray(measured, dtype=float)
        prop = np.r_[(measured - self.center) / self.scale, (self.cmd - self.center) / self.scale].astype(np.float32)
        stage = np.zeros(len(self.stages), dtype=np.float32)
        stage[self.stages.index(b.stage())] = 1.0
        if b.measured is not None:
            point, axis = b.measured
            meas = np.r_[1.0, point[:2] / 0.3, _axis_feature(axis), np.clip((point - b._pinch()) * 10.0, -3.0, 3.0)]
        else:
            meas = np.zeros(8)
        progress = (self.t - self.t0) / max(self.horizon - self.t0, 1)
        return np.r_[prop, progress, meas, np.asarray(base_step, dtype=float), stage].astype(np.float32)


def pick_burst(frames: list[tuple[float, np.ndarray]]) -> list[tuple[float, np.ndarray]]:
    """Four frames for the Stability gate: the newest, then the ones nearest to 0.11 / 0.22 / 0.33 s
    earlier (spacing <= MEASURE_MAX_GAP_S, span >= 0.3 s). Four network passes instead of all buffered
    frames keep one burst at ~2 s on the laptop CPU."""
    t_last = frames[-1][0]
    chosen = [len(frames) - 1]
    for back in (0.11, 0.22, 0.33):
        i = min(range(len(frames)), key=lambda k: abs((t_last - frames[k][0]) - back))
        if i < chosen[-1]:
            chosen.append(i)
    picked = [frames[i] for i in sorted(chosen)]
    gaps_ok = all(0 < b[0] - a[0] <= MEASURE_MAX_GAP_S + 0.01 for a, b in zip(picked, picked[1:]))
    if len(picked) < MEASURE_MIN_FRAMES or not gaps_ok or picked[-1][0] - picked[0][0] < 0.3:
        return frames  # fall back to every buffered frame
    return picked


def _real_base_class():
    from qk_phase2_env import QKPhase2Base

    class RealPhase2Base(QKPhase2Base):
        """Lift and settle without the simulator's King (the camera decides when it lies still)."""

        def clean_action(self):
            if self.mode == "lift":
                if not self._lift_done:
                    self._lift_done = self._advance()
                if self._lift_done:
                    self._settle_t += 1
                wp = self.plan[0]
                return self._step_to(wp.q, wp.grip, wp.speed)
            return super().clean_action()

        def _king(self):
            if self.measured is None:
                raise RuntimeError("no King measurement yet")
            return self.measured

    return RealPhase2Base
