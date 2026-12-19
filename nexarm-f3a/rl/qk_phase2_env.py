"""Queens Kiss phase 2 as a task of its own ("model 2"): pick up the lying King, toss it into the box.

Split pipeline (plan: simulation_data/Queens_Kiss_Pipeline_und_Modell2.md):
  model 1  the phase-1 policy until the Queen is released on e5. Here the scripted track replay of
           rl/qk_expert.py with DART noise; on the robot one of the trained phase-1 policies.
  camera   the board camera + OpenCV (simulation_data/Queens_Kiss_OpenCV.md) measures where the King lies,
           once, after it stopped rolling: grasp point (x, y) and long axis.
  model 2  this environment. Base controller: the scripted IK pick-and-toss of QKScriptedExpert, planned
           from the *measured* King pose instead of the simulator's. A state-based residual SAC actor adds
           a bounded correction on top. No images: every actor input also exists on the real arm.

Measurement model: in simulation the camera result is the true King pose plus an error drawn once per
episode, a Gaussian offset of the grasp point (per axis) and a Gaussian rotation of the long axis. Their
standard deviations are themselves drawn per episode from U(0, max), so one policy covers the whole
range until the real OpenCV error is known (colleague's phase-2 episodes, Queens_Kiss_OpenCV.md
"Auswertung"). Evaluation sweeps fixed levels (KingMeasurementNoise.fixed).

Actor observation (ACTOR_DIM = 38, all available on the real arm):
  measured joints (6) and last command (6), normalised as in QueensKissEnv     12
  phase-2 progress (t - t_handover) / (horizon - t_handover)                      1
  measurement available (0 / 1)                                                   1
  measured grasp point x, y in the robot frame / 0.3 m                            2
  measured long axis as (cos 2a, sin 2a) (the jaws are symmetric)                 2
  measured grasp point - pinch (forward kinematics), x10, clipped to +-3          3
  base action (normalised command step of the scripted pick-and-toss)             6
  base stage, one-hot over STAGES                                               11
Critic only (PRIV_DIM = 12, asymmetric actor-critic as rl/agents.py): true King - pinch (3), true axis
(2), jaw contacts (2), King height (1), King in box (1), King - box centre (2), Queen settled (1);
with grip_delay_range also the episode's gripper delay / hi (1).

Action: residual r in [-1, 1]^6. Executed command step = clip(base + RES_SCALE * r, -1, 1). With the
feedback base (it re-aims at the current waypoint every step) a constant residual holds an offset of
RES_SCALE * max_delta, i.e. ~1.8 deg shoulder_pan (~1 cm at the board) for the default 0.3; the gripper
gets the full step so the actor can move the release.
Reward, success and checks: QueensKissEnv's (stage 3 & 4 of the potential, +10 on success).

Toss: "scripted" is QKScriptedExpert's wind-up + swing (TOSS_WINDUP / TOSS_FOLLOW, 0.58 x max_delta).
"real" replays a recorded toss of rl/qk_real_tosses.json (tools/extract_qk_tosses.py, 19 single-grasp
episodes of nexarm_king_toss_20261217_173148): after lift_king the base moves to that toss's wind-up pose,
then follows its 10 Hz commands (5 joints and the gripper, absolute) one waypoint per step, then holds.
The real throws are faster than the simulator's action limit (peak 10 Hz step: shoulder_lift up to 1.6x,
elbow_flex 1.5x, shoulder_pan 1.3x max_delta), so during the throw (stages swing / release) max_delta is
scaled by toss_speed_scale. One toss per episode, drawn from env.rng unless toss_id is fixed.
"""

from __future__ import annotations

import collections
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import common  # noqa: F401  (sys.path for cloud/ and rl/)
from qk_env import BOX_CENTER_XY, QueensKissEnv
from sim import KEYS
from qk_expert import GRIP_CLOSED, GRIP_OPEN, QKScriptedExpert, QKTracks, Waypoint

STAGES = ("lift", "down0", "down1", "down2", "close", "lift_king", "windup", "swing", "release", "hold", "abort")
ACTOR_DIM = 12 + 1 + 1 + 2 + 2 + 3 + 6 + len(STAGES)
PRIV_DIM = 12
RES_SCALE = (0.3, 0.3, 0.3, 0.3, 0.3, 1.0)
PHASE1_NOISE = 0.03         # DART noise of the phase-1 replay: varied hand-over states
KING_LIFT_M = 0.05          # "King picked up" in the failure analysis (Queens_Kiss_Training_V2.md)
REAL_TOSS_FILE = Path(__file__).resolve().parent / "qk_real_tosses.json"
TOSS_SPEED_SCALE = 1.7      # max_delta factor during a real throw (covers the fastest recorded 10 Hz step)
# Gripper command dead time (30 Hz frames). The simulated gripper lets go of the King 3-5 frames earlier than
# the real one (outputs/rl/qk_toss_debug/REPORT.md); delaying only the gripper command by 4-6 frames puts the
# replayed real throws into the box (tools/fit_toss_servo.py --grip-delays). 0 = the physics as it is.
# grip_delay_range=(lo, hi) instead draws the delay per episode, uniform over lo..hi frames, from the episode's
# RNG before phase 1 (domain randomisation: the policy must not tune its release to one gripper timing; the
# residual SAC of 2026-12-19 did, outputs/experiments/2026-12-19_qk_model2/grip_robustness). The critic then also sees the delay.
GRIP_DELAY_FRAMES = 0
FAST_STAGES = ("swing", "release")


def load_real_tosses(path: Path = REAL_TOSS_FILE) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["tosses"]


@dataclass
class KingMeasurementNoise:
    """Error of the camera measurement, drawn once per episode at the hand-over."""

    # First guess until the OpenCV error is measured: the single-photo probe put the contour centre ~10 px
    # (~1 cm at the board) away from the shaft centre (Queens_Kiss_OpenCV.md). The scripted base alone
    # still grasped with 15 mm error in a first check (6/6), so the range reaches past that.
    pos_sigma_max: float = 0.012      # m, per axis
    angle_sigma_max: float = 35.0     # degrees; measured OpenCV axis error median 21-35 deg (qk_king_measure.py)
    pos_sigma: float | None = None    # fixed levels (evaluation sweep) instead of U(0, max)
    angle_sigma: float | None = None

    @classmethod
    def fixed(cls, pos_sigma_m: float, angle_sigma_deg: float) -> KingMeasurementNoise:
        return cls(pos_sigma=float(pos_sigma_m), angle_sigma=float(angle_sigma_deg))

    def draw(self, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        ps = self.pos_sigma if self.pos_sigma is not None else rng.uniform(0.0, self.pos_sigma_max)
        ag = self.angle_sigma if self.angle_sigma is not None else rng.uniform(0.0, self.angle_sigma_max)
        return rng.normal(0.0, ps, 2), math.radians(float(rng.normal(0.0, ag)))


class QKPhase2Base(QKScriptedExpert):
    """QKScriptedExpert whose pick-and-toss is planned from a measured King pose.

    Before the measurement _king() is the simulator's pose: the expert only uses it to wait until the
    King has stopped rolling, which the camera check (stable position over >= 0.3 s) does on the robot.
    The measurement is taken once, when the pick is planned. No re-planning during the descent: the arm
    hides the King from the board camera then.
    """

    MAX_REPLANS = 0

    def __init__(self, env, tracks: QKTracks | None = None, track_ids=None, toss: str = "scripted",
                 tosses: list[dict] | None = None, toss_id: int | None = None):
        super().__init__(env, tracks, track_ids)
        if toss not in ("scripted", "real"):
            raise ValueError(f"toss must be 'scripted' or 'real', not {toss!r}")
        self.toss = toss
        self.tosses = tosses if tosses is not None else (load_real_tosses() if toss == "real" else [])
        if toss == "real" and not self.tosses:
            raise ValueError("toss='real' needs at least one recorded toss")
        self.toss_id = toss_id
        self.toss_used: int | None = None
        self.measured: tuple[np.ndarray, np.ndarray] | None = None
        self.true_at_measure: tuple[np.ndarray, np.ndarray] | None = None
        self.error_xy = np.zeros(2)
        self.error_angle = 0.0

    def reset(self, track: int | None = None) -> int:
        self.measured = self.true_at_measure = None
        self.toss_used = None
        self.error_xy, self.error_angle = np.zeros(2), 0.0
        return super().reset(track)

    def set_error(self, error_xy, error_angle_rad: float) -> None:
        self.error_xy = np.asarray(error_xy, dtype=float).copy()
        self.error_angle = float(error_angle_rad)

    def king_true(self) -> tuple[np.ndarray, np.ndarray]:
        return super()._king()

    def _king(self) -> tuple[np.ndarray, np.ndarray]:
        return self.king_true() if self.measured is None else self.measured

    def _plan_king(self) -> bool:
        if self.measured is None:
            point, axis = self.king_true()
            self.true_at_measure = (point.copy(), axis.copy())
            point = point.copy()
            point[:2] += self.error_xy
            c, s = math.cos(self.error_angle), math.sin(self.error_angle)
            axis = np.array([c * axis[0] - s * axis[1], s * axis[0] + c * axis[1], axis[2]])
            self.measured = (point, axis)
        if not super()._plan_king():
            return False
        if self.toss == "real":
            keep = next(i for i, wp in enumerate(self.plan) if wp.name == "lift_king") + 1
            self.plan = self.plan[:keep] + self._real_toss_plan()
        return True

    def _real_toss_plan(self) -> list[Waypoint]:
        """Wind-up pose of one recorded toss, then its 10 Hz commands (one waypoint per step), then hold."""
        env = self.env
        k = self.toss_id if self.toss_id is not None else int(self.rng.integers(len(self.tosses)))
        self.toss_used = k
        toss = self.tosses[k]
        windup = np.clip(np.asarray(toss["windup"][:5], dtype=float), env.low[:5], env.high[:5])
        plan = [Waypoint(windup, GRIP_CLOSED, None, steps=25, speed=0.40, name="windup", q_tol=2.0)]
        for cmd in toss["throw"]:
            cmd = np.clip(np.asarray(cmd, dtype=float), env.low, env.high)
            plan.append(Waypoint(cmd[:5], float(cmd[5]), None, steps=0, speed=1.0,
                                 name="swing" if cmd[5] >= 50.0 else "release"))
        plan.append(Waypoint(plan[-1].q.copy(), GRIP_OPEN, None, steps=10_000, speed=0.3, name="hold"))
        return plan

    def fast(self) -> bool:
        """True while a recorded throw is replayed (the caller raises max_delta for these steps)."""
        return self.toss == "real" and self.mode == "pick" and self.plan[0].name in FAST_STAGES

    def stage(self) -> str:
        if self.mode in ("lift", "abort", "track"):
            return "abort" if self.mode == "abort" else "lift"
        name = self.plan[0].name
        if name.startswith("down"):
            return f"down{3 - sum(wp.name.startswith('down') for wp in self.plan)}"
        return name if name in STAGES else "hold"


def _axis_feature(axis: np.ndarray) -> np.ndarray:
    ax = np.asarray(axis[:2], dtype=float)
    n = float(np.linalg.norm(ax))
    if n < 0.3:                       # upright King: no axis
        return np.zeros(2)
    a = math.atan2(ax[1], ax[0])
    return np.array([math.cos(2.0 * a), math.sin(2.0 * a)])


class Phase2Env:
    """Phase 1 by the track replay in reset(), then phase 2 with base + residual (Lab 12 step API)."""

    def __init__(self, randomize: bool = True, seed: int | None = None, track_ids=None,
                 noise: KingMeasurementNoise | None = None, res_scale=RES_SCALE, phase1_noise: float = PHASE1_NOISE,
                 max_phase1_tries: int = 5, toss: str = "scripted", toss_id: int | None = None,
                 toss_speed_scale: float = TOSS_SPEED_SCALE, grip_delay_frames: int = GRIP_DELAY_FRAMES,
                 grip_delay_range: tuple[int, int] | None = None, **kwargs):
        if int(grip_delay_frames) < 0:
            raise ValueError("grip_delay_frames must be >= 0")
        if grip_delay_range is not None:
            lo, hi = (int(x) for x in grip_delay_range)
            if not 0 <= lo <= hi:
                raise ValueError("grip_delay_range must be (lo, hi) with 0 <= lo <= hi")
            if int(grip_delay_frames):
                raise ValueError("give grip_delay_frames or grip_delay_range, not both")
            grip_delay_range = (lo, hi)
        self.env = QueensKissEnv(randomize=randomize, render_images=False, seed=seed, **kwargs)
        self.grip_delay_frames = int(grip_delay_frames)
        self.grip_delay_range = grip_delay_range
        self.grip_delay = self.grip_delay_frames          # dead time of the current episode
        self._grip_fifo: collections.deque = collections.deque()
        if self.grip_delay_frames > 0 or (grip_delay_range is not None and grip_delay_range[1] > 0):
            self._delay_gripper_command()
        self.tracks = QKTracks()
        self.base = QKPhase2Base(self.env, self.tracks, track_ids, toss=toss, toss_id=toss_id)
        self._max_delta = np.asarray(self.env.max_delta, dtype=float).copy()
        self.toss_speed_scale = float(toss_speed_scale)
        self.noise = noise or KingMeasurementNoise()
        self.res_scale = np.asarray(res_scale, dtype=float)
        self.phase1_noise = float(phase1_noise)
        self.max_phase1_tries = max(1, int(max_phase1_tries))
        self.actor_dim = ACTOR_DIM
        self.priv_dim = PRIV_DIM + (1 if grip_delay_range is not None else 0)   # + the drawn gripper delay
        self.obs_dim = self.actor_dim + self.priv_dim
        self.act_dim, self.max_action = 6, 1.0
        self.horizon = self.env.horizon
        self.t0 = 0
        self.phase1_tries = 0
        self.phase1_ok = False
        self._prop = np.zeros(13, dtype=np.float32)
        self._base_step = np.zeros(6)
        self.last_step = np.zeros(6)

    # rng, robot, checker, cmd, t, ... of the wrapped environment
    def __getattr__(self, name):
        return getattr(self.env, name)

    def _delay_gripper_command(self) -> None:
        """Send the gripper target of frame t - grip_delay (arm unchanged); the FIFO restarts each reset."""
        robot, key, fifo = self.env.robot, KEYS[5], self._grip_fifo
        send = robot.send_action

        def send_delayed(action, **kw):
            action = dict(action)
            fifo.append(action[key])
            action[key] = fifo.popleft() if len(fifo) > self.grip_delay else fifo[0]
            return send(action, **kw)

        robot.send_action = send_delayed

    # ------------------------------------------------------------------ episode
    def reset(self, **kwargs) -> np.ndarray:
        """Run phase 1 with the track replay until the hand-over; retry if phase 1 failed."""
        e, b = self.env, self.base
        e.max_delta = self._max_delta.copy()
        if self.grip_delay_range is not None:      # one gripper timing per episode, phase 1 included
            lo, hi = self.grip_delay_range
            self.grip_delay = int(e.rng.integers(lo, hi + 1))
        prop = None
        for attempt in range(1, self.max_phase1_tries + 1):
            self._grip_fifo.clear()
            prop = e.reset(**kwargs)
            b.reset()
            split = self.tracks.release[b.track] + QKScriptedExpert.RELEASE_HOLD + 1
            stable = True
            while e.t < split:
                prop, _, done, info = e.step(b.action(self.phase1_noise))
                if not info["physics_stable"] or done:
                    stable = False
                    break
            self.phase1_tries = attempt
            self.phase1_ok = bool(stable and e.checker.phase1_done())
            if self.phase1_ok:
                break
        self.t0 = e.t
        b.set_error(*self.noise.draw(e.rng))      # at a policy-independent point of the RNG stream
        self._prop = np.asarray(prop, dtype=np.float32)
        self._base_step = self._next_base_step()
        self.last_step = np.zeros(6)
        return self._obs()

    def _next_base_step(self) -> np.ndarray:
        """Base command step for the next env.step; sets env.max_delta for that step (fast real throw)."""
        e, b = self.env, self.base
        e.max_delta = self._max_delta.copy()
        step = b.clean_action()
        if b.fast():
            e.max_delta = self._max_delta * self.toss_speed_scale
            wp = b.plan[0]
            step = b._step_to(wp.q, wp.grip, wp.speed)
        return step

    def step(self, residual):
        r = np.asarray(residual, dtype=float)
        if r.shape != (6,) or not np.isfinite(r).all():
            raise ValueError("Expected six finite residual actions")
        a = np.clip(self._base_step + self.res_scale * np.clip(r, -1.0, 1.0), -1.0, 1.0)
        self.last_step = a
        prop, reward, done, info = self.env.step(a)
        self._prop = np.asarray(prop, dtype=np.float32)
        if info["physics_stable"]:
            self._base_step = self._next_base_step()
        c = self.env.checker
        info.update(
            phase1_at_handover=self.phase1_ok, phase1_tries=self.phase1_tries, stage=self.base.stage(),
            king_lifted=bool(c.king_peak_z - c.surface_z > KING_LIFT_M), abort=self.base.abort_reason,
            measured=self.base.measured is not None, t_handover=self.t0, toss_used=self.base.toss_used,
            grip_delay_frames=self.grip_delay,
        )
        if self.base.true_at_measure is not None:
            info["measure_error_mm"] = float(np.linalg.norm(self.base.error_xy) * 1000.0)
        return self._obs(), reward, done, info

    # ------------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        e, b, c = self.env, self.base, self.env.checker
        pinch = b._pinch()
        stage = np.zeros(len(STAGES), dtype=np.float32)
        stage[STAGES.index(b.stage())] = 1.0
        if b.measured is not None:
            point, axis = b.measured
            meas = np.r_[1.0, point[:2] / 0.3, _axis_feature(axis), np.clip((point - pinch) * 10.0, -3.0, 3.0)]
        else:
            meas = np.zeros(8)
        progress = (e.t - self.t0) / max(self.horizon - self.t0, 1)
        actor = np.r_[self._prop[:12], progress, meas, self._base_step, stage]
        k_point, k_axis = b.king_true()
        k_pos = c.king.xpos
        priv = np.r_[
            np.clip((k_point - pinch) * 10.0, -3.0, 3.0), _axis_feature(k_axis),
            float(c.king_left), float(c.king_right), (float(k_pos[2]) - c.surface_z) * 10.0,
            float(c.king_in_box_now), (k_pos[:2] - BOX_CENTER_XY) * 5.0, float(c.queen_settled),
        ]
        if self.grip_delay_range is not None:
            priv = np.r_[priv, self.grip_delay / max(self.grip_delay_range[1], 1)]
        return np.r_[actor, priv].astype(np.float32)

    def residual_for(self, step) -> np.ndarray:
        """Residual that reproduces a desired command step (demos with DART noise)."""
        return np.clip((np.asarray(step, dtype=float) - self._base_step) / self.res_scale, -1.0, 1.0)

    @property
    def base_step(self) -> np.ndarray:
        return self._base_step.copy()

    def close(self):
        self.env.close()


__all__ = ["ACTOR_DIM", "GRIP_DELAY_FRAMES", "PRIV_DIM", "RES_SCALE", "STAGES", "TOSS_SPEED_SCALE",
           "KingMeasurementNoise", "Phase2Env",
           "QKPhase2Base", "load_real_tosses"]
