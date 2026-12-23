"""Two-phase scripted expert for Queens Kiss in the V3 twin (demo source for Vision-BC / SAC).

Same role as lab12_vision.NexArmVisionEnv.scripted_action: the expert may read the simulator (King
pose, DLS IK), the stored observation is only {"img", "prop"}. That is why a policy cloned from it
has to find the rolled King in the two 84x84 images.

Phase 1: follow a recorded 10 Hz track from rl/qk_tracks.npz (only tracks that pass phase 1 in V3):
         grasp the Queen on d5, knock the King on e5 over, put the Queen down upright on e5, open.
Phase 2: lift ~6 cm, read the lying King's position and long axis, turn the jaws across it
         (solve_arm_ik(jaw_axis_xy=...)), descend in a z staircase (+65 / +26 / +16 mm above the
         board), close, lift to z = 180 mm, carry to BOX_DROP_XYZ, open over the red box, retreat.

Actions are the environment's normalised command steps (cmd += a * max_delta). last_clean_action is
the noise-free step (BC label), action() returns it plus Gaussian noise (DART, executed action).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from qk_env import BOX_DROP_XYZ, KING_BODY, QK_TRACKS_FILE

FRAME_STRIDE = 3          # 30 Hz track frames per 10 Hz control step
GRIP_OPEN = 0.0
GRIP_CLOSED = 100.0


class QKTracks:
    """Recorded commands of the demos that pass phase 1 in V3 (robot frame, 30 Hz)."""

    def __init__(self, path: Path = QK_TRACKS_FILE):
        z = np.load(path)
        commands, offsets, lengths = z["commands"], z["offset"], z["length"]
        self.episodes = z["episode"].astype(int).tolist()
        self.tracks = [commands[o:o + n].astype(float) for o, n in zip(offsets, lengths, strict=True)]
        self.release = [self._release_step(t) for t in self.tracks]

    @staticmethod
    def _release_step(track: np.ndarray) -> int:
        """10 Hz step at which the gripper first reopens after grasping the Queen (queen released on e5)."""
        g = track[::FRAME_STRIDE, 5]
        closed = np.flatnonzero(g >= 45.0)
        if not len(closed):
            return len(g) - 1
        first = int(closed[0])
        reopen = np.flatnonzero(g[first + 5:] < 40.0)
        return first + 5 + int(reopen[0]) if len(reopen) else len(g) - 1

    def __len__(self) -> int:
        return len(self.tracks)

    def start_poses(self) -> np.ndarray:
        return np.stack([t[0] for t in self.tracks])

    def command(self, i: int, t: int) -> np.ndarray:
        """Command of track i that a 10 Hz replay targets after control step t (as check_qk_replays)."""
        track = self.tracks[i]
        return track[min(FRAME_STRIDE * (t + 1), len(track) - 1)]

    def nearest(self, pose: np.ndarray, scale: np.ndarray, ids=None) -> int:
        ids = list(range(len(self.tracks))) if ids is None else [int(i) for i in ids]
        dist = [np.linalg.norm((self.tracks[i][0] - pose) / scale) for i in ids]
        return ids[int(np.argmin(dist))]


@dataclass
class Waypoint:
    q: np.ndarray            # 5 arm joints, robot degrees
    grip: float              # gripper command 0..100
    xyz: np.ndarray | None   # pinch target for the arrival test (None: wait `steps` or `q_tol`)
    tol: float = 0.008
    steps: int = 25          # step budget (or the fixed wait when xyz and q_tol are None)
    speed: float = 0.5       # max |action| on the arm joints
    name: str = ""
    q_tol: float | None = None  # optional joint-space arrival tolerance in degrees


class QKScriptedExpert:
    """Phase 1 track replay + phase 2 IK pick-and-toss. Call reset() right after env.reset()."""

    BOARD_FADE_STEPS = 25
    RELEASE_HOLD = 4          # steps the track is still followed after the Queen release
    LIFT_M = 0.060
    # Pinch height above the supporting surface. The lying King's body axis is ~13 mm up; grasping at
    # +16 mm put the jaws 6 mm above it, they squeezed the King down and rode up over it (22 tracks with
    # DR + noise 0.05, 2026-12-16: +16 mm 8/22, +13 mm 15/22, +11 mm 14/22 full successes).
    Z_STAIRS = (0.065, 0.026, 0.013)
    CARRY_Z = 0.210
    # Dynamic ballistic toss matching the real recordings (wind-up high above board -> smooth whip
    # toward the red box -> intentional mid-swing jaw release while firmly held, ~8 cm short of the
    # box at ~29 cm height so the King flies in a clean parabolic arc into [-294, -365] mm even
    # under low-friction / high-mass Domain Randomization).
    TOSS_WINDUP = np.array([30.0, -4.0, -2.0, 34.0, 10.0], dtype=float)
    TOSS_FOLLOW = np.array([39.5, -34.0, 52.0, 32.0, 15.0], dtype=float)
    TOSS_SWING_STEPS = 1      # 2 acceleration steps (wp_t = 1, 2) before mid-swing jaw release
    TOSS_SPEED = 0.58
    TABLE_Z = 0.0             # table top; a King that rolled off the board lies 22 mm lower
    MAX_REACH_M = 0.47
    ALIGN_ROLL_FALLBACK = True  # False: planner before 2026-12-22 (jaw direction lost beyond ~36 cm)
    ALIGN_TOL_DEG = 5.0
    MAX_REPLANS = 2
    SETTLE_SPEED = 0.01       # m/s: plan the pick only once the King has stopped rolling
    SETTLE_MAX_STEPS = 15

    def __init__(self, env, tracks: QKTracks | None = None, track_ids=None):
        self.env = env
        self.tracks = tracks or QKTracks()
        self.track_ids = track_ids
        self.follow_board = bool(env.dr.get("phase1_only", False))   # default scene: blind replay as before
        self.last_clean_action = np.zeros(6, dtype=np.float32)
        self.track = 0
        self.mode = "track"
        self.plan: list[Waypoint] = []
        self.wp_t = 0
        self.replans = 0
        self.abort_reason = ""
        m = env.robot.model
        kid = m.body(KING_BODY).id
        self._king_body_geom = m.geom(f"{KING_BODY}_body").id
        self._king_id = kid

    # ------------------------------------------------------------------ helpers
    @property
    def rng(self):
        return self.env.rng

    def reset(self, track: int | None = None) -> int:
        env = self.env
        self.track = self.tracks.nearest(env.cmd, env.scale, self.track_ids) if track is None else int(track)
        self.mode = "track"
        self.plan, self.wp_t, self.replans, self.abort_reason = [], 0, 0, ""
        self._planned_king_xy = None
        self._king_xy_prev = None
        self._lift_done = False
        self._settle_t = 0
        return self.track

    def _pinch(self) -> np.ndarray:
        return self.env.robot.data.site_xpos[self.env._pinch].copy()

    def _king(self) -> tuple[np.ndarray, np.ndarray]:
        """Grasp point (centre of the King's body cylinder) and the King's long axis (unit, world)."""
        d = self.env.robot.data
        point = d.geom_xpos[self._king_body_geom].copy()
        axis = d.xmat[self._king_id].reshape(3, 3)[:, 2].copy()
        return point, axis

    def _ik(self, xyz, seed, jaw=None, down=0.35, max_err=0.004):
        """IK with fallbacks: the wrist roll range (120 deg) cannot align every King axis, and some
        far poses cannot keep the gripper vertical. Relax jaw, then down weight, keep the best."""
        best = None
        for jw, dw in ((0.30, down), (0.08, down), (0.0, down * 0.5), (0.0, 0.0)):
            if jaw is None and jw > 0:
                continue
            q = self.env.solve_arm_ik(np.asarray(xyz, dtype=float), seed, jaw_axis_xy=jaw if jw > 0 else None,
                                      down_weight=dw, jaw_weight=jw)
            err = self.env.ik_error
            if best is None or err < best[1] - 1e-4:
                best = (q, err)
            if err <= max_err:
                break
        if jaw is not None and self.ALIGN_ROLL_FALLBACK:
            best = self._align_roll(np.asarray(xyz, dtype=float), *best, jaw, max_err)
        return best

    def _jaw_error_deg(self, q5, jaw) -> float:
        """Angle between the horizontal jaw opening direction and `jaw` (0..90 deg, the jaws are symmetric)."""
        env, d = self.env, self.env.robot.data
        backup = d.qpos.copy()
        d.qpos[env._arm_qadr] = env.robot.to_sim([*np.asarray(q5, dtype=float).tolist(), 0.0])[:5]
        mujoco.mj_kinematics(env.robot.model, d)
        opening = d.xmat[env._link6].reshape(3, 3)[:2, 0].copy()
        d.qpos[:] = backup
        mujoco.mj_forward(env.robot.model, d)
        cos = abs(float(opening @ jaw)) / max(float(np.linalg.norm(opening) * np.linalg.norm(jaw)), 1e-9)
        return float(np.degrees(np.arccos(min(1.0, cos))))

    def _align_roll(self, xyz, q, err, jaw, max_err):
        """Turn the jaws across the King when _ik had to drop the jaw term.

        Beyond ~36 cm the gripper cannot stay vertical; the solver then gave up the jaw direction together
        with the down direction and kept the roll of the seed (real run qk3_park_16: jaws 69 deg off, closed
        empty). The wrist roll axis passes close to the pinch point, so roll is free there: take the best
        roll inside the command range, then solve the position again from that seed.
        """
        env = self.env
        before = self._jaw_error_deg(q, jaw)
        if before <= self.ALIGN_TOL_DEG:
            return q, err
        rolls = np.arange(np.ceil(env.low[4]), np.floor(env.high[4]) + 1.0)
        errors = np.array([self._jaw_error_deg(np.r_[q[:4], r], jaw) for r in rolls])
        good = rolls[errors <= errors.min() + 1.0]           # two rolls 180 deg apart can be equal
        seed = np.r_[q[:4], good[np.argmin(np.abs(good - q[4]))]]
        q_new = env.solve_arm_ik(xyz, seed, down_weight=0.0, jaw_weight=0.0)
        err_new = env.ik_error
        if err_new <= max(max_err, err) and self._jaw_error_deg(q_new, jaw) < before:
            return q_new, err_new
        return q, err

    def _step_to(self, q5: np.ndarray, grip: float, speed: float) -> np.ndarray:
        env = self.env
        target = np.r_[q5, grip]
        a = (target - env.cmd) / env.max_delta
        a[:5] = np.clip(a[:5], -speed, speed)
        a[5] = np.clip(a[5], -1.0, 1.0)
        return a

    # ------------------------------------------------------------------ planning
    def _plan_lift(self) -> None:
        env = self.env
        p = self._pinch()
        seed = env.cmd[:5].copy()
        target = p + np.array([0.0, 0.0, self.LIFT_M])
        q, _ = self._ik(target, seed, down=0.35)
        self.plan = [Waypoint(q, GRIP_OPEN, target, tol=0.012, steps=12, speed=0.4, name="lift")]
        self.wp_t = 0

    def _plan_king(self) -> bool:
        """Pick-and-toss waypoints for the current King pose; False if the King is out of reach."""
        env = self.env
        surface = env.checker.surface_z
        point, axis = self._king()
        # On the board the King's body axis lies ~13 mm above the surface; one that rolled off the
        # board lies on the table (22 mm lower); below the table it fell onto catch_floor.
        if point[2] > surface:
            support = surface
        elif point[2] > self.TABLE_Z:
            support = self.TABLE_Z
        else:
            self.abort_reason = "king_off_table"
            return False
        if float(np.linalg.norm(point[:2])) > self.MAX_REACH_M:
            self.abort_reason = "king_out_of_reach"
            return False
        ax = axis[:2]
        if np.linalg.norm(ax) < 0.3:      # King still upright: grasp across any horizontal axis
            ax = np.array([1.0, 0.0])
        ax = ax / np.linalg.norm(ax)
        jaw = np.array([-ax[1], ax[0]])  # jaws close across the King's long axis
        seed = env.cmd[:5].copy()
        plan = []
        for i, dz in enumerate(self.Z_STAIRS):
            xyz = np.array([point[0], point[1], support + dz])
            q, err = self._ik(xyz, seed, jaw=jaw, down=0.35)
            if err > 0.006:
                self.abort_reason = f"ik_{dz * 1000:.0f}mm_{err * 1000:.0f}mm"
                return False
            seed = q
            plan.append(Waypoint(q, GRIP_OPEN, xyz, tol=(0.010, 0.005, 0.004)[i], steps=(25, 15, 12)[i],
                                 speed=(0.5, 0.25, 0.2)[i], name=f"down{int(dz * 1000)}"))
        q_grasp = plan[-1].q
        plan.append(Waypoint(q_grasp, GRIP_CLOSED, None, steps=7, speed=0.2, name="close"))
        lift = np.array([point[0], point[1], self.CARRY_Z])
        q, _ = self._ik(lift, q_grasp, jaw=jaw, down=0.2)
        plan.append(Waypoint(q, GRIP_CLOSED, lift, tol=0.02, steps=22, speed=0.28, name="lift_king"))
        # Dynamic ballistic toss into the red collection box (matching real Queens Kiss demos):
        # smoothly wind up high above the board preserving wrist_roll so the King doesn't slip,
        # accelerate toward the box, and open the jaws mid-swing for a clean parabolic arc.
        q_windup = np.clip(np.r_[self.TOSS_WINDUP[:4], q[4]], env.low[:5], env.high[:5])
        q_follow = np.clip(np.r_[self.TOSS_FOLLOW[:4], q[4]], env.low[:5], env.high[:5])
        plan.append(Waypoint(q_windup, GRIP_CLOSED, None, steps=18, speed=0.40, name="windup", q_tol=2.0))
        plan.append(Waypoint(q_follow, GRIP_CLOSED, None, steps=self.TOSS_SWING_STEPS, speed=self.TOSS_SPEED, name="swing"))
        plan.append(Waypoint(q_follow, GRIP_OPEN, None, steps=6, speed=self.TOSS_SPEED, name="release"))
        plan.append(Waypoint(q_follow, GRIP_OPEN, None, steps=10_000, speed=0.3, name="hold"))
        self.plan, self.wp_t = plan, 0
        self._planned_king_xy = point[:2].copy()
        return True

    # ------------------------------------------------------------------ control
    def clean_action(self) -> np.ndarray:
        env = self.env
        t = env.t
        if self.mode == "track":
            if t <= self.tracks.release[self.track] + self.RELEASE_HOLD:
                cmd = self.tracks.command(self.track, t)
                if self.follow_board:  # privileged: aim at the board where it really is
                    cmd = cmd.copy()
                    shift = env.joint_shift(cmd[:5], env.episode_params["board_offset_m"])
                    cmd[:5] += min(1.0, t / self.BOARD_FADE_STEPS) * shift
                return np.clip((cmd - env.cmd) / env.max_delta, -1.0, 1.0)
            self.mode = "lift"
            self._plan_lift()
            self._settle_t = 0
        king_xy = self._king()[0][:2]
        speed = float(np.linalg.norm(king_xy - self._king_xy_prev)) * 10.0 if self._king_xy_prev is not None else 1.0
        self._king_xy_prev = king_xy
        if self.mode == "lift" and (self._lift_done or self._advance()):
            self._lift_done = True
            self._settle_t += 1
            if speed < self.SETTLE_SPEED or self._settle_t > self.SETTLE_MAX_STEPS:
                self.mode = "pick" if self._plan_king() else "abort"
                if self.mode == "abort":
                    self.plan = [Waypoint(env.cmd[:5].copy(), GRIP_OPEN, None, steps=10_000, name="abort")]
                    self.wp_t = 0
        elif self.mode == "pick":
            wp = self.plan[0]
            # The King was nudged before the jaws closed: plan the descent again.
            if wp.name.startswith("down") and self._planned_king_xy is not None and self.replans < self.MAX_REPLANS:
                point, _ = self._king()
                if np.linalg.norm(point[:2] - self._planned_king_xy) > 0.008:
                    self.replans += 1
                    if not self._plan_king():
                        self.mode = "abort"
                        self.plan = [Waypoint(env.cmd[:5].copy(), GRIP_OPEN, None, steps=10_000, name="abort")]
            self._advance()
        wp = self.plan[0]
        return self._step_to(wp.q, wp.grip, wp.speed)

    def _advance(self) -> bool:
        """Count a step on the current waypoint; pop it when reached. True when the plan is empty."""
        wp = self.plan[0]
        self.wp_t += 1
        reached = self.wp_t > wp.steps
        if wp.xyz is not None and np.linalg.norm(self._pinch() - wp.xyz) < wp.tol \
                and abs(self.env.cmd[5] - wp.grip) < 1.0:
            reached = True
        elif wp.q_tol is not None and float(np.max(np.abs(self.env.cmd[:5] - wp.q))) < wp.q_tol \
                and abs(self.env.cmd[5] - wp.grip) < 1.0:
            reached = True
        if reached and len(self.plan) > 1:
            self.plan.pop(0)
            self.wp_t = 0
            return False
        return reached and len(self.plan) == 1 and self.mode == "lift"

    @property
    def phase(self) -> str:
        return self.mode if self.mode != "pick" else self.plan[0].name

    def action(self, noise_scale: float = 0.0) -> np.ndarray:
        clean = self.clean_action().astype(np.float32)
        self.last_clean_action = clean.copy()
        if noise_scale > 0:
            clean = clean + self.rng.normal(0.0, noise_scale, 6)
        return np.clip(clean, -1.0, 1.0).astype(np.float32)
