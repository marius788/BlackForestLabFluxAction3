"""Vision-Residual-SAC environment for Queens Kiss: recorded-track base + learned correction.

obs = {"img": uint8 (6, 84, 84), "prop": float32 (19,)}: QueensKissEnv's 13 values + the base action.
The action is the residual r in [-1, 1]^6; QKResidualController turns it into the bounded command step
the inner QueensKissEnv executes. The controller has no MuJoCo dependency, so rl/qk_runtime.py drives
the real arm with exactly the same arithmetic (checked step by step in tests/test_qk_rl.py).

Phase-dependent residual band (in max_delta units around the zero-residual reference trajectory):
  phase 1, t < split: step_scale 0.5, band 1.5. The arm stays on the recorded track: Queen grasp on
           d5, knock-over and placement on e5 remain guided.
  phase 2, t >= split: step_scale 1.0, band 8.0 (then the command range [cmd_low, cmd_high]). The V2
           pawn band (0.5) would trap the arm on the recorded track, but the King rolls to a different
           square every time (up to +-25 deg shoulder_pan away).
split = the selected track's Queen release step + QKScriptedExpert.RELEASE_HOLD + 1 (around
qk_task.json phase2_split_step = 98 for the 93-episode tracks), the first step at which the scripted expert no longer replays
the track but plans with IK.

Base action: phase 1 the V2 feedback base (track command - current command, DemoTracker.action). In
phase 2 the reference's own step (feed-forward). A feedback base saturates at +-1 as soon as the arm is
one max_delta off the recorded track, and with step_scale 1.0 the residual could then only stop the
arm, never move it further towards the King. The band still ties the arm to the moving reference,
which heads for the red box.

push_steps=(a, b) (default None = as trained): in control steps a <= t < b the residual of the five arm
joints is ignored, so the arm returns to the recorded track for the knock-over. The trained residual
lifts that push by 7-12 mm and the Queen then only grazes the King on the real arm (2026-12-22). The
gripper keeps its residual, the grip on the Queen does not change.
"""

from __future__ import annotations

import numpy as np

from qk_expert import FRAME_STRIDE, QKScriptedExpert, QKTracks

PHASE1 = (0.5, 1.5)   # (step_scale, ref_band) in max_delta units
PHASE2 = (1.0, 8.0)
PHASE1_HOLD = 6         # phase1_only: steps the arm holds still after the hand-over, to see if the Queen stays up


class QKResidualController:
    """Base action, reference trajectory and residual band for one episode (robot frame, degrees)."""

    def __init__(self, tracks: QKTracks, max_delta, low, high, track_ids=None,
                 phase1=PHASE1, phase2=PHASE2, release_hold: int = QKScriptedExpert.RELEASE_HOLD,
                 push_steps: tuple[int, int] | None = None):
        self.tracks = tracks
        self.max_delta = np.asarray(max_delta, dtype=float)
        self.low, self.high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        self.track_ids = list(range(len(tracks))) if track_ids is None else [int(i) for i in track_ids]
        self.phase1, self.phase2 = tuple(phase1), tuple(phase2)
        self.release_hold = int(release_hold)
        if push_steps is not None:
            a, b = (int(v) for v in push_steps)
            if not 0 <= a < b:
                raise ValueError(f"push_steps needs 0 <= start < end, got {push_steps}")
            push_steps = (a, b)
        self.push_steps = push_steps
        self.track = self.split = -1
        self.ref = np.zeros(6)

    def reset(self, cmd, scale) -> int:
        """Select the track whose start is closest to the commanded start pose (as the expert does)."""
        cmd = np.asarray(cmd, dtype=float)
        dist = [np.linalg.norm((self.tracks.tracks[i][0] - cmd) / np.asarray(scale)) for i in self.track_ids]
        self.track = self.track_ids[int(np.argmin(dist))]
        self.split = self.tracks.release[self.track] + self.release_hold + 1
        self.ref = cmd.copy()
        return self.track

    def is_phase2(self, t: int) -> bool:
        return t >= self.split

    def band(self, t: int) -> tuple[float, float]:
        return self.phase2 if self.is_phase2(t) else self.phase1

    def _ref_next(self, t: int) -> np.ndarray:
        target = self.tracks.command(self.track, t)
        step = np.clip((target - self.ref) / self.max_delta, -1.0, 1.0)
        return np.clip(self.ref + step * self.max_delta, self.low, self.high)

    def base(self, t: int, cmd) -> np.ndarray:
        """Base action for control step t at command cmd (what the observation shows)."""
        if self.is_phase2(t):
            return (self._ref_next(t) - self.ref) / self.max_delta
        target = self.tracks.command(self.track, t)
        return np.clip((target - np.asarray(cmd, dtype=float)) / self.max_delta, -1.0, 1.0)

    def step(self, t: int, cmd, residual) -> np.ndarray:
        """Advance the reference once and return the bounded normalised command step."""
        residual = np.asarray(residual, dtype=float)
        if residual.shape != (6,) or not np.isfinite(residual).all():
            raise ValueError("Expected six finite residual actions")
        if self.push_steps is not None and self.push_steps[0] <= t < self.push_steps[1] and not self.is_phase2(t):
            residual = np.r_[np.zeros(5), residual[5]]
        cmd = np.asarray(cmd, dtype=float)
        base = self.base(t, cmd)
        scale, band = self.band(t)
        ref_next = self._ref_next(t)
        center = (ref_next - cmd) / self.max_delta
        desired = base + scale * np.clip(residual, -1.0, 1.0)
        self.ref = ref_next
        return np.clip(np.clip(desired, center - band, center + band), -1.0, 1.0)

    def residual_for(self, t: int, cmd, step) -> np.ndarray:
        """Residual that reproduces a desired command step (for demos from the scripted expert)."""
        scale, _ = self.band(t)
        return np.clip((np.asarray(step, dtype=float) - self.base(t, cmd)) / scale, -1.0, 1.0)


class ResidualQueensKissEnv:
    """QueensKissEnv + QKResidualController. Same reset / step / info interface."""

    def __init__(self, randomize: bool = True, seed: int | None = None, render_images: bool = True,
                 tracks: QKTracks | None = None, track_ids=None, phase1=PHASE1, phase2=PHASE2,
                 push_steps=None, **kwargs):
        from qk_env import QueensKissEnv

        self.env = QueensKissEnv(randomize=randomize, render_images=render_images, seed=seed, **kwargs)
        self.tracks = tracks or QKTracks()
        e = self.env
        self.ctrl = QKResidualController(self.tracks, e.max_delta, e.low, e.high, track_ids, phase1, phase2,
                                         push_steps=push_steps)
        self.prop_dim = e.prop_dim + 6
        self.img_shape, self.act_dim, self.max_action, self.horizon = e.img_shape, 6, 1.0, e.horizon
        self.base = np.zeros(6)
        self.last_step = np.zeros(6)

    def __getattr__(self, name):          # rng, robot, checker, cmd, t, ... of the wrapped environment
        return getattr(self.env, name)

    def _wrap(self, obs):
        self.base = self.ctrl.base(self.env.t, self.env.cmd)
        if isinstance(obs, dict):
            return {"img": obs["img"], "prop": np.concatenate([obs["prop"], self.base]).astype(np.float32)}
        return np.concatenate([obs, self.base]).astype(np.float32)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.ctrl.reset(self.env.cmd, self.env.scale)
        if self.env.phase1_only:
            self.env.stop_step = self.ctrl.split + PHASE1_HOLD
        return self._wrap(obs)

    @property
    def holding(self) -> bool:
        """Phase-1-only episode after the hand-over: the action has no effect."""
        return self.env.phase1_only and self.ctrl.is_phase2(self.env.t)

    def step(self, residual):
        e = self.env
        self.last_step = np.zeros(6) if self.holding else self.ctrl.step(e.t, e.cmd, residual)
        obs, reward, done, info = e.step(self.last_step)
        info["base_track"] = self.ctrl.track
        info["phase2"] = self.ctrl.is_phase2(e.t)
        return self._wrap(obs), reward, done, info

    def close(self):
        self.env.close()


__all__ = ["FRAME_STRIDE", "PHASE1", "PHASE2", "QKResidualController", "ResidualQueensKissEnv"]
