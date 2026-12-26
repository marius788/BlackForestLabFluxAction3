"""Matched counterfactuals for the unchanged 38-D actor. Simulation only."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .data import read_jsonl
from .geometry import ROOT, angle_error
from .inference import NeuralPoseProvider, OpenCVPoseProvider, Stability
from .synthetic import Render

sys.path.insert(0, str(ROOT / "rl"))
from agents import load_policy
from qk_phase2_env import ACTOR_DIM, Phase2Env, QKPhase2Base


class GroundTruthPoseProvider:
    def measure(self, base):
        return base.king_true()


class NoisyPoseProvider:
    def measure(self, base):
        p, a = base.king_true()
        p[:2] += base.error_xy
        theta = base.error_angle
        c, s = np.cos(theta), np.sin(theta)
        a[:2] = np.array([[c, -s], [s, c]]) @ a[:2]
        return p, a


class EmpiricalPoseProvider:
    """Joint bootstrap including detection and release failures, from independent real trials."""

    def __init__(self, path, seed):
        self.rows = list(read_jsonl(path))
        if not self.rows or not all(
            r.get("independent_real") and (not r["valid"] or ("delta_mm" in r and "signed_angle_deg" in r))
            for r in self.rows
        ):
            raise ValueError("require independently measured trials including failures")
        self.rng = np.random.default_rng(seed)

    def measure(self, base):
        row = self.rng.choice(self.rows)
        if not row["valid"]:
            base.abort_reason = row.get("reason") or "empirical_rejection"
            return None
        p, a = base.king_true()
        theta = np.arctan2(a[1], a[0]) + np.radians(row["signed_angle_deg"])
        return p + np.asarray(row["delta_mm"]) / 1000, np.array([np.cos(theta), np.sin(theta), 0.0])


class GraspProxyProvider(EmpiricalPoseProvider):
    """Bootstrap the historical grasp-minus-contour residual, not independent ground truth."""

    def __init__(self, paths, seed):
        self.rows = []
        self.rng = np.random.default_rng(seed)
        for path in paths:
            for r in json.loads(path.read_text(encoding="utf8"))["rows"]:
                if "err_xy_mm" in r and "err_axis_signed_deg" in r:
                    dx, dy = r["err_xy_mm"]
                    self.rows.append(
                        {
                            "valid": True,
                            "delta_mm": [-dx, -dy, 0.0],
                            "signed_angle_deg": -r["err_axis_signed_deg"],
                        }
                    )
                else:
                    self.rows.append({"valid": False, "reason": "no_fk_pair"})
        if not self.rows:
            raise ValueError("no proxy trials")


class FramesProvider:
    def __init__(self, provider, frames):
        self.provider, self.frames = provider, frames

    def measure(self, base):
        self.provider.gate = Stability()
        self.provider.last = None
        if len(self.frames) != 4:
            base.abort_reason = "missing_frames"
            return None
        for t, rgb in self.frames:
            p = self.provider(rgb, t, True)  # V3 fixed simulation calibration
        base.detected = p.detected
        if not p.valid:
            base.abort_reason = p.rejection_reason
            return None
        return p.measurement()


class MatchedBase(QKPhase2Base):
    # Let the lift settle for four steps for ALL methods. The inherited lift action only
    # checks position speed while waiting. A constant placeholder cannot select the pick.
    SETTLE_SPEED = 0.0
    SETTLE_MAX_STEPS = 3

    def reset(self, *args, **kwargs):
        self.detected = None
        self.signature = None
        self.error = None
        return super().reset(*args, **kwargs)

    def _king(self):
        return self.measured if self.measured is not None else (np.zeros(3), np.zeros(3))

    def clean_action(self):
        action = super().clean_action()
        if (
            self.capture
            and self.mode == "lift"
            and self._lift_done
            and self._settle_t > self.SETTLE_MAX_STEPS - 3
        ):
            self._capture_frame()
        return action

    def _capture_frame(self):
        self.frames.append((self.env.t / 10, self.render.frame()))

    def _plan_king(self):
        if self.capture:
            self._capture_frame()
        self.signature = np.r_[self.env.t, self.env.robot.data.qpos, self.env.robot.data.qvel].copy()
        self.measured = self.provider.measure(self)
        if self.measured is None:
            return False
        return self._plan_measured()

    def _plan_measured(self):
        # Ground truth is used for scoring only after measurement has finished.
        p, a = self.measured
        gt, ax = self.king_true()
        self.error = [
            float(1000 * np.linalg.norm(p - gt)),
            float(angle_error(np.degrees(np.arctan2(a[1], a[0])), np.degrees(np.arctan2(ax[1], ax[0])))),
        ]
        return super()._plan_king()


def compare(args):
    policy = load_policy(args.policy)
    if policy.obs_dim != ACTOR_DIM or ACTOR_DIM != 38:
        raise ValueError("expected 38-D policy")
    meta = policy.meta
    ids = meta["track_ids"]
    if args.held_out:
        from qk_expert import QKTracks

        episodes = QKTracks().episodes
        ids = [i for i in ids if episodes[i] >= 50]
    env = Phase2Env(
        track_ids=ids,
        res_scale=meta["res_scale"],
        grip_delay_frames=args.delay,
        toss=meta["toss"],
        toss_speed_scale=meta["toss_speed_scale"],
    )
    b = env.base = MatchedBase(env.env, env.tracks, ids, toss=meta["toss"])
    if not 3 <= args.wait_steps <= 15:
        raise ValueError("wait_steps must be 3..15 at 10 Hz")
    b.SETTLE_MAX_STEPS = args.wait_steps
    frames = b.frames = []
    b.render = Render(env.robot)
    methods = {
        "perfect": GroundTruthPoseProvider(),
        "gaussian": NoisyPoseProvider(),
        "opencv": FramesProvider(OpenCVPoseProvider(cv2.imread(args.reference)[:, :, ::-1]), frames),
        "neural": FramesProvider(NeuralPoseProvider(args.weights), frames),
    }
    if args.empirical:
        methods["empirical"] = EmpiricalPoseProvider(args.empirical, args.seed)
    if args.fk_proxy:
        methods["fk_proxy"] = GraspProxyProvider(args.fk_proxy, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    try:
        with (args.out / "episodes.jsonl").open("x") as f:
            for k in range(args.episodes):
                frames.clear()
                b.render.cam.rng = np.random.default_rng([args.seed, k, 1])
                for name, provider in methods.items():
                    b.capture = name == "perfect"
                    b.provider = provider
                    env.env.rng = np.random.default_rng([args.seed, k])
                    obs = env.reset()
                    done, info = False, {}
                    lifted_after_measurement = False
                    while not done and b.mode != "abort":
                        measurement_available = b.measured is not None
                        obs, _, done, info = env.step(policy.act(obs[:ACTOR_DIM]))
                        if measurement_available:
                            current_height = float(env.checker.king.xpos[2] - env.checker.surface_z)
                            lifted_after_measurement |= current_height > 0.05
                    if b.capture:
                        signature = b.signature
                    elif signature is None or b.signature is None:
                        assert b.signature is signature
                    else:
                        np.testing.assert_allclose(b.signature, signature, rtol=0, atol=1e-9)
                    row = {
                        "k": k,
                        "method": name,
                        "track": int(b.track),
                        "phase1": bool(env.phase1_ok),
                        "handover": b.signature is not None,
                        "detected": b.detected,
                        "measured": b.measured is not None,
                        "abort": b.abort_reason,
                        "errors": b.error,
                        "lifted": bool(info.get("king_lifted")),
                        "lifted_after_measurement": lifted_after_measurement,
                        "success": bool(info.get("success") and b.measured is not None),
                    }
                    print(json.dumps(row), file=f, flush=True)
                print("scenario", k, flush=True)
    finally:
        b.render.r.close()
        env.close()
    data = list(read_jsonl(args.out / "episodes.jsonl"))
    stats = {}
    for method in methods:
        samples = [r for r in data if r["method"] == method]
        stats[method] = dict(
            n=len(samples),
            **{
                key: sum(bool(r[key]) for r in samples)
                for key in (
                    "phase1",
                    "handover",
                    "measured",
                    "lifted",
                    "lifted_after_measurement",
                    "success",
                    "abort",
                )
            },
        )
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--empirical", type=Path)
    p.add_argument("--fk-proxy", type=Path, nargs="+")
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--wait-steps", type=int, default=3)
    p.add_argument("--held-out", action="store_true", help="only source episodes in session two")
    p.add_argument("--seed", type=int, default=19100)
    p.add_argument("--episodes", type=int, default=10)
    compare(p.parse_args())
