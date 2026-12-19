"""Watch a trained Queens Kiss vision policy live in the interactive MuJoCo viewer.

Runs the same environment as qk_evaluate.py: the policy sees the rendered 84x84 scene + wrist images and
acts deterministically. Scenario k uses env.rng = default_rng([eval_seed, k]), so the episodes match the
evaluation files: eval seed 9000 = the 200 fresh re-evaluation scenarios, 7000 = the 50 training-eval
scenarios. Without --no-dr the domain randomization of the evaluation is on (start pose, piece offsets,
friction, mass, latency, joint noise).

    uv run --project plugin --no-sync --with mujoco python rl/qk_view_policy.py \
        --policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt --episodes 5
    ... --policy policies/queens_kiss_v2/ablation_sac_anchor05/seed1/policy.pt --start 10 --speed 2
    ... --policy policies/queens_kiss_v2/qk_bc/seed2/policy.pt --only-failures --episodes 3

Keys in the viewer window: Right arrow = next scenario, Left arrow = previous scenario, Up arrow = restart
the scenario, Space = pause / resume. Close the window to stop. Mouse: left drag rotates, right drag moves,
wheel zooms. Each finished episode prints its result (same checks as the evaluation).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from qk_env import FRAMES_PER_STEP
from qk_evaluate import _make_env


def _set_camera(cam) -> None:
    # Same framing as check_qk_replays.watch_live: table, board, red box and arm in view.
    cam.lookat[:] = [-0.08, -0.26, 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.72, 125.0, -34.0


def _result_line(k: int, info: dict, res: dict) -> str:
    if info.get("success"):
        status = "SUCCESS"
    elif res.get("phase1_passed"):
        status = "phase 1 ok, king not in box"
    elif not info.get("physics_stable", True):
        status = "physics unstable"
    else:
        status = "phase 1 failed"
    return (f"scenario {k:3d}: {status:28s} | queen->e5 {res.get('queen_e5_error_mm', float('nan')):5.1f} mm | "
            f"failed: {info.get('failed_checks') or '-'}")


class Keys:
    """Key presses from the viewer window (GLFW key codes); called from the viewer thread."""

    NEXT, PREV, RESTART, PAUSE = 262, 263, 265, 32      # right arrow, left arrow, up arrow, space

    def __init__(self):
        self.cmd: int | None = None
        self.paused = False

    def __call__(self, key: int) -> None:
        if key == self.PAUSE:
            self.paused = not self.paused
            print("paused (space to resume)" if self.paused else "resumed", flush=True)
        elif key in (self.NEXT, self.PREV, self.RESTART):
            self.cmd = key

    def take(self) -> int | None:
        cmd, self.cmd = self.cmd, None
        return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, required=True, help="policy.pt from qk_train.py (BC, SAC or residual)")
    ap.add_argument("--episodes", type=int, default=10,
                    help="scenarios start..start+episodes-1 (with --only-failures: number of failures to show)")
    ap.add_argument("--start", type=int, default=0, help="first scenario index")
    ap.add_argument("--eval-seed", type=int, default=9000, help="9000 = fresh re-eval scenarios, 7000 = training evals")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time, 10 Hz control)")
    ap.add_argument("--no-dr", action="store_true", help="nominal scene without domain randomization")
    ap.add_argument("--only-failures", action="store_true",
                    help="skip (without drawing) scenarios the policy solves; shows only failures")
    ap.add_argument("--pause", type=float, default=1.5, help="seconds to hold the final state of an episode")
    args = ap.parse_args()

    from mujoco import viewer
    from qk_vision_models import load_policy

    policy = load_policy(args.policy)
    kind = policy.meta.get("kind", "bc")
    env = _make_env(kind == "residual", not args.no_dr, policy.meta.get("track_ids"))
    inner = getattr(env, "env", env)
    m, d = inner.robot.model, inner.robot.data
    step_dt = (FRAMES_PER_STEP / 30.0) / max(args.speed, 0.05)
    keys = Keys()

    def run(k: int, handle=None):
        """Play scenario k. Returns ("done", info, res), ("key", None, None) or ("closed", None, None)."""
        inner.rng = np.random.default_rng([args.eval_seed, k])
        o, done, info = env.reset(), False, {}
        if handle is not None:
            handle.sync()
        while not done:
            if handle is not None:
                while keys.paused and keys.cmd is None and handle.is_running():
                    handle.sync()
                    time.sleep(0.05)
                if not handle.is_running():
                    return "closed", None, None
                if keys.cmd is not None:
                    return "key", None, None
            t0 = time.perf_counter()
            o, _, done, info = env.step(policy.act(o, "cpu"))
            if handle is not None:
                handle.sync()
                rest = step_dt - (time.perf_counter() - t0)
                if rest > 0:
                    time.sleep(rest)
        res = inner.checker.result() if info.get("physics_stable", True) else {}
        return "done", info, res

    last = args.start + args.episodes - 1
    print(f"{kind} policy {args.policy} | "
          + (f"first {args.episodes} failures from scenario {args.start}" if args.only_failures
             else f"scenarios {args.start}..{last}")
          + f" (eval seed {args.eval_seed}, {'no DR' if args.no_dr else 'with DR'}) | {args.speed:.1f}x", flush=True)
    print("A CPU without GPU renders the policy's camera images at roughly real time (~35-45 s per episode).",
          flush=True)
    print("Keys in the viewer window: Right = next scenario, Left = previous, Up = restart, Space = pause.",
          flush=True)
    results: dict[int, bool] = {}
    failures: list[int] = []          # scenarios shown in --only-failures mode, for Left
    try:
        with viewer.launch_passive(m, d, key_callback=keys) as handle:
            _set_camera(handle.cam)
            k = args.start
            while handle.is_running():
                if args.only_failures and len(failures) >= args.episodes and k not in failures:
                    break
                if not args.only_failures and k > last:
                    break
                if args.only_failures and k not in failures:
                    info, _ = run(k)[1:]               # headless pass to find a failure
                    if info.get("success"):
                        print(f"scenario {k:3d}: success (skipped)", flush=True)
                        k += 1
                        continue
                    failures.append(k)
                state, info, res = run(k, handle)
                if state == "closed":
                    break
                if state == "done":
                    print(_result_line(k, info, res), flush=True)
                    results[k] = bool(info.get("success"))
                    end = time.perf_counter() + args.pause
                    while (time.perf_counter() < end or keys.paused) and keys.cmd is None and handle.is_running():
                        handle.sync()
                        time.sleep(0.05)
                cmd = keys.take()
                if cmd == Keys.RESTART:
                    print(f"scenario {k:3d}: restart", flush=True)
                elif cmd == Keys.PREV:
                    if args.only_failures:
                        earlier = [f for f in failures if f < k]
                        k = earlier[-1] if earlier else k
                    else:
                        k = max(0, k - 1)
                    print(f"-> scenario {k}", flush=True)
                else:
                    if cmd == Keys.NEXT and state != "done":
                        print(f"scenario {k:3d}: skipped", flush=True)
                    k += 1
    finally:
        env.close()
    if results:
        print(json.dumps({"shown": len(results), "success": int(sum(results.values()))}), flush=True)


if __name__ == "__main__":
    main()
