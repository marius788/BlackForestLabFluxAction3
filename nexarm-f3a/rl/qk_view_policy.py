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

Close the viewer window to stop. Mouse: left drag rotates, right drag moves, wheel zooms; double-click a
body to select it. Each finished episode prints its result (same checks as the evaluation).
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, required=True, help="policy.pt from qk_train.py (BC, SAC or residual)")
    ap.add_argument("--episodes", type=int, default=5, help="number of scenarios to play")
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

    def run(k: int, handle=None) -> tuple[dict, dict]:
        inner.rng = np.random.default_rng([args.eval_seed, k])
        o, done, info = env.reset(), False, {}
        if handle is not None:
            handle.sync()
        while not done:
            if handle is not None and not handle.is_running():
                return {}, {}
            t0 = time.perf_counter()
            o, _, done, info = env.step(policy.act(o, "cpu"))
            if handle is not None:
                handle.sync()
                rest = step_dt - (time.perf_counter() - t0)
                if rest > 0:
                    time.sleep(rest)
        res = inner.checker.result() if info.get("physics_stable", True) else {}
        return info, res

    print(f"{kind} policy {args.policy} | scenarios {args.start}..{args.start + args.episodes - 1} "
          f"(eval seed {args.eval_seed}, {'no DR' if args.no_dr else 'with DR'}) | {args.speed:.1f}x", flush=True)
    print("A CPU without GPU renders the policy's camera images at roughly real time (~35-45 s per episode).",
          flush=True)
    results = []
    try:
        with viewer.launch_passive(m, d) as handle:
            _set_camera(handle.cam)
            k, shown = args.start, 0
            while shown < args.episodes and handle.is_running():
                if args.only_failures:
                    info, _ = run(k)                   # headless pass to find a failure
                    if info.get("success"):
                        print(f"scenario {k:3d}: success (skipped)", flush=True)
                        k += 1
                        continue
                info, res = run(k, handle)
                if not info:
                    break
                print(_result_line(k, info, res), flush=True)
                results.append(bool(info.get("success")))
                shown += 1
                k += 1
                end = time.perf_counter() + args.pause
                while time.perf_counter() < end and handle.is_running():
                    handle.sync()
                    time.sleep(0.05)
    finally:
        env.close()
    if results:
        print(json.dumps({"shown": len(results), "success": int(sum(results))}), flush=True)


if __name__ == "__main__":
    main()
