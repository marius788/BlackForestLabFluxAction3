"""Evaluate policies in the twin: N episodes per seed, in parallel, one CSV row per episode.

Policies:
  * a saved policy file: BC or SAC actor, or a residual actor (meta kind 'residual', runs on top
    of the base controller in ResidualPawnEnv);
  * ``base``   = the base controller alone (closest real demo of the move, residual 0);
  * ``replay`` = open-loop replay of a random real demonstration of the requested move.

Episode i of seed s always gets the same randomization (rng seeded with [s, i]), so different
policies are compared on identical start conditions.

Usage (in nexarm-f3a/):
    uv run --project plugin --with mujoco python rl/evaluate.py --policy outputs/rl/bc/seed0/policy.pt
    uv run --project plugin --with mujoco python rl/evaluate.py --policy replay base --no-dr
    uv run --project plugin --with mujoco python rl/evaluate.py --policy outputs/rl/sac/seed0/ckpt/*.pt
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import json
import time
from collections import Counter
from pathlib import Path

import common
import numpy as np


def run_episodes(policy_spec: str, jobs: list[tuple[int, int]], randomize: bool, dr: dict | None,
                 task_file: str, pawn_offset_m: float | None = None) -> list[dict]:
    import torch
    from agents import load_policy
    from pawn_env import PawnMoveEnv
    from residual_env import ResidualPawnEnv

    torch.set_num_threads(1)
    replay, policy, commands, info = None, None, None, {}
    if policy_spec in ("replay", "base"):
        residual = policy_spec == "base"
    else:
        policy = load_policy(Path(policy_spec))
        residual = policy.meta.get("kind") == "residual"
    kwargs = {"randomize": randomize, "dr": dr, "task_file": Path(task_file)}
    env = ResidualPawnEnv(**kwargs) if residual else PawnMoveEnv(**kwargs)
    inner = env.env if residual else env      # owns the rng and the episode state
    if policy_spec == "replay":
        from base_policy import DemoTracker
        tracks = DemoTracker()
        replay = {m: [t for t, mv in zip(tracks.tracks, tracks.moves) if mv == m] for m in inner.moves}
    rows = []
    for seed, i in jobs:
        inner.rng = np.random.default_rng([seed, i])
        offset = None
        if pawn_offset_m is not None:   # fixed distance in a random direction (robustness curve)
            angle = inner.rng.uniform(0, 2 * np.pi)
            offset = pawn_offset_m * np.array([np.cos(angle), np.sin(angle)])
        if replay is not None:
            move = inner.moves[inner.rng.integers(len(inner.moves))]
            commands = replay[move][inner.rng.integers(len(replay[move]))]
            obs = env.reset(move=move, start_state=commands[0], pawn_offset=offset)
        else:
            obs = env.reset(pawn_offset=offset)
        done = False
        while not done:
            if replay is not None:
                k = min(3 * (inner.t + 1), len(commands) - 1)
                action = np.clip((commands[k] - inner.cmd) / inner.max_delta, -1, 1)
            elif policy is None:
                action = np.zeros(6)
            else:
                action = policy.act(env.actor_obs(obs))
            obs, _, done, info = env.step(action)
        diagnostic = inner.checker.result() if info["failed_checks"] != "physics_stable" else {}
        rows.append({
            "seed": seed, "episode": i, "move": info["move"], "base_demo": info.get("base_demo", ""),
            "success": int(info["success"]),
            "failed_checks": info["failed_checks"], "return": round(inner.ret, 3),
            "max_lift_mm": round(info["max_lift"] * 1000, 2),
            "target_error_mm": diagnostic.get("target_error_mm"),
            "first_contact_frame": diagnostic.get("first_contact_frame"),
            "contact_parts": diagnostic.get("contact_parts"),
            "touched_others": diagnostic.get("touched_others"),
            "pawn_offset_mm": np.round(np.asarray(info["params"]["pawn_offset_m"]) * 1000, 2).tolist(),
            "board_offset_mm": np.round(np.asarray(info["params"]["board_offset_m"]) * 1000, 2).tolist(),
            "friction": round(info["params"]["friction"], 3), "mass": round(info["params"]["mass"], 3),
        })
    return rows


def evaluate(policy_spec: str, seeds: list[int], episodes: int, randomize: bool = True, workers: int = 5,
             dr: dict | None = None, task_file: Path = common.TASK_FILE,
             pawn_offset_m: float | None = None) -> tuple[list[dict], dict]:
    if not seeds or len(set(seeds)) != len(seeds) or episodes < 1 or workers < 1:
        raise ValueError("Expected unique seeds and positive episode and worker counts")
    jobs = [(s, i) for s in seeds for i in range(episodes)]
    chunks = [jobs[k::workers] for k in range(workers)]
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(run_episodes, policy_spec, c, randomize, dr, str(task_file), pawn_offset_m)
                   for c in chunks if c]
        rows = sorted((r for f in futures for r in f.result()), key=lambda r: (r["seed"], r["episode"]))
    summary = summarize(rows)
    summary["randomize"] = randomize
    return rows, summary


def summarize(rows: list[dict]) -> dict:
    per_seed = {}
    for r in rows:
        per_seed.setdefault(r["seed"], []).append(r["success"])
    rates = np.array([np.mean(v) for v in per_seed.values()])
    per_move = {}
    for r in rows:
        per_move.setdefault(r["move"], []).append(r["success"])
    failures = Counter(c for r in rows if not r["success"] for c in r["failed_checks"].split())
    errors = [r["target_error_mm"] for r in rows if r["success"] and r.get("target_error_mm") is not None]
    return {
        "protocol_version": common.REPLAY_VERSION,
        "episodes_per_seed": {str(k): len(v) for k, v in per_seed.items()},
        "episodes": len(rows),
        "seeds": len(per_seed),
        "success_mean": round(float(rates.mean()), 4),
        "success_std": round(float(rates.std(ddof=1)) if len(rates) > 1 else 0.0, 4),
        "success_per_seed": {str(k): round(float(np.mean(v)), 4) for k, v in per_seed.items()},
        "success_per_move": {k: round(float(np.mean(v)), 4) for k, v in sorted(per_move.items())},
        "failed_checks": dict(failures.most_common()),
        "median_success_error_mm": round(float(np.median(errors)), 2) if errors else None,
        "mean_return": round(float(np.mean([r["return"] for r in rows])), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", nargs="+", required=True, help="policy .pt file(s), globs, or 'replay'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=50, help="episodes per seed")
    parser.add_argument("--no-dr", action="store_true", help="nominal scene, no domain randomization")
    parser.add_argument("--pawn-offset-mm", type=float, nargs="+",
                        help="robustness curve: evaluate at these fixed pawn offsets (random direction)")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, help="output folder (default: next to the policy)")
    args = parser.parse_args()

    specs = []
    for p in args.policy:
        specs += [p] if p in ("replay", "base") else sorted(glob.glob(p)) or [p]
    offsets = args.pawn_offset_mm or [None]
    for spec in specs:
        for off in offsets:
            t0 = time.time()
            off_m = None if off is None else off / 1000
            rows, summary = evaluate(spec, args.seeds, args.episodes, not args.no_dr, args.workers,
                                     pawn_offset_m=off_m)
            builtin = spec in ("replay", "base")
            name = spec if builtin else Path(spec).stem
            tag = f"{name}_{'nodr' if args.no_dr else 'dr'}" + ("" if off is None else f"_off{off:g}mm")
            out_dir = args.out or (common.OUT_DIR / "eval" if builtin else Path(spec).parent / "eval")
            out_dir.mkdir(parents=True, exist_ok=True)
            with (out_dir / f"{tag}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            summary.update({"policy": spec, "randomize": not args.no_dr, "pawn_offset_mm": off,
                            "minutes": round((time.time() - t0) / 60, 1)})
            (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
            print(f"{tag}: success {summary['success_mean']:.1%} +- {summary['success_std']:.1%} "
                  f"({summary['episodes']} episodes, {summary['seeds']} seeds), per move "
                  f"{summary['success_per_move']}, failures {summary['failed_checks']}, "
                  f"{summary['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
