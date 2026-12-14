"""Collect complete, stable residual episodes in the Lab 12 replay format.

The scripted tracker aims for residual zero. Apply Gaussian noise to the executed residual
and retain both successes and ordinary task failures for SAC.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time
from pathlib import Path

import common
import numpy as np
from replay import fold_episode

RESIDUAL_DEMO_FILE = common.OUT_DIR / "residual_demos_v2.npz"
NODR_DEMO_FILE = common.OUT_DIR / "residual_demos_v2_nodr.npz"
FIELDS = ("s", "a", "R", "s2", "disc", "d")


def collect_episodes(env, course, n_success, noise):
    rows = []
    ok = []
    n_ok = n_ep = discarded = 0
    while n_ok < n_success:
        obs = env.reset()
        episode = []
        done = False
        while not done:
            action = env.scripted_action(noise_scale=noise)
            nxt, reward, done, info = env.step(action)
            episode.append((obs, action, reward, nxt, done))
            obs = nxt
        folded = fold_episode(course, episode, info)
        if not folded:
            discarded += 1
            if discarded > max(10, n_success):
                raise RuntimeError("Repeated simulator failures during demo collection")
            continue
        rows.extend(folded)
        ok.extend([info["success"]] * len(folded))
        n_ok += int(info["success"])
        n_ep += 1
    arrays = {key: np.asarray(values, dtype=np.float32) for key, values in zip(FIELDS, zip(*rows), strict=True)}
    arrays["ok"] = np.asarray(ok, dtype=bool)
    common.validate_replay(arrays, env, common.REPLAY_VERSION, env.randomize, n_ep)
    return arrays, n_ep, discarded


def _collect(seed: int, n_success: int, noise: float, randomize: bool):
    course = common.load_course()
    from residual_env import ResidualPawnEnv

    course.set_seed(seed)
    env = ResidualPawnEnv(randomize=randomize, seed=seed)
    return collect_episodes(env, course, n_success, noise)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--successes", type=int, default=60)
    parser.add_argument("--noise", type=float, default=0.06)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--no-dr", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.successes < 1 or not 0 <= args.noise <= 1:
        parser.error("positive workers and successes, noise between 0 and 1 required")

    t0 = time.time()
    out = args.out or (NODR_DEMO_FILE if args.no_dr else RESIDUAL_DEMO_FILE)
    out.parent.mkdir(parents=True, exist_ok=True)
    per_worker = [args.successes // args.workers + (i < args.successes % args.workers) for i in range(args.workers)]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_collect, args.seed + i, n, args.noise, not args.no_dr)
                   for i, n in enumerate(per_worker) if n]
        parts = [f.result() for f in futures]
    merged = {key: np.concatenate([part[key] for part, _, _ in parts]) for key in (*FIELDS, "ok")}
    n_ep = sum(count for _, count, _ in parts)
    discarded = sum(count for _, _, count in parts)
    # The clean residual of the scripted tracker is always zero.
    np.savez_compressed(out, **merged, a_clean=np.zeros_like(merged["a"]), n_ep=n_ep,
                        n_ok=args.successes, discarded=discarded, replay_version=common.REPLAY_VERSION,
                        randomized=not args.no_dr)
    print(f"base controller: {args.successes}/{n_ep} successful, {discarded} unstable episodes excluded, "
          f"{len(merged['s'])} transitions -> {out} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
