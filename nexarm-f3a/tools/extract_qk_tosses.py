"""Toss library for the model-2 base from real king-toss recordings (LeRobot v3, 30 fps).

    python tools/extract_qk_tosses.py "F:/queens kiss/nexarm_king_toss_20261217_172251" \
                                      "F:/queens kiss/nexarm_king_toss_20261217_173148"

Per episode, from the leader command (action, robot degrees, gripper 0 open .. 100 closed):
  grasp    an open -> closed edge of the gripper (> 50). A gripper that is closed when the recording starts
           is the rest pose, not a grasp; closing it again at the end is not a grasp either.
  release  the next closed -> open edge
  toss     the last grasp/release pair with a throw: arm step of >= THROW_MIN_DEG per 10 Hz step within
           0.5 s before the release (a dropped or re-placed King is released at standstill)
  windup   the pause before the throw: slowest 10 Hz command step in [release - 1.0 s, release - 0.1 s]
  throw    absolute commands every 3rd frame (10 Hz) from windup to release + FOLLOW_S
The 10 Hz grid is anchored at the windup frame. Episodes without a toss are skipped.

Writes rl/qk_real_tosses.json, read by rl/qk_phase2_env.py (QKPhase2Base, toss="real").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "rl" / "qk_real_tosses.json"
FPS, STRIDE = 30, 3
CLOSE_THR = 50.0
SEARCH_S = (1.0, 0.1)
FOLLOW_S = 0.5
THROW_MIN_DEG = 8.0


def grasp_release_pairs(actions: np.ndarray) -> list[tuple[int, int]]:
    """(grasp frame, release frame) for every open -> closed -> open cycle of the gripper command."""
    closed = actions[:, 5] > CLOSE_THR
    edges = np.flatnonzero(np.diff(closed.astype(np.int8))) + 1
    pairs = []
    for c0 in (int(i) for i in edges if closed[i]):
        opened = np.flatnonzero(~closed[c0:])
        if opened.size:
            pairs.append((c0, c0 + int(opened[0])))
    return pairs


def toss_pair(actions: np.ndarray) -> tuple[int, int] | None:
    """The grasp/release pair of the toss: the last one released during a fast arm motion."""
    for c0, r0 in reversed(grasp_release_pairs(actions)):
        lo = max(c0, r0 - FPS // 2)
        if r0 - lo > STRIDE and np.abs(actions[lo + STRIDE:r0 + 1, :5] - actions[lo:r0 + 1 - STRIDE, :5]).max() >= THROW_MIN_DEG:
            return c0, r0
    return None


def extract(actions: np.ndarray) -> dict | None:
    pair = toss_pair(actions)
    if pair is None:
        return None
    c0, r0 = pair
    lo, hi = max(c0, r0 - int(SEARCH_S[0] * FPS)), r0 - int(SEARCH_S[1] * FPS)
    if hi - lo < STRIDE:
        return None
    speed = np.abs(actions[lo + STRIDE:hi + STRIDE, :5] - actions[lo:hi, :5]).max(axis=1)
    w = lo + int(np.argmin(speed))
    end = min(len(actions) - 1, r0 + int(FOLLOW_S * FPS))
    idx = np.arange(w, end + 1, STRIDE)
    throw = actions[idx[1:]]
    steps = np.abs(np.diff(actions[idx, :5], axis=0))
    return {
        "close_s": round(c0 / FPS, 2), "release_s": round(r0 / FPS, 2), "windup_s": round(w / FPS, 2),
        "windup": np.round(actions[w], 2).tolist(),
        "throw": np.round(throw, 2).tolist(),
        "release_step": int(np.flatnonzero(throw[:, 5] < CLOSE_THR)[0]) if (throw[:, 5] < CLOSE_THR).any() else None,
        "peak_step_deg": np.round(steps.max(axis=0), 1).tolist(),
    }


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    tosses, skipped, robots = [], [], set()
    for root in args.datasets:
        data = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
        robots.add(json.loads((root / "meta" / "info.json").read_text(encoding="utf-8")).get("robot_type"))
        for ep, g in data.groupby("episode_index"):
            t = extract(np.stack(g["action"].to_numpy()).astype(float))
            if t is None:
                skipped.append(f"{root.name}/{int(ep)}")
                continue
            tosses.append({"dataset": root.name, "episode": int(ep), **t})
    if not tosses:
        raise SystemExit(f"no toss found (skipped {skipped})")
    peak = np.array([t["peak_step_deg"] for t in tosses])
    lib = {
        "source": [d.name for d in args.datasets], "robot_type": sorted(map(str, robots)), "fps": FPS // STRIDE,
        "units": "robot degrees, gripper 0 open .. 100 closed (action = leader command)",
        "skipped_episodes": skipped,
        "peak_step_deg_median": np.round(np.median(peak, axis=0), 1).tolist(),
        "peak_step_deg_max": np.round(peak.max(axis=0), 1).tolist(),
        "tosses": tosses,
    }
    args.out.write_text(json.dumps(lib, indent=1), encoding="utf-8")
    print(f"{len(tosses)} tosses, skipped {skipped} -> {args.out}")
    print("peak 10 Hz step per joint (deg): median", lib["peak_step_deg_median"], "max", lib["peak_step_deg_max"])
    for t in tosses:
        print(f"{t['dataset'][-6:]} ep{t['episode']:2d} windup {np.round(t['windup'][:5], 0).tolist()} "
              f"throw {len(t['throw'])} steps, release at step {t['release_step']}")


if __name__ == "__main__":
    main()
