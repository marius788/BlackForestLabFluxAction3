"""How far may Queen and King stand off their squares before Queens Kiss model 1 fails? (simulation)

Every scenario starts at the home pose (as on the real arm) with the usual domain randomization. Queen and/or
King are shifted by a fixed distance in a random direction; scenario k uses the same direction and the same
randomization at every distance, so the conditions are paired. Model 1 runs to its hand-over step, then the
last command is held for HOLD_STEPS.

QueensKissChecker counts the King as toppled once it is 22 mm away from e5, which a 20 mm start offset almost
reaches by itself. Here the King must really lie (tilt > 60 deg) at the end.

    uv run --offline --project plugin --no-sync --with mujoco python tools/qk_offset_sweep.py --episodes 40 --out-dir <new folder>
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "rl"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SEED = 9100
HOLD_STEPS = 15
LYING_COS = math.cos(math.radians(60.0))
CONDITIONS = [("both", 0.0), ("both", 2.5), ("both", 5.0), ("both", 10.0), ("both", 20.0),
              ("queen", 5.0), ("queen", 10.0), ("queen", 20.0),
              ("king", 5.0), ("king", 10.0), ("king", 20.0)]
_W: dict = {}


def _init(policy_path: str) -> None:
    import torch
    from qk_residual_env import ResidualQueensKissEnv
    from qk_vision_models import load_policy

    torch.set_num_threads(1)
    policy = load_policy(Path(policy_path), "cpu")
    if policy.meta.get("kind") != "residual":
        raise ValueError("expected a residual model 1 policy")
    _W.update(policy=policy, env=ResidualQueensKissEnv(track_ids=policy.meta.get("track_ids")))


def _clean_start(e, queen_xy, king_xy) -> bool:
    """Both pieces upright, where they were put, and not touching each other."""
    c = e.checker
    if min(c.queen.xmat[8], c.king.xmat[8]) < math.cos(math.radians(5.0)):
        return False
    if max(np.linalg.norm(c.queen.xpos[:2] - queen_xy), np.linalg.norm(c.king.xpos[:2] - king_xy)) > 0.0015:
        return False
    d = e.robot.data
    return not any((c.queen_geom[a] and c.king_geom[b]) or (c.queen_geom[b] and c.king_geom[a])
                   for a, b in d.contact.geom[:d.ncon])


def _episode(task) -> dict:
    mode, mm, ep = task
    env, policy = _W["env"], _W["policy"]
    e, t0 = env.env, time.time()
    directions = np.random.default_rng([SEED, ep, 1])
    for redraw in range(50):
        angles = directions.uniform(0.0, 2.0 * math.pi, 2)
        offs = [mm / 1000.0 * np.array([math.cos(a), math.sin(a)]) for a in angles]
        q_off = offs[0] if mode in ("both", "queen") else np.zeros(2)
        k_off = offs[1] if mode in ("both", "king") else np.zeros(2)
        e.rng = np.random.default_rng([SEED, ep])
        obs = env.reset(start_state=e.task["home_pose"], queen_offset=q_off, king_offset=k_off)
        if _clean_start(e, e.checker.d5_xyz[:2] + q_off, e.checker.e5_xyz[:2] + k_off):
            break
    else:
        raise RuntimeError(f"no clean start for {task}")
    info: dict = {"physics_stable": True}
    queen_ok = False
    for _ in range(env.ctrl.split):
        obs, _, done, info = env.step(policy.act(obs, "cpu"))
        if done:
            break
    e.render_images = False  # nobody looks at the images while the command is held
    for _ in range(HOLD_STEPS):
        if not info["physics_stable"]:
            break
        _, _, _, info = e.step(np.zeros(6))
        queen_ok = queen_ok or e.checker.checks()["queen_on_e5"]
    e.render_images = True
    stable = bool(info["physics_stable"])
    checks = e.checker.checks() if stable else {}
    lying = stable and bool(e.checker.king.xmat[8] < LYING_COS)
    grasp = bool(checks.get("queen_grasp", False))
    return {"mode": mode, "mm": mm, "ep": ep, "queen_grasp": grasp, "king_lying": lying,
            "queen_on_e5": bool(queen_ok), "phase1": bool(grasp and lying and queen_ok), "stable": stable,
            "queen_offset_mm": (q_off * 1000).round(2).tolist(), "king_offset_mm": (k_off * 1000).round(2).tolist(),
            "track": int(env.ctrl.track), "redraws": redraw, "seconds": round(time.time() - t0, 1)}


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (mid - half) / (1 + z * z / n), 100 * (mid + half) / (1 + z * z / n)


def table(rows: list[dict]) -> str:
    names = {"both": "Dame + Koenig", "queen": "nur Dame", "king": "nur Koenig"}
    out = ["| Versatz | mm | n | Dame gegriffen | Koenig liegt | Dame auf e5 | alles ok | 95 %-Intervall |",
           "|---|---|---|---|---|---|---|---|"]
    for mode, mm in CONDITIONS:
        r = [x for x in rows if x["mode"] == mode and x["mm"] == mm]
        if r:
            rate = [100 * np.mean([x[k] for x in r]) for k in ("queen_grasp", "king_lying", "queen_on_e5", "phase1")]
            lo, hi = wilson(sum(x["phase1"] for x in r), len(r))
            out.append(f"| {names[mode]:13s} | {mm:4.1f} | {len(r):3d} | " + " | ".join(f"{v:3.0f} %" for v in rate)
                       + f" | {lo:.0f}-{hi:.0f} % |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, default=ROOT / "policies/queens_kiss_v2/qk_residual/seed4/policy.pt")
    ap.add_argument("--episodes", type=int, default=40, help="scenarios per condition")
    ap.add_argument("--modes", nargs="+", default=["both"], choices=["both", "queen", "king"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / "episodes.jsonl"
    if jsonl.exists():
        raise SystemExit(f"{jsonl} exists, choose another --out-dir")
    tasks = [(m, mm, ep) for ep in range(args.episodes) for m, mm in CONDITIONS if m in args.modes]
    print(f"Modell 1: {args.policy}\n{len(tasks)} Episoden, {args.workers} Prozesse, Start = home\n", flush=True)
    rows, t0 = [], time.time()
    yes = {True: "ja  ", False: "NEIN"}
    with mp.get_context("spawn").Pool(args.workers, _init, (str(args.policy),)) as pool, \
            jsonl.open("w", encoding="utf-8") as f:
        for r in pool.imap_unordered(_episode, tasks, chunksize=1):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            left = (time.time() - t0) / len(rows) * (len(tasks) - len(rows)) / 60
            print(f"[{len(rows):4d}/{len(tasks)}] {r['mode']:5s} {r['mm']:4.1f} mm  Szenario {r['ep']:3d}  "
                  f"Dame gegriffen {yes[r['queen_grasp']]}  Koenig liegt {yes[r['king_lying']]}  "
                  f"Dame auf e5 {yes[r['queen_on_e5']]}  Rest ~{left:.0f} min", flush=True)
            if len(rows) % 25 == 0 and len(rows) < len(tasks):
                print("\nZwischenstand\n" + table(rows) + "\n", flush=True)
    text = table(rows)
    (args.out_dir / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nERGEBNIS ({(time.time() - t0) / 60:.1f} min)\n{text}\n\nFERTIG", flush=True)


if __name__ == "__main__":
    main()
