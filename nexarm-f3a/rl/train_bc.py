"""Behaviour cloning baseline on the demonstrations in outputs/rl/demos.npz.

The policy sees only the actor part of the observation (what the real robot knows). Every
tenth demo episode is held out for the validation curve.

Usage (in nexarm-f3a/):
    uv run --project plugin --with mujoco python rl/train_bc.py --seed 0
then evaluate:
    uv run --project plugin --with mujoco python rl/evaluate.py --policy outputs/rl/bc/seed0/policy.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import common
from agents import GaussianPolicy, save_policy, train_bc
from pawn_env import PawnMoveEnv


def plot_bc(hist: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["step"], hist["train_mse"], label="training episodes")
    ax.plot(hist["step"], hist["val_mse"], label="held-out episodes")
    ax.axvline(hist["best_step"], color="grey", ls="--", lw=1, label=f"kept (step {hist['best_step']})")
    ax.set_xlabel("gradient steps")
    ax.set_ylabel("action MSE (normalised actions)")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demos", type=Path, default=common.DEMO_FILE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10_000, help="the weights with the best held-out MSE are kept")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out = args.out_dir or common.OUT_DIR / "bc" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    task = json.loads(common.TASK_FILE.read_text(encoding="utf-8"))
    z = np.load(args.demos)
    s, a = z["s"][:, :PawnMoveEnv.ACTOR_DIM], z["a_clean"]
    horizon = int(task["horizon"])
    if len(s) % horizon:
        raise ValueError(f"{args.demos}: {len(s)} rows are not whole episodes of {horizon} steps")
    # Hold out every tenth recording, with all its noisy copies, so no copy leaks into training.
    src = z["src"] if "src" in z.files else np.arange(len(s)) // horizon
    held_out = np.unique(src)[9::10]
    val = np.isin(src, held_out)
    print(f"{len(s) // horizon} demo episodes from {len(np.unique(src))} recordings, "
          f"{(~val).sum()} training / {val.sum()} held-out transitions", flush=True)

    t0 = time.time()
    policy = GaussianPolicy(PawnMoveEnv.ACTOR_DIM, a.shape[1])
    hist = train_bc(policy, s[~val], a[~val], s[val], a[val], steps=args.steps, lr=args.lr)
    save_policy(policy, out / "policy.pt", kind="bc", seed=args.seed, demos=str(args.demos))
    (out / "bc_hist.json").write_text(json.dumps(hist), encoding="utf-8")
    plot_bc(hist, out / "bc_curve.png", f"Behaviour cloning, seed {args.seed}")
    print(f"BC seed {args.seed}: kept step {hist['best_step']} with held-out MSE {hist['best_val_mse']:.4f} "
          f"(last: train {hist['train_mse'][-1]:.4f}, held-out {hist['val_mse'][-1]:.4f}), "
          f"{time.time() - t0:.0f} s -> {out / 'policy.pt'}", flush=True)


if __name__ == "__main__":
    main()
