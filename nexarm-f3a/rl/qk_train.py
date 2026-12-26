"""Train the Queens Kiss vision policies (Lab 12 vision recipe + RLPD details of rl/agents.py).

--mode bc        Vision-BC: PixelPolicy, tanh(mu) -> clean expert actions of successful demos,
                 random_shift(pad=4), cosine LR, early stopping on 10 % held-out episodes.
                 Writes policy.pt, bc_hist.json, bc_curve.png and the 50-episode BC evaluation.
--mode sac       Vision-SAC from the BC actor (--bc, default outputs/rl/qk_bc/seed<seed>/policy.pt).
--mode residual  Vision-Residual-SAC: ResidualQueensKissEnv (prop 19D), actor starts at mu ~ 0.

SAC (both modes), as in lab12_vision.train_offpolicy + notebook cell lab12v-24:
* critic PixelQ (2 heads, LayerNorm), encoder initialised from the actor's;
* GPU PixelReplay, n_step 3, gamma 0.99, no (1 - done) at the time limit (horizon 273);
* symmetric sampling: every batch of 256 is half demos, half online data; independent
  random_shift(pad=4) on img and img_next;
* --warmup critic-only updates on the demo buffer, then --actor-delay online critic-only updates
  (critic burn-in) before the actor may move;
* episodes with info["physics_stable"] == False are dropped before add_episode;
* every --eval-every steps: 50 fixed evaluation scenarios ([eval_seed, k]) in a worker pool, and a
  checkpoint ckpt/step_XXXXXX.pt.

Collapse protection (run of 2026-12-16: BC -> SAC fell from 45 % to 0 % within 1000 actor updates):
* --bc-reg W: TD3+BC-style term W * max(1, mean|Q|) * ||tanh(mu) - a_clean||^2 on the demo half of every batch
  (successful demos only), W decays linearly to --bc-reg-end over --bc-reg-steps environment steps
  after the actor is released (DAPG-style). 0 (default) = off, i.e. the plain Lab 12 SACAgent;
* --actor-delay / --warmup: longer critic burn-in, so the actor follows a calibrated Q;
* --init-alpha: entropy temperature matched to the reward scale (rewards ~0.03-0.1 per step).
Recommended for --mode sac: --bc-reg 1.0 --bc-reg-end 0.1 --bc-reg-steps 100000 --actor-delay 20000
--init-alpha 0.01 (see rl/slurm/qk_submit_all.sh).

GPU node:
    MUJOCO_GL=egl python rl/qk_train.py --mode bc --seed 0
    MUJOCO_GL=egl python rl/qk_train.py --mode sac --seed 0
    MUJOCO_GL=egl python rl/qk_train.py --mode residual --seed 0
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import common
import numpy as np
import torch
from qk_collect_demos import DEMO_FILES, track_ids
from qk_evaluate import EVAL_SEED, RUN_DIRS, EvalPool
from qk_vision_models import (PixelPolicy, PixelReplay, VisionSAC, bc_reg_weight, bc_train, load_demos, load_policy,
                              random_shift, residual_policy, save_policy)


def log(msg: str) -> None:
    print(msg, flush=True)


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def env_dr(args) -> dict | None:
    """Domain randomisation overrides of the training and evaluation environments."""
    from qk_env import DR_SCENES

    return DR_SCENES[args.scene]


def bc_curve(hist: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(hist["step"], hist["train_mse"], label="train MSE (successful demos, random shift)")
    ax.plot(hist["step"], hist["val_mse"], label=f"held-out MSE ({hist['val_episodes']} episodes)")
    ax.axvline(hist["best_step"], color="k", ls="--", lw=0.8, label=f"kept: step {hist['best_step']}")
    ax.set_yscale("log")
    ax.set_xlabel("gradient steps")
    ax.set_ylabel("MSE of tanh(mu) vs clean action")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Queens Kiss Vision-BC")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


# ------------------------------------------------------------------------------------------ BC
def run_bc(args, device, ids, out: Path) -> None:
    demos = load_demos(args.demos or DEMO_FILES["sac"], device, prop_dim=13)
    log(f"demos: {demos.n_ep} episodes, {demos.n_ok} successful, {len(demos.succ_idx)} BC frames, "
        f"images on the GPU {demos.replay.img.numel() / 2**30:.2f} GB")
    policy = PixelPolicy(prop_dim=13).to(device)
    hist = bc_train(policy, demos, steps=args.bc_steps, batch=args.batch, lr=args.bc_lr, seed=args.seed, log=log)
    meta = {"kind": "bc", "seed": args.seed, "track_ids": ids, "task": "queens_kiss", "best_step": hist["best_step"]}
    save_policy(policy, out / "policy.pt", **meta)
    (out / "bc_hist.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    bc_curve(hist, out / "bc_curve.png")
    pool = EvalPool(False, args.workers, not args.no_dr, ids, dr=env_dr(args))
    try:
        summary, rows = pool.evaluate(policy.cpu(), args.eval_episodes, args.eval_seed)
    finally:
        pool.close()
    (out / "bc_eval.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1), encoding="utf-8")
    (out / "hist.json").write_text(json.dumps({"steps": [0], "succ": [summary["success"]], "ret": [summary["ret"]],
                                               "phase1": [summary["phase1"]]}), encoding="utf-8")
    log(f"Vision-BC seed {args.seed}: success {summary['success']:.0%} | phase 1 {summary['phase1']:.0%} | "
        f"return {summary['ret']:.2f} ({args.eval_episodes} episodes) | failed {summary['failed_checks']}")


# ------------------------------------------------------------------------------------------ SAC
def run_sac(args, device, ids, out: Path, env=None, pool=None, extra_meta: dict | None = None, actor=None) -> None:
    """env, pool, actor: residual environment, evaluation pool and start policy of another task (rl/qk_goal_train.py)."""
    residual = args.mode == "residual"
    if residual:
        from qk_residual_env import ResidualQueensKissEnv
        env = env or ResidualQueensKissEnv(randomize=not args.no_dr, seed=args.seed, track_ids=ids, dr=env_dr(args))
        actor = actor or residual_policy(env.prop_dim, env.act_dim, sigma=args.sigma).to(device)
        demo_file = args.demos or DEMO_FILES["residual"]
        kind = "residual"
    else:
        from qk_env import QueensKissEnv
        env = QueensKissEnv(randomize=not args.no_dr, seed=args.seed, dr=env_dr(args))
        bc_path = args.bc or RUN_DIRS["bc"] / f"seed{args.seed}" / "policy.pt"
        actor = load_policy(bc_path, device).train()
        demo_file = args.demos or DEMO_FILES["sac"]
        kind = "sac"
        log(f"actor initialised from Vision-BC {bc_path}")
    demos = load_demos(demo_file, device, prop_dim=env.prop_dim)
    log(f"demos {demo_file}: {demos.n_ep} episodes ({demos.n_ok} successful), {len(demos.replay)} transitions")
    agent = VisionSAC(actor, device, critic_lr=args.critic_lr, actor_lr=args.actor_lr, init_alpha=args.init_alpha)
    if args.target_entropy is not None:
        agent.target_entropy = args.target_entropy
    horizon = env.horizon
    online = PixelReplay(args.steps + args.steps // (50 if args.scene != "default" else horizon) + 4 + horizon, env.img_shape, env.prop_dim, env.act_dim,
                         device)
    log(f"online replay on the GPU: {online.img.numel() / 2**30:.2f} GB for {online.capacity} frames")
    n_step, gamma, batch = args.n_step, args.gamma, args.batch

    def sample():
        """Symmetric batch (demo rows first) + (n_demo, clean demo actions, successful-demo mask)."""
        n_d = batch if len(online) < batch else int(round(batch * args.demo_ratio))
        *demo_part, idx = demos.replay.sample(n_d, n_step, gamma, return_idx=True)
        parts = [demo_part]
        if batch - n_d > 0:
            parts.append(online.sample(batch - n_d, n_step, gamma))
        img, prop, a, R, img2, prop2, disc = (torch.cat(x, 0) for x in zip(*parts))
        bc = (n_d, demos.clean[idx], demos.succ_mask[idx]) if agent.bc_weight > 0 else None
        return (random_shift(img, args.shift_pad), prop, a, R, random_shift(img2, args.shift_pad), prop2, disc), bc

    actor_release = args.actor_delay // args.utd     # environment step at which the actor starts to move
    if args.bc_reg > 0:
        log(f"collapse protection: BC regulariser {args.bc_reg} -> {args.bc_reg_end} over {args.bc_reg_steps} steps "
            f"after step {actor_release} | actor delay {args.actor_delay} | init alpha {args.init_alpha}")

    meta = {"kind": kind, "seed": args.seed, "track_ids": ids, "task": "queens_kiss", "scene": args.scene,
            **(extra_meta or {})}
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    pool = pool or EvalPool(residual, args.workers, not args.no_dr, ids, dr=env_dr(args))
    hist: dict = {k: [] for k in ("steps", "succ", "ret", "phase1", "train_succ", "c_loss", "alpha", "q", "minutes",
                                  "bc_weight", "bc_loss")}
    hist["discarded"] = 0
    t0 = time.time()

    def evaluate(step, stats):
        agent.actor.eval()
        summary, rows = pool.evaluate(agent.actor, args.eval_episodes, args.eval_seed)
        agent.actor.train()
        save_policy(agent.actor, out / "ckpt" / f"step_{step:06d}.pt", step=step, **meta)
        (out / "ckpt" / f"step_{step:06d}_eval.json").write_text(json.dumps({"summary": summary, "episodes": rows}),
                                                                    encoding="utf-8")
        tr = float(np.mean(recent)) if recent else 0.0
        for k, v in (("steps", step), ("succ", summary["success"]), ("ret", summary["ret"]),
                     ("phase1", summary["phase1"]), ("train_succ", tr), ("c_loss", stats.get("c_loss", float("nan"))),
                     ("alpha", stats.get("alpha", float(agent.log_alpha.detach().exp()))), ("q", stats.get("q", float("nan"))),
                     ("minutes", (time.time() - t0) / 60), ("bc_weight", agent.bc_weight),
                     ("bc_loss", stats.get("bc_loss", float("nan")))):
            hist[k].append(v)
        (out / "hist.json").write_text(json.dumps(hist), encoding="utf-8")
        bc_txt = f" | bc {agent.bc_weight:.2f} ({hist['bc_loss'][-1]:.4f})" if args.bc_reg > 0 else ""
        log(f"step {step:6d}/{args.steps} | eval success {summary['success']:4.0%} | phase 1 {summary['phase1']:4.0%} | "
            f"return {summary['ret']:6.2f} | exploration success {tr:4.0%} | critic {hist['c_loss'][-1]:.3f} | "
            f"alpha {hist['alpha'][-1]:.3f}{bc_txt} | dropped {hist['discarded']} | {(time.time() - t0) / 60:5.1f} min")

    recent: deque = deque(maxlen=20)
    stats: dict = {}
    agent.bc_weight = args.bc_reg
    try:
        for k in range(args.warmup):
            stats = agent.update(sample()[0], train_actor=False)
            if (k + 1) % 1000 == 0:
                log(f"  critic warm-up {k + 1}/{args.warmup} | critic loss {stats['c_loss']:.4f} | Q {stats['q']:.2f}")
        agent.actor_frozen_until = agent.n_updates + args.actor_delay
        evaluate(0, stats)

        o = env.reset()
        ep = {"img": [o["img"]], "prop": [o["prop"]], "act": [], "rew": []}
        nxt = args.eval_every
        for step in range(1, args.steps + 1):
            a = agent.act(o, explore=True)
            o, r, done, info = env.step(a)
            ep["img"].append(o["img"]); ep["prop"].append(o["prop"]); ep["act"].append(a); ep["rew"].append(r)
            if done:
                if info.get("physics_stable", True):
                    online.add_episode(ep["img"], ep["prop"], ep["act"], ep["rew"])
                    recent.append(float(info["success"]))
                else:
                    hist["discarded"] += 1
                    log(f"step {step}: dropped unstable episode (frame {info.get('frame')})")
                o = env.reset()
                ep = {"img": [o["img"]], "prop": [o["prop"]], "act": [], "rew": []}
            if args.bc_reg > 0:
                agent.bc_weight = bc_reg_weight(step, args.bc_reg, args.bc_reg_end, actor_release, args.bc_reg_steps)
            for _ in range(args.utd):
                b, bc = sample()
                stats = agent.update(b, train_actor=True, bc=bc)
            if step >= nxt:
                nxt += args.eval_every
                evaluate(step, stats)
    finally:
        pool.close()
    save_policy(agent.actor, out / "policy.pt", step=args.steps, **meta)
    best = int(np.argmax(hist["succ"]))
    log(f"done in {(time.time() - t0) / 60:.0f} min -> {out / 'policy.pt'} | best checkpoint step "
        f"{hist['steps'][best]} ({hist['succ'][best]:.0%})")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("bc", "sac", "residual"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100_000, help="environment steps at 10 Hz (SAC modes)")
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    parser.add_argument("--workers", type=int, default=16, help="evaluation worker processes")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--demo-ratio", type=float, default=0.5)
    parser.add_argument("--utd", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3_000, help="critic-only updates on the demos")
    parser.add_argument("--actor-delay", type=int, default=4_000, help="online critic-only updates (burn-in)")
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--init-alpha", type=float, default=0.1)
    parser.add_argument("--target-entropy", type=float, help="default -6 (exploration std about 0.09 per joint)")
    parser.add_argument("--shift-pad", type=int, default=4,
                        help="random image shift in the SAC updates, +- pixels (8 mm of board offset are only 1-3 px)")
    parser.add_argument("--sigma", type=float, default=0.2, help="initial residual exploration std")
    parser.add_argument("--bc-reg", type=float, default=0.0,
                        help="collapse protection: initial weight of the Q-normalised BC term (0 = off)")
    parser.add_argument("--bc-reg-end", type=float, default=0.0, help="BC weight after the decay")
    parser.add_argument("--bc-reg-steps", type=int, default=100_000,
                        help="environment steps of the linear decay, counted from the actor release")
    parser.add_argument("--bc", type=Path, help="Vision-BC policy to start SAC from")
    parser.add_argument("--bc-steps", type=int, default=20_000)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--demos", type=Path)
    parser.add_argument("--no-dr", action="store_true")
    parser.add_argument("--scene", choices=("default", "real", "real_sharp"), default="default",
                        help="real: measured colours, cameras and board pose, phase 1 only (residual)")
    parser.add_argument("--out-dir", type=Path)
    return parser


def check_args(parser: argparse.ArgumentParser, args) -> None:
    if min(args.steps, args.batch, args.utd, args.eval_every, args.eval_episodes, args.n_step) < 1:
        parser.error("positive steps, batch, utd, eval counts and n_step required")
    if min(args.bc_reg, args.bc_reg_end, args.bc_reg_steps, args.warmup, args.actor_delay) < 0:
        parser.error("--bc-reg, --bc-reg-end, --bc-reg-steps, --warmup and --actor-delay must be >= 0")

    if args.scene != "default" and args.mode != "residual":
        parser.error("--scene real* needs --mode residual")


def main():
    parser = make_parser()
    args = parser.parse_args()
    check_args(parser, args)
    set_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = (args.out_dir or RUN_DIRS[args.mode] / f"seed{args.seed}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1), encoding="utf-8")
    ids = track_ids(args.workers)
    log(f"Queens Kiss {args.mode} seed {args.seed} on {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) | tracks {ids} | -> {out}")
    if args.mode == "bc":
        run_bc(args, device, ids, out)
    else:
        run_sac(args, device, ids, out)


if __name__ == "__main__":
    main()
