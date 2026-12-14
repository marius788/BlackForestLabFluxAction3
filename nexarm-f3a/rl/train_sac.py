"""RL fine-tuning with SAC and demonstration replay (course recipe, Lab 12).

Two modes:
  residual (default): ResidualPawnEnv. The base controller (closest real demo) moves the arm,
      SAC learns a bounded correction on top. The actor starts as "no correction"; the demo
      buffer is rl/collect_demos.py's output.
  bc: PawnMoveEnv, the actor starts from a BC policy (--bc) and outputs the full step;
      the demo buffer is make_demos.py's output.

Both:
* 3000 critic-only updates on the demonstrations before the actor may change (as the course
  notebook does; lab12_util.train_offpolicy itself has no warm-up).
* common.load_demo_cache validates the cache before any update.
* Critic burn-in: the actor stays fixed for the first --actor-delay online updates, so it is not
  pushed around by a critic that has only seen demonstrations (measured: without it the
  residual actor fell from 60 % to 13 % within 600 steps before recovering).
* Lab 12 mixed replay and n-step returns. Stage each episode locally so numerical
  failures can be discarded before sampling. Evaluate on a separate environment.
* The actor is saved at each evaluation point for independent evaluation with rl/evaluate.py.

Usage (in nexarm-f3a/):
    uv run --project plugin --with mujoco python rl/train_sac.py --seed 0
    uv run --project plugin --with mujoco python rl/train_sac.py --mode bc --bc outputs/rl/bc/seed0/policy.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import deque
from pathlib import Path

import common
import numpy as np
import torch
from agents import SACAgent, load_policy, residual_policy, save_policy
from replay import fold_episode


def mixed_batch(demo, online, batch, ratio):
    """Lab 12 sampling schedule, using only complete, physically valid episodes."""
    if len(online) < batch:
        return demo.sample(batch, device="cpu")
    n_demo = int(batch * ratio)
    parts = demo.sample(n_demo), online.sample(batch - n_demo)
    return tuple(torch.from_numpy(np.concatenate(pair)) for pair in zip(*parts, strict=True))


def train(course, env, eval_env, agent, demo, args, checkpoint):
    online = course.NStepReplayBuffer(max(args.steps, 1000), env.obs_dim, env.act_dim)
    recent = deque(maxlen=20)
    history = {key: [] for key in ("steps", "ret", "succ", "lift", "train_succ", "discarded")}
    state, episode, discarded = env.reset(), [], 0
    for step in range(1, args.steps + 1):
        action = agent.act(state, explore=True)
        nxt, reward, done, info = env.step(action)
        episode.append((state, action, reward, nxt, done))
        state = nxt
        if done:
            folded = fold_episode(course, episode, info)
            if folded:
                for tr in folded:
                    online.add(*tr)
                recent.append(float(info["success"]))
            else:
                discarded += 1
                print(f"step {step}: dropped unstable episode ({info['move']}, frame {info['frame']})", flush=True)
            state, episode = env.reset(), []

        for _ in range(args.utd):
            agent.update(mixed_batch(demo, online, args.batch, args.demo_ratio))

        if step % args.eval_every == 0 or step == args.steps:
            # Keep the training RNG and its partial trajectory intact across evaluations.
            inner = getattr(eval_env, "env", eval_env)
            results = []
            for i in range(args.eval_episodes):
                inner.rng = np.random.default_rng([3000, i])
                results.append(course.evaluate(eval_env, agent.act_eval, 1))
            ret, succ, lift = np.mean(results, axis=0).tolist()
            tr_rate = float(np.mean(recent)) if recent else 0.0
            values = (step, ret, succ, lift, tr_rate, discarded)
            for column, value in zip(history.values(), values, strict=True):
                column.append(value)
            checkpoint(step)
            print(f"step {step:6d}/{args.steps} | eval success {succ:4.0%} | return {ret:6.2f} | "
                  f"exploration success {tr_rate:4.0%} | discarded {discarded}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("residual", "bc"), default="residual")
    parser.add_argument("--bc", type=Path, help="BC policy to start from (mode bc)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50_000, help="environment steps (10 Hz)")
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=10,
                        help="quick evaluation during training; the reported curve uses rl/evaluate.py")
    parser.add_argument("--utd", type=int, default=1, help="updates per environment step (course: 1-2)")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--demo-ratio", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=3_000, help="critic-only updates on the demos")
    parser.add_argument("--actor-delay", type=int, default=5_000,
                        help="critic burn-in: further critic-only updates on online data (Silver et al. 2018)")
    parser.add_argument("--sigma", type=float, default=0.2, help="initial exploration std (mode residual)")
    parser.add_argument("--no-dr", action="store_true", help="train without domain randomization (ablation)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--demos", type=Path, help="demo buffer (default depends on the mode)")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.utd, args.eval_every, args.eval_episodes) < 1 or not 0 <= args.demo_ratio <= 1:
        parser.error("positive steps, batch, utd and eval counts required, demo ratio must be in [0, 1]")
    if args.actor_delay < 0 or args.warmup < 0 or args.sigma <= 0:
        parser.error("nonnegative actor delay and warmup, and positive exploration sigma required")

    course = common.load_course()
    course.set_seed(args.seed)
    torch.set_num_threads(args.threads)
    name = f"{args.mode}_seed{args.seed}" + ("_nodr" if args.no_dr else "")
    out = (args.out_dir or common.OUT_DIR / "sac_v2" / name).resolve()

    if args.mode == "residual":
        from collect_demos import NODR_DEMO_FILE, RESIDUAL_DEMO_FILE
        from residual_env import ResidualPawnEnv
        env = ResidualPawnEnv(randomize=not args.no_dr, seed=args.seed)
        actor = residual_policy(env.actor_dim, env.act_dim, sigma=args.sigma)
        demos = args.demos or (NODR_DEMO_FILE if args.no_dr else RESIDUAL_DEMO_FILE)
    else:
        from pawn_env import PawnMoveEnv
        if args.bc is None:
            parser.error("--mode bc needs --bc")
        env = PawnMoveEnv(randomize=not args.no_dr, seed=args.seed)
        actor = load_policy(args.bc)
        demos = args.demos or common.DEMO_FILE
    demo = course.NStepReplayBuffer(300_000, env.obs_dim, env.act_dim)
    common.load_demo_cache(env, demo, cache=demos)
    eval_env = type(env)(randomize=not args.no_dr, seed=3000)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    if demos.resolve() != out / "demos.npz":
        shutil.copyfile(demos, out / "demos.npz")
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1),
                                   encoding="utf-8")
    agent = SACAgent(env.obs_dim, env.act_dim, actor)
    kind = "residual" if args.mode == "residual" else "sac"

    t0 = time.time()
    info = {"c_loss": float("nan")}
    for _ in range(args.warmup):
        info = agent.update(demo.sample(args.batch, device="cpu"), train_actor=False)
    print(f"critic warm-up: {args.warmup} updates, critic loss {info['c_loss']:.4f}, "
          f"{time.time() - t0:.0f} s", flush=True)
    agent.actor_frozen_until = agent.n_updates + args.actor_delay

    meta = {"kind": kind, "seed": args.seed, "replay_version": common.REPLAY_VERSION}

    def checkpoint(step):
        save_policy(agent.actor, out / "ckpt" / f"step_{step:06d}.pt", step=step, **meta)

    checkpoint(0)
    hist = train(course, env, eval_env, agent, demo, args, checkpoint)
    (out / "hist.json").write_text(json.dumps(hist), encoding="utf-8")
    save_policy(agent.actor, out / "policy.pt", step=args.steps, **meta)
    print(f"done in {(time.time() - t0) / 60:.0f} min -> {out / 'policy.pt'}", flush=True)


if __name__ == "__main__":
    main()
