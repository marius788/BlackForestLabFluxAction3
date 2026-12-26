"""Demos and residual SAC with BC anchor for Queens Kiss on free squares (GoalQueensKissEnv).

Network, SAC and options are those of rl/qk_train.py; only the environment, the demos and the evaluation change.
Checkpoints are written every --eval-every (5000) steps, so a crash costs at most the last 5000.

    MUJOCO_GL=egl python rl/qk_goal_train.py collect --n-success 240 --workers 8
    MUJOCO_GL=egl python rl/qk_goal_train.py train --seed 0 --steps 100000 --workers 8
    python rl/qk_goal_train.py bc --seed 0            # the same network trained only on the demos: what does the RL add?

Without the computed base track (--no-track) the network has to find the way to every pair of squares itself:
    ... collect --no-track --n-success 600            # 200 pairs, three demos each
    ... bc --no-track --steps 40000                   # policy before the reinforcement learning
    ... train --no-track --init outputs/rl/qk_goal_no_track_bc/seed0/policy.pt --steps 300000
The reinforcement learning goes on from the cloned policy and practises on 1662 pairs, most of them without a demo.

Evaluation during the training uses the training pairs, and only they choose the checkpoint. The test pairs come last:
    python rl/qk_goal_train.py best outputs/rl/qk_goal/seed0                          # prints the checkpoint
    python rl/qk_goal_env.py eval --policy <checkpoint> --what track expert --pairs test --episodes 200
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import common
import numpy as np

from qk_goal_tracks import GOAL_TASK_FILE, split_pair

OUT = common.OUT_DIR
# Collapse protection of the runs on the real scene (rl/slurm/qk_real_scene_submit.sh)
ANCHOR = {"bc_reg": 1.0, "bc_reg_end": 0.5, "bc_reg_steps": 100_000, "actor_delay": 20_000, "init_alpha": 0.01}


# Exploration without the base track: errors add up from step to step. With 0.05 a cloned policy still succeeded in
# 14 of 25 episodes, with 0.10 in 8 (20 without noise). The learner has to keep it there: with the usual entropy target
# (-6) and alpha (0.01) it raised the noise to 0.12 in 6000 steps, and only 2 of 20 exploration episodes succeeded.
FREE_SIGMA = 0.05
FREE_ANCHOR = {**ANCHOR, "init_alpha": 0.002,
               "target_entropy": round(6 * (0.5 * math.log(2 * math.pi * math.e) + math.log(FREE_SIGMA)), 2)}


def demo_file(track: bool) -> Path:
    return OUT / f"qk_goal{'' if track else '_no_track'}_demos.npz"


def shaken(device, sizes=(0.03, 0.1, 0.3)):
    """Batch augmentation for cloning without a base track: the arm stands a little beside the demo and has to return.

    Measured joints and command are shifted alike, by a random share (sizes) of one full step per joint, and the
    action makes up for it. The demos themselves hardly show how to come back.
    """
    import torch

    task = json.loads(GOAL_TASK_FILE.read_text(encoding="utf-8"))
    low, high, full = (np.array(task[k], dtype=float) for k in ("cmd_low", "cmd_high", "max_delta"))
    to_input = torch.as_tensor(full / ((high - low) / 2.0), dtype=torch.float32, device=device)
    sizes = torch.tensor(sizes, device=device)

    def augment(prop, action):
        off = torch.randn_like(action) * sizes[torch.randint(len(sizes), (len(prop), 1), device=device)]
        shift = off * to_input
        return torch.cat([prop[:, :6] + shift, prop[:, 6:12] + shift, prop[:, 12:]], 1), (action - off).clamp(-1.0, 1.0)

    return augment


# ------------------------------------------------------------------------------------------ demos
def _init_collect(pairs, scene: str, track: bool, noise: float, seed: int) -> None:
    import torch

    import qk_collect_demos
    from qk_goal_env import GoalExpert, GoalQueensKissEnv

    torch.set_num_threads(1)
    env = GoalQueensKissEnv(pairs, scene, track)
    in_turn = None if track else lambda ep: {"pair": pairs[ep % len(pairs)]}     # few demos per pair: leave none out
    qk_collect_demos._W.update(kind="residual", env=env, inner=env.env, expert=GoalExpert(env), noise=noise,
                               base_seed=seed, reset=in_turn)


def collect(argv: list[str]) -> None:
    import qk_collect_demos
    from qk_goal_env import PAIR_SETS

    parser = argparse.ArgumentParser(description="Demos of the scripted expert that knows the true positions")
    parser.add_argument("--n-success", type=int, default=240, help="successful episodes over all pairs")
    parser.add_argument("--max-episodes", type=int, default=600)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--noise", type=float, default=0.05, help="DART noise on the executed action")
    parser.add_argument("--seed", type=int, default=1000, help="episode RNG = [seed, episode]")
    parser.add_argument("--scene", choices=("real", "real_sharp"), default="real_sharp")
    parser.add_argument("--pairs", nargs="+", help="default: the 8 training pairs, without the track 200 pairs")
    parser.add_argument("--no-track", action="store_true", help="actions are plain command steps, common clock")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    track = not args.no_track
    pairs = ["".join(split_pair(p)) for p in args.pairs or PAIR_SETS["train" if track else "demo"]]
    out = args.out or demo_file(track)
    summary = qk_collect_demos.collect(
        "residual", args.n_success, args.max_episodes, args.workers, args.noise, args.seed, True, out,
        list(range(len(pairs))), args.scene, _init_collect, (pairs, args.scene, track, args.noise, args.seed))
    with np.load(out) as z:
        which, ok = z["track"], z["ok"]
    summary.pop("king_dist_e5_mm_median")               # means the square e5
    summary.update(pairs={p: f"{int(ok[which == i].sum())}/{int((which == i).sum())}" for i, p in enumerate(pairs)},
                   base_track=track)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if len(pairs) <= 20:
        print(f"  successful per pair: {summary['pairs']}", flush=True)
    else:
        good = [int(v.split("/")[0]) for v in summary["pairs"].values()]
        print(f"  {len(pairs)} pairs, {min(good)} to {max(good)} successful demos each", flush=True)


# ------------------------------------------------------------------------------------------ training
def run_dir(args, name: str, track: bool) -> Path:
    out = (args.out_dir or OUT / (name if track else f"{name}_no_track") / f"seed{args.seed}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1), encoding="utf-8")
    return out


def clone(argv: list[str]) -> None:
    """Behaviour cloning of the demo residuals."""
    import torch

    import qk_train
    from qk_goal_env import goal_board_mm, prop_dim
    from qk_vision_models import bc_train, load_demos, residual_policy, save_policy

    parser = argparse.ArgumentParser(description="Behaviour cloning on the demos, base track as in the training")
    parser.add_argument("--demos", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--scene", choices=("real", "real_sharp"), default="real_sharp", help="scene of the demos")
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    track = not args.no_track
    args.demos = args.demos or demo_file(track)
    out = run_dir(args, "qk_goal_bc", track)
    qk_train.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    demos = load_demos(args.demos, device)
    policy = residual_policy(demos.replay.prop.shape[1], **({} if track else {"sigma": FREE_SIGMA})).to(device)
    if policy.prop_dim != prop_dim(track):
        parser.error(f"{args.demos}: not collected by this script{'' if track else ' with --no-track'}")
    qk_train.log(f"behaviour cloning on {demos.n_ok} successful episodes ({device}) -> {out}")
    hist = bc_train(policy, demos, steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed, log=qk_train.log,
                    augment=None if track else shaken(device))
    save_policy(policy, out / "policy.pt", kind="goal", method="bc", track=track, seed=args.seed, scene=args.scene,
                board_mm=list(goal_board_mm(args.scene)), step=hist["best_step"])
    (out / "bc_hist.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")


def train(argv: list[str]) -> None:
    import torch

    import qk_train
    from qk_goal_env import PAIR_SETS, GoalEvalPool, GoalQueensKissEnv
    from qk_vision_models import load_policy

    parser = qk_train.make_parser()
    parser.description = "Residual SAC with BC anchor on the computed track, or without it (--no-track)"
    parser.add_argument("--pairs", nargs="+", help="default: the 8 training pairs, without the track 1662 pairs")
    parser.add_argument("--no-track", action="store_true", help="the network drives alone, from the policy --init on")
    parser.add_argument("--init", type=Path, help="cloned policy (command bc) to go on from")
    parser.set_defaults(mode="residual", scene="real_sharp", **(FREE_ANCHOR if "--no-track" in argv else ANCHOR))
    for action in parser._actions:                      # --mode is fixed here
        action.required = False
    args = parser.parse_args(argv)
    qk_train.check_args(parser, args)
    if args.mode != "residual":
        parser.error("only --mode residual")
    track = not args.no_track
    if args.no_track and not args.init:
        parser.error("--no-track needs --init: an untrained network would never reach the Queen")
    pairs = ["".join(split_pair(p)) for p in args.pairs or PAIR_SETS["train" if track else "practice"]]
    args.demos = args.demos or demo_file(track)

    qk_train.set_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = run_dir(args, "qk_goal", track)
    names = " ".join(pairs) if len(pairs) <= 20 else str(len(pairs))
    qk_train.log(f"Queens Kiss on free squares, seed {args.seed} on {device} | base track {track} | "
                 f"start {args.init or 'untrained'} | pairs {names} | -> {out}")
    env = GoalQueensKissEnv(pairs, args.scene, track, randomize=not args.no_dr, seed=args.seed)
    actor = None
    if args.init:
        actor = load_policy(args.init, device).train()
        if actor.meta.get("kind") != "goal" or actor.meta.get("track", True) != track or actor.prop_dim != env.prop_dim:
            parser.error(f"{args.init}: not a policy {'with' if track else 'without'} base track of this script")
        actor.meta = {}
    pool = GoalEvalPool(args.workers, pairs, scene=args.scene, track=track, randomize=not args.no_dr)
    qk_train.run_sac(args, device, None, out, env, pool,
                     {"kind": "goal", "method": "sac", "track": track, "pairs": pairs, "board_mm": list(env.board_mm)},
                     actor=actor)


def best_checkpoint(run: Path) -> Path:
    """Smallest placement error among the checkpoints with (almost) the highest success on the training pairs.

    One evaluation has only 50 episodes, so both numbers are averaged over three neighbours, and one episode more or
    less does not count as better. Until the actor starts to learn the network is untrained and only the track drives.
    """
    delay = int(json.loads((Path(run) / "args.json").read_text(encoding="utf-8"))["actor_delay"])
    files, rows = [], []
    for file in sorted((Path(run) / "ckpt").glob("step_*_eval.json")):
        if int(file.name.split("_")[1]) > delay:
            summary = json.loads(file.read_text(encoding="utf-8"))["summary"]
            files.append(file.with_name(file.name.replace("_eval.json", ".pt")))
            rows.append((summary["success"], summary["queen_error_mm_median"], 1.0 / summary["episodes"]))
    if not files:
        raise SystemExit(f"{run}: no trained checkpoint")
    success, error = (np.convolve(np.pad(column, 1, mode="edge"), np.ones(3) / 3, mode="valid")
                      for column in np.array(rows).T[:2])
    good = np.flatnonzero(success >= success.max() - rows[0][2] - 1e-9)
    return files[good[np.argmin(error[good])]]


if __name__ == "__main__":
    commands = {"collect": collect, "train": train, "bc": clone,
                "best": lambda argv: print(best_checkpoint(Path(argv[0])).as_posix())}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](sys.argv[2:])
