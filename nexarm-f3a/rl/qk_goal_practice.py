"""Queens Kiss on free squares without a base track: reinforcement learning by practising.

The cloned policy (rl/qk_goal_train.py bc --no-track) has seen demos on 200 pairs of squares. Here it drives 1662 pairs
in the simulation. Nobody shows it how: the only feedback comes at the end, whether the King fell and the Queen stands on
his square, and how far she is from its centre. It learns from its best own tries (reward-weighted regression, also
known as self-imitation; the selection is that of the cross-entropy method).

One round:
  try      the workers drive --episodes episodes with the current network. It is misled a little on purpose (`mislead`),
           each part of the task by its own constant error, so it tries out other grasps, pushes and placements.
           Half of the tries go to pairs that failed the last time or have not been tried yet.
  keep     the --keep successful episodes of every pair with the smallest placement error, stored with the true squares
           and the true arm pose: this action was right here.
  learn    the network imitates the demos and its own successes. Their share grows with the number of solved pairs up
           to --share, and every solved pair counts the same.
           Arm pose and action are shifted against each other (qk_goal_train.shaken): it learns where to be at this
           moment, not to keep the error it was misled to. Without that 59 % of a deviation was left after the next
           step in a trial, a cloned policy leaves 3 %.

Checkpoints and their evaluation look like those of rl/qk_train.py; the step in the file name is the number of tries.

    python rl/qk_goal_practice.py --init outputs/rl/qk_goal_no_track_bc/seed0/policy.pt
    python rl/qk_goal_train.py best outputs/rl/qk_goal_no_track/seed0                 # prints the checkpoint
"""
import argparse
import json
import time
from bisect import insort
from collections import defaultdict
from pathlib import Path

import common  # noqa: F401
import numpy as np

from qk_goal_tracks import GOAL_TASK_FILE, split_pair
from qk_goal_train import demo_file, run_dir, shaken


# ------------------------------------------------------------------------------------------ trying (worker processes)
def mislead(rng, aim: float, arm: float, dim: int) -> np.ndarray:
    """(3, dim): what is added to the network's joint input while it grasps, pushes and places the Queen.

    aim: the goal squares are off by this many squares, arm: the arm believes its joints are off by this many degrees
    (standard deviations). The network answers with a smooth motion to a slightly different place.
    """
    task = json.loads(GOAL_TASK_FILE.read_text(encoding="utf-8"))
    half = (np.array(task["cmd_high"], dtype=float) - np.array(task["cmd_low"], dtype=float)) / 2.0
    off = np.zeros((3, dim), dtype=np.float32)
    off[:, -4:] = rng.normal(0.0, aim / 3.5, (3, 4))                # squares as in qk_goal_env.goal_features
    off[:, :5] = off[:, 6:11] = rng.normal(0.0, arm, (3, 5)) / half[:5]           # measured joints and command alike
    return off


def try_episode(task) -> dict:
    """One episode with exploration. Pictures and actions come back only after a success."""
    from qk_evaluate import _E, _policy_from_blob

    blob, seed, ep, pair, aim, arm, noise = task
    env, inner, policy = _E["env"], _E["env"].env, _policy_from_blob(blob)
    inner.rng, rng = np.random.default_rng([seed, ep]), np.random.default_rng([seed, ep, 1])
    env.next_pair = pair
    o, done, info = env.reset(), False, {}
    off, ends = mislead(rng, aim, arm, env.prop_dim), (env.plan.info["steps"]["carry"], env.plan.push[1])
    img, prop, act = [], [], []
    while not done:
        part = sum(inner.t >= end for end in ends)
        a = policy.act({"img": o["img"], "prop": o["prop"] + off[part]}, "cpu") + rng.normal(0.0, noise, 6)
        img.append(o["img"])
        prop.append(o["prop"])
        act.append(np.clip(a, -1.0, 1.0))
        o, _, done, info = env.step(act[-1])
    ok = bool(info["success"]) and bool(info["physics_stable"])
    frames = {"img": np.stack(img), "prop": np.stack(prop).astype(np.float32), "act": np.stack(act).astype(np.float32)}
    return {"pair": pair, "ok": ok, **({**frames, "error_mm": inner.checker.result()["queen_e5_error_mm"]} if ok else {})}


def choose(rng, pairs: list[str], last: dict, n: int) -> list[str]:
    """Half of the tries for pairs whose last try failed or that have not been tried, the others for any pair."""
    todo = [p for p in pairs if not last.get(p)]
    first = [str(p) for p in rng.permutation(todo)[: n // 2]] if todo else []
    return first + [str(p) for p in rng.choice(pairs, n - len(first), replace=len(pairs) < n)]


# ------------------------------------------------------------------------------------------ keeping and learning
class Successes:
    """The own successes of every pair with the smallest placement error, on the GPU."""

    def __init__(self, slots: int, steps: int, img_shape, prop_dim: int, keep: int, device):
        import torch

        self.keep, self.device, self.of = keep, device, defaultdict(list)        # pair -> [(error, slot)], best first
        self.img = torch.zeros((slots, steps, *img_shape), dtype=torch.uint8, device=device)
        self.prop = torch.zeros((slots, steps, prop_dim), device=device)
        self.act = torch.zeros((slots, steps, 6), device=device)
        self.n = torch.zeros(slots, device=device)
        self.used = 0

    def add(self, pair: str, error_mm: float, img, prop, act) -> None:
        import torch

        mine = self.of[pair]
        if len(mine) < self.keep:
            slot, self.used = self.used, self.used + 1
        elif error_mm < mine[-1][0]:
            slot = mine.pop()[1]
        else:
            return
        insort(mine, (error_mm, slot))
        n = min(len(act), self.act.shape[1])
        for store, new in ((self.img, img), (self.prop, prop), (self.act, act)):
            store[slot, :n] = torch.as_tensor(new[:n], device=self.device)
        self.n[slot] = n

    def sampler(self):
        """sample(m) -> img, prop, act of m random steps: first the pair, then one of its episodes, then the step."""
        import torch

        table = torch.zeros((len(self.of), self.keep), dtype=torch.long, device=self.device)
        for row, slots in zip(table, self.of.values()):
            row[:] = torch.as_tensor([slots[k % len(slots)][1] for k in range(self.keep)], device=self.device)

        def sample(m: int):
            rand = torch.rand((3, m), device=self.device)
            slot = table[(rand[0] * len(table)).long(), (rand[1] * self.keep).long()]
            step = (rand[2] * self.n[slot]).long()
            return self.img[slot, step], self.prop[slot, step], self.act[slot, step]

        return sample


def learn(policy, opt, demos, own: Successes, share: float, updates: int, batch: int) -> float:
    """Imitate successful demos and own successes (this share of every batch). Returns the mean loss."""
    import torch

    from qk_vision_models import random_shift

    sample, m, total = own.sampler() if own.of else None, round(share * batch) if own.of else 0, 0.0
    shake = shaken(own.device)
    policy.train()
    for _ in range(updates):
        j = demos.succ_idx[torch.randint(len(demos.succ_idx), (batch - m,), device=demos.succ_idx.device)]
        parts = [(demos.replay.img[j], demos.replay.prop[j], demos.clean[j])] + ([sample(m)] if m else [])
        img, prop, act = (torch.cat(x) for x in zip(*parts))
        prop, act = shake(prop, act)
        loss = ((torch.tanh(policy(random_shift(img), prop)[0]) - act) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.item()
    policy.eval()
    return total / max(updates, 1)


def main(argv=None) -> None:
    import torch

    import qk_train
    from qk_evaluate import EVAL_SEED, policy_blob
    from qk_goal_env import PAIR_SETS, GoalEvalPool, goal_board_mm, prop_dim
    from qk_vision_models import load_demos, load_policy, save_policy

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="cloned policy without a base track to go on from")
    parser.add_argument("--demos", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--hours", type=float, default=2.5, help="no new round after this time")
    parser.add_argument("--episodes", type=int, default=320, help="tries per round")
    parser.add_argument("--updates", type=int, default=3000, help="learning steps per round")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4, help="falls to a tenth by the last round or hour")
    parser.add_argument("--aim", type=float, default=0.15, help="exploration: error of the goal squares, in squares")
    parser.add_argument("--arm", type=float, default=0.4, help="exploration: error of the arm pose in degrees")
    parser.add_argument("--noise", type=float, default=0.03, help="exploration: noise of every step")
    parser.add_argument("--keep", type=int, default=3, help="own successes kept per pair")
    parser.add_argument("--share", type=float, default=0.75, help="of own successes in a batch, all pairs solved")
    parser.add_argument("--eval-every", type=int, default=2, help="rounds")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", nargs="+", help="default: the 1662 practice pairs")
    parser.add_argument("--scene", choices=("real", "real_sharp"), default="real_sharp")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    args.demos, args.actor_delay = args.demos or demo_file(False), -1       # `best` may also choose the cloned policy
    pairs = ["".join(split_pair(p)) for p in args.pairs or PAIR_SETS["practice"]]

    qk_train.set_seed(args.seed)
    torch.set_num_threads(2)
    device, rng = torch.device("cuda" if torch.cuda.is_available() else "cpu"), np.random.default_rng(args.seed)
    policy = load_policy(args.init, device)
    if policy.meta.get("kind") != "goal" or policy.meta.get("track", True) or policy.prop_dim != prop_dim(False):
        parser.error(f"{args.init}: not a policy without base track")
    out = run_dir(args, "qk_goal", False)
    meta = {"kind": "goal", "method": "practice", "track": False, "seed": args.seed, "scene": args.scene,
            "board_mm": list(goal_board_mm(args.scene))}
    policy.meta = {}
    demos = load_demos(args.demos, device, prop_dim=policy.prop_dim)
    steps = int(torch.bincount(demos.episode_of[demos.episode_of >= 0]).max()) - 1       # all pairs share one clock
    slots = min(args.keep * len(pairs), args.rounds * args.episodes)
    own = Successes(slots, steps, policy.img_shape, policy.prop_dim, args.keep, device)
    opt = torch.optim.Adam(policy.parameters(), args.lr)
    qk_train.log(f"practising on {len(pairs)} pairs without a base track, seed {args.seed} on {device}, start {args.init}, "
                 f"{demos.n_ok} successful demos, room for {slots} own successes "
                 f"({own.img.numel() / 2**30:.1f} GB) -> {out}")
    (out / "ckpt").mkdir(exist_ok=True)
    pool, hist, t0 = GoalEvalPool(args.workers, pairs, scene=args.scene, track=False), defaultdict(list), time.time()

    def evaluate(tries: int, **stats) -> None:
        summary, rows = pool.evaluate(policy, args.eval_episodes, EVAL_SEED)
        name = out / "ckpt" / f"step_{tries:06d}"
        save_policy(policy, name.with_suffix(".pt"), step=tries, **meta)
        name.with_name(name.name + "_eval.json").write_text(json.dumps({"summary": summary, "episodes": rows}),
                                                           encoding="utf-8")
        stats = {"tries": tries, "success": summary["success"], "error_mm": summary["queen_error_mm_median"],
                 "solved": len(own.of), **stats, "minutes": (time.time() - t0) / 60}
        for k, v in stats.items():
            hist[k].append(v)
        (out / "hist.json").write_text(json.dumps(hist), encoding="utf-8")
        qk_train.log(f"tries {tries:6d} | eval success {summary['success']:4.0%}, Queen off by "
                     f"{stats['error_mm']:4.1f} mm | tries successful {stats.get('hits', 0):4.0%} | solved pairs "
                     f"{len(own.of)}/{len(pairs)} | loss {stats.get('loss', 0):.4f} | {stats['minutes']:.1f} min")

    try:
        evaluate(0)
        k, progress, last = 0, 0.0, {}
        while progress < 1.0:
            k, blob, first = k + 1, policy_blob(policy), k * args.episodes
            tasks = [(blob, 10_000 + args.seed, first + i, pair, args.aim, args.arm, args.noise)
                     for i, pair in enumerate(choose(rng, pairs, last, args.episodes))]
            hits = 0
            for e in pool.pool.imap_unordered(try_episode, tasks):
                last[e["pair"]] = e["ok"]
                if e["ok"]:
                    hits += 1
                    own.add(e["pair"], e["error_mm"], e["img"], e["prop"], e["act"])
            progress = max(k / args.rounds, (time.time() - t0) / 3600 / args.hours)
            opt.param_groups[0]["lr"] = args.lr * max(1.0 - 0.9 * progress, 0.1)
            loss = learn(policy, opt, demos, own, args.share * len(own.of) / len(pairs), args.updates, args.batch)
            if k % args.eval_every == 0 or progress >= 1.0:
                evaluate(k * args.episodes, hits=hits / args.episodes, loss=loss)
    finally:
        pool.close()
    save_policy(policy, out / "policy.pt", step=k * args.episodes, **meta)
    qk_train.log(f"done in {(time.time() - t0) / 60:.0f} min -> {out / 'policy.pt'}")


if __name__ == "__main__":
    main()
