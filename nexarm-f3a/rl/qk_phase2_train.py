"""Train and evaluate "model 2" of the split Queens Kiss pipeline (phase 2, rl/qk_phase2_env.py).

State-based residual SAC on the scripted pick-and-toss that is planned from the *measured* King pose.

    python rl/qk_phase2_train.py train --seed 0 --steps 300000
    python rl/qk_phase2_train.py eval --policy outputs/rl/qk_p2_residual/seed0/policy.pt
    python rl/qk_phase2_train.py eval --base-only         # the scripted base alone = "before RL"
    python rl/qk_phase2_train.py train --grip-delay-range 0,6 --out-dir outputs/rl/qk_p2_griprand/seed0
    python rl/qk_phase2_train.py eval --policy ... --grip-delay-frames 6    # -> ..._sweep200_grip6.json

Nothing is overwritten: train refuses an --out-dir that already holds files, eval an --out that exists
(--overwrite to force). Sweep files carry the gripper delay in their name unless it is 0.

Recipe (rl/train_sac.py and rl/qk_train.py: Lab 12 + RLPD details, asymmetric actor-critic):
* demos: the base with DART noise (--demo-noise) on the executed step, stored as the residual that
  reproduces it (Phase2Env.residual_for); collected in the worker pool at the start of every run;
* replay without done flags (episodes end only by the time limit), n-step 3, gamma 0.99,
  symmetric batches (half demos, half online data);
* --warmup critic-only updates on the demos, then --actor-delay online critic-only updates;
* the actor starts at "no correction" (agents.residual_policy), so the step-0 evaluation is the base;
* --res-reg: Q-normalised pull of the residual towards 0, because the base alone already succeeds in
  most episodes (make_agent);
* every --eval-every steps: fixed scenarios [eval_seed, k] in the worker pool, checkpoint ckpt/;
* at the end (subcommand eval, called by rl/slurm/qk_phase2.sbatch): fresh scenarios (eval seed 9100)
  at fixed measurement-error levels (--sweep), for the policy and for the base alone.

Phase-2 metrics per episode: success (all QueensKissChecker checks), King picked up (> 5 cm), King in box,
King in box given picked up. Phase 1 is replayed until it passes (up to 5 tries), see Phase2Env.reset.
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import time
from collections import deque
from pathlib import Path

import common
import numpy as np
import torch

OUT = common.OUT_DIR
RUN_DIR = OUT / "qk_p2_residual"
BASE_DIR = OUT / "qk_p2_base"
EVAL_SEED = 7100            # training-time evaluation (checkpoint curves)
FRESH_SEED = 9100           # final sweep, never used for checkpoint selection
# (mm per axis, degrees). Measured OpenCV error on 30 real toss episodes (tools/qk_king_measure.py, 2026-12-18):
# across the King axis median 3-4 mm, along it 7-8 mm, long-axis angle median 21-35 deg -> "5,25" is realistic.
SWEEP = ((0.0, 0.0), (5.0, 10.0), (5.0, 25.0), (10.0, 35.0))


def log(msg: str) -> None:
    print(msg, flush=True)


# ============================================================================ replay
class StateReplay:
    """Episodes stored whole (T+1 observations for T steps); n-step returns at sample time, no done flag
    (time limit = truncation, Pardo et al. 2018), as qk_vision_models.PixelReplay without images."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device):
        self.device = device
        self.capacity = int(capacity)
        self.obs = torch.zeros((self.capacity, obs_dim), device=device)
        self.act = torch.zeros((self.capacity, act_dim), device=device)
        self.rew = torch.zeros(self.capacity, device=device)
        self.remain = torch.zeros(self.capacity, dtype=torch.long, device=device)
        self.ok = torch.zeros(self.capacity, dtype=torch.long, device=device)
        self.n = self.m = 0

    def __len__(self) -> int:
        return self.m

    def add_episode(self, obs, acts, rews) -> None:
        T = len(acts)
        assert len(obs) == T + 1 and len(rews) == T, "inconsistent episode"
        assert self.n + T + 1 <= self.capacity, "replay buffer is full"
        s = slice(self.n, self.n + T + 1)
        self.obs[s] = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        self.act[self.n:self.n + T] = torch.as_tensor(np.asarray(acts, dtype=np.float32), device=self.device)
        self.rew[self.n:self.n + T] = torch.as_tensor(np.asarray(rews, dtype=np.float32), device=self.device)
        self.remain[s] = torch.arange(T, -1, -1, device=self.device)
        self.ok[self.m:self.m + T] = torch.arange(self.n, self.n + T, device=self.device)
        self.n += T + 1
        self.m += T

    def sample(self, batch: int, n_step: int = 3, gamma: float = 0.99):
        """-> (s, a, R, s2, disc, d) as rl/agents.SACAgent.update expects; d = 0 (no terminal states)."""
        i = self.ok[torch.randint(0, self.m, (batch,), device=self.device)]
        left = self.remain[i]
        R = torch.zeros(batch, device=self.device)
        disc = torch.ones(batch, device=self.device)
        for j in range(n_step):
            m = (left > j).float()
            R = R + disc * self.rew[(i + j).clamp(max=self.n - 1)] * m
            disc = disc * (1.0 - m + m * gamma)
        nxt = i + left.clamp(max=n_step)
        return (self.obs[i], self.act[i], R[:, None], self.obs[nxt], disc[:, None],
                torch.zeros((batch, 1), device=self.device))


def mixed_batch(demo: StateReplay, online: StateReplay, batch: int, ratio: float, n_step: int, gamma: float):
    n_d = batch if len(online) < batch else int(round(batch * ratio))
    parts = [demo.sample(n_d, n_step, gamma)]
    if batch - n_d > 0:
        parts.append(online.sample(batch - n_d, n_step, gamma))
    return tuple(torch.cat(x, 0) for x in zip(*parts))


# ============================================================================ agent
def make_agent(obs_dim: int, act_dim: int, actor, res_reg: float = 0.0, **kwargs):
    """rl/agents.SACAgent, optionally with a pull of the residual towards zero (= the scripted base).

    The base alone already succeeds in most episodes, so an unguarded actor can only lose at first
    (local mini run: 100 % -> 0 % right after an early actor release). res_reg W adds
        W * max(1, mean|Q|) * mean_b sum_j tanh(mu)_j^2
    to the actor loss on every batch, the Q-normalised form of the BC anchor in qk_vision_models.VisionSAC
    (anchor 0.5 kept Vision-SAC from collapsing, Queens_Kiss_Training_V2.md); here the anchor action is 0.
    """
    import torch.nn.functional as F
    from agents import SACAgent

    class ResidualSAC(SACAgent):
        res_reg: float = 0.0

        def update(self, batch, train_actor=True):
            if self.res_reg <= 0:
                return super().update(batch, train_actor)
            s, a, R, s2, disc, d = (x.to(self.device).float() for x in batch)
            self.n_updates += 1
            train_actor = train_actor and self.n_updates > self.actor_frozen_until
            alpha = self.log_alpha.exp().detach()
            with torch.no_grad():
                a2, logp2 = self.sample(s2)
                q_next = torch.min(self._q(self.q1_t, s2, a2), self._q(self.q2_t, s2, a2)) - alpha * logp2
                y = R + disc * (1 - d) * q_next
            c_loss = F.mse_loss(self._q(self.q1, s, a), y) + F.mse_loss(self._q(self.q2, s, a), y)
            self.c_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            self.c_opt.step()
            with torch.no_grad():
                for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1 - self.tau).add_(self.tau * p)
            if not train_actor:
                return {"c_loss": c_loss.item()}
            mu, log_std = self.actor(s[..., :self.actor_dim])
            dist = torch.distributions.Normal(mu, log_std.exp())
            u = dist.rsample()
            a_pi = torch.tanh(u)
            logp = dist.log_prob(u).sum(-1, keepdim=True)
            logp = logp - (2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1, keepdim=True)
            q_pi = torch.min(self._q(self.q1, s, a_pi), self._q(self.q2, s, a_pi))
            reg = (torch.tanh(mu) ** 2).sum(-1).mean()
            a_loss = (alpha * logp - q_pi).mean() + self.res_reg * q_pi.abs().mean().detach().clamp(min=1.0) * reg
            self.a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            self.a_opt.step()
            al_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
            self.al_opt.zero_grad(set_to_none=True)
            al_loss.backward()
            self.al_opt.step()
            return {"c_loss": c_loss.item(), "a_loss": a_loss.item(), "alpha": self.log_alpha.exp().item(),
                    "res_reg": reg.item()}

    agent = ResidualSAC(obs_dim, act_dim, actor, **kwargs)
    agent.res_reg = float(res_reg)
    return agent


# ============================================================================ worker pool
_W: dict = {}


def _init_worker(ids, res_scale, noise_max, env_kw) -> None:
    torch.set_num_threads(1)
    from qk_phase2_env import KingMeasurementNoise, Phase2Env

    _W["noise_cls"] = KingMeasurementNoise
    _W["noise_max"] = noise_max
    _W["env"] = Phase2Env(randomize=True, track_ids=ids, res_scale=res_scale,
                          noise=KingMeasurementNoise(pos_sigma_max=noise_max[0], angle_sigma_max=noise_max[1]),
                          **env_kw)
    _W["policy"], _W["policy_key"] = None, None


def _policy(blob: bytes | None, key):
    if blob is None:
        return None
    if _W["policy_key"] != key:
        from agents import load_policy
        _W["policy"] = load_policy(io.BytesIO(blob))
        _W["policy_key"] = key
    return _W["policy"]


def _set_noise(level) -> None:
    cls = _W["noise_cls"]
    if level is None:
        _W["env"].noise = cls(pos_sigma_max=_W["noise_max"][0], angle_sigma_max=_W["noise_max"][1])
    else:
        _W["env"].noise = cls.fixed(level[0] / 1000.0, level[1])


def _summary_row(env, info, ret, steps) -> dict:
    c = env.checker.checks() if info.get("physics_stable", True) else {}
    return {
        "success": bool(info.get("success", False)), "lifted": bool(info.get("king_lifted", False)),
        "in_box": bool(c.get("king_in_box", False)), "phase1_handover": bool(info.get("phase1_at_handover")),
        "phase1_tries": int(info.get("phase1_tries", 1)), "stable": bool(info.get("physics_stable", True)),
        "failed": info.get("failed_checks", ""), "abort": info.get("abort", ""), "ret": float(ret),
        "steps": int(steps), "measure_error_mm": float(info.get("measure_error_mm", float("nan"))),
        "toss_used": info.get("toss_used"), "grip_delay_frames": int(info.get("grip_delay_frames", 0)),
    }


def run_episode(task: dict) -> dict:
    """task: kind 'demo' (base + DART noise) or 'eval' (policy or base, deterministic)."""
    env = _W["env"]
    env.env.rng = np.random.default_rng([task["seed"], task["k"]])
    _set_noise(task.get("level"))
    o = env.reset()
    pol = _policy(task.get("policy"), task.get("key"))
    demo = task["kind"] == "demo"
    obs, acts, rews = [o], [], []
    done, info, ret = False, {}, 0.0
    while not done:
        if demo:
            step = np.clip(env.base_step + env.rng.normal(0.0, task["noise"], 6), -1.0, 1.0)
            r = env.residual_for(step)
        elif pol is not None:
            r = pol.act(o[:env.actor_dim])
        else:
            r = np.zeros(6)
        o, rew, done, info = env.step(r)
        ret += rew
        if demo:
            obs.append(o); acts.append(r); rews.append(rew)
    row = {"k": task["k"], **_summary_row(env, info, ret, len(rews) if demo else env.t - env.t0)}
    if demo:
        row.update(obs=np.stack(obs).astype(np.float32), act=np.stack(acts).astype(np.float32),
                   rew=np.asarray(rews, dtype=np.float32))
    return row


class Pool:
    def __init__(self, workers: int, ids, res_scale, noise_max, env_kw: dict | None = None):
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                                 initargs=(ids, tuple(res_scale), tuple(noise_max), dict(env_kw or {})))

    def map(self, tasks):
        return sorted(self.pool.imap_unordered(run_episode, tasks), key=lambda r: r["k"])

    def evaluate(self, policy, episodes: int, seed: int, level=None, key=None) -> tuple[dict, list[dict]]:
        blob = None
        if policy is not None:
            buf = io.BytesIO()
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        "obs_dim": policy.obs_dim, "act_dim": policy.act_dim, "hidden": policy.hidden,
                        "meta": {}}, buf)
            blob = buf.getvalue()
        key = key if key is not None else time.time_ns()
        rows = self.map([{"kind": "eval", "k": k, "seed": seed, "level": level, "policy": blob, "key": key}
                         for k in range(episodes)])
        return summarize(rows), rows

    def close(self):
        self.pool.terminate()
        self.pool.join()


def summarize(rows: list[dict]) -> dict:
    n = max(len(rows), 1)
    lifted = [r for r in rows if r["lifted"]]
    err = [r["measure_error_mm"] for r in rows if np.isfinite(r["measure_error_mm"])]
    fails: dict = {}
    for r in rows:
        for chk in (r["failed"] or "").split():
            fails[chk] = fails.get(chk, 0) + 1
    return {
        "episodes": len(rows), "success": sum(r["success"] for r in rows) / n,
        "lifted": len(lifted) / n, "in_box": sum(r["in_box"] for r in rows) / n,
        "in_box_given_lifted": (sum(r["in_box"] for r in lifted) / len(lifted)) if lifted else 0.0,
        "phase1_handover": sum(r["phase1_handover"] for r in rows) / n,
        "phase1_retries": sum(r["phase1_tries"] - 1 for r in rows), "unstable": sum(not r["stable"] for r in rows),
        "ret": float(np.mean([r["ret"] for r in rows])) if rows else 0.0,
        "measure_error_mm_median": float(np.median(err)) if err else float("nan"),
        "aborts": sum(bool(r["abort"]) for r in rows), "failed_checks": fails,
    }


# ============================================================================ training
def train(args) -> None:
    from agents import residual_policy, save_policy
    from qk_collect_demos import track_ids
    from qk_phase2_env import RES_SCALE, KingMeasurementNoise, Phase2Env

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = (args.out_dir or RUN_DIR / f"seed{args.seed}").resolve()
    refuse_existing_run(out, args.overwrite)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1), encoding="utf-8")
    ids = track_ids(args.workers)
    res_scale = RES_SCALE if args.res_scale is None else (args.res_scale,) * 5 + (1.0,)
    noise_max = (args.pos_sigma_max / 1000.0, args.angle_sigma_max)
    env_kw = toss_kwargs(args)
    log(f"Queens Kiss phase 2 (model 2) residual SAC seed {args.seed} on {device} | tracks {len(ids)} | "
        f"res_scale {res_scale} | measurement error sigma up to {args.pos_sigma_max} mm / {args.angle_sigma_max} deg "
        f"| toss {env_kw} | -> {out}")
    pool = Pool(args.workers, ids, res_scale, noise_max, env_kw)
    env = Phase2Env(randomize=not args.no_dr, seed=args.seed, track_ids=ids, res_scale=res_scale,
                    noise=KingMeasurementNoise(pos_sigma_max=noise_max[0], angle_sigma_max=noise_max[1]), **env_kw)
    horizon = env.horizon
    t0 = time.time()
    try:
        # ---------------------------------------------------------------- demos
        rows = pool.map([{"kind": "demo", "k": k, "seed": 50_000 + args.seed, "noise": args.demo_noise}
                         for k in range(args.demo_episodes)])
        rows = [r for r in rows if r["stable"]]
        demo = StateReplay(sum(len(r["act"]) + 1 for r in rows), env.obs_dim, env.act_dim, device)
        for r in rows:
            demo.add_episode(r["obs"], r["act"], r["rew"])
        ds = summarize(rows)
        log(f"demos: {len(rows)} episodes, success {ds['success']:.0%}, King picked up {ds['lifted']:.0%}, "
            f"{len(demo)} transitions, {(time.time() - t0) / 60:.1f} min")
        (out / "demos.json").write_text(json.dumps(ds, indent=1), encoding="utf-8")

        # ---------------------------------------------------------------- agent
        actor = residual_policy(env.actor_dim, env.act_dim, sigma=args.sigma)
        agent = make_agent(env.obs_dim, env.act_dim, actor, res_reg=args.res_reg, critic_lr=args.critic_lr,
                           actor_lr=args.actor_lr, init_alpha=args.init_alpha, device=device)
        online = StateReplay(args.steps + args.steps // 50 + 2 * horizon, env.obs_dim, env.act_dim, device)
        meta = {"kind": "qk_phase2_residual", "seed": args.seed, "track_ids": ids, "task": "queens_kiss_phase2",
                "actor_dim": env.actor_dim, "obs_dim": env.obs_dim, "res_scale": list(res_scale),
                "noise_max": list(noise_max), **env_kw}
        hist: dict = {k: [] for k in ("steps", "succ", "lifted", "in_box", "in_box_given_lifted", "ret",
                                      "train_succ", "c_loss", "alpha", "minutes")}
        hist["discarded"] = 0
        recent: deque = deque(maxlen=50)
        stats: dict = {}

        def evaluate(step: int) -> None:
            agent.actor.eval()
            summary, ev_rows = pool.evaluate(agent.actor, args.eval_episodes, args.eval_seed, key=step)
            agent.actor.train()
            save_policy(agent.actor, out / "ckpt" / f"step_{step:06d}.pt", step=step, **meta)
            (out / "ckpt" / f"step_{step:06d}_eval.json").write_text(
                json.dumps({"summary": summary, "episodes": ev_rows}), encoding="utf-8")
            tr = float(np.mean(recent)) if recent else 0.0
            for k, v in (("steps", step), ("succ", summary["success"]), ("lifted", summary["lifted"]),
                         ("in_box", summary["in_box"]), ("in_box_given_lifted", summary["in_box_given_lifted"]),
                         ("ret", summary["ret"]), ("train_succ", tr), ("c_loss", stats.get("c_loss", float("nan"))),
                         ("alpha", float(agent.log_alpha.detach().exp())), ("minutes", (time.time() - t0) / 60)):
                hist[k].append(v)
            (out / "hist.json").write_text(json.dumps(hist), encoding="utf-8")
            log(f"step {step:6d}/{args.steps} | eval success {summary['success']:4.0%} | picked up "
                f"{summary['lifted']:4.0%} | in box | picked up {summary['in_box_given_lifted']:4.0%} | return "
                f"{summary['ret']:6.2f} | exploration success {tr:4.0%} | critic {hist['c_loss'][-1]:.4f} | "
                f"alpha {hist['alpha'][-1]:.4f} | dropped {hist['discarded']} | {(time.time() - t0) / 60:5.1f} min")

        for k in range(args.warmup):
            stats = agent.update(demo.sample(args.batch, args.n_step, args.gamma), train_actor=False)
            if (k + 1) % 1000 == 0:
                log(f"  critic warm-up {k + 1}/{args.warmup} | critic loss {stats['c_loss']:.4f}")
        agent.actor_frozen_until = agent.n_updates + args.actor_delay
        evaluate(0)

        # ---------------------------------------------------------------- online
        o = env.reset()
        ep = {"obs": [o], "act": [], "rew": []}
        nxt = args.eval_every
        for step in range(1, args.steps + 1):
            a = agent.act(o, explore=True)          # the actor reads o[:actor_dim], the critics all of o
            o, r, done, info = env.step(a)
            ep["obs"].append(o); ep["act"].append(a); ep["rew"].append(r)
            if done:
                if info.get("physics_stable", True):
                    online.add_episode(ep["obs"], ep["act"], ep["rew"])
                    recent.append(float(info["success"]))
                else:
                    hist["discarded"] += 1
                o = env.reset()
                ep = {"obs": [o], "act": [], "rew": []}
            for _ in range(args.utd):
                stats = agent.update(mixed_batch(demo, online, args.batch, args.demo_ratio, args.n_step, args.gamma))
            if step >= nxt:
                nxt += args.eval_every
                evaluate(step)
    finally:
        pool.close()
        env.close()
    save_policy(agent.actor, out / "policy.pt", step=args.steps, **meta)
    best = int(np.argmax(hist["succ"]))
    log(f"done in {(time.time() - t0) / 60:.0f} min -> {out / 'policy.pt'} | best checkpoint step "
        f"{hist['steps'][best]} ({hist['succ'][best]:.0%})")


# ============================================================================ evaluation
def sweep(args) -> None:
    """Fresh scenarios at fixed measurement-error levels for one policy (or the base alone)."""
    from agents import load_policy
    from qk_collect_demos import track_ids
    from qk_phase2_env import RES_SCALE

    if args.base_only == (args.policy is not None):
        raise SystemExit("eval needs exactly one of --policy or --base-only")
    policy, res_scale = None, RES_SCALE
    if args.policy is not None:
        policy = load_policy(args.policy)
        res_scale = tuple(policy.meta.get("res_scale", RES_SCALE))
    levels = [tuple(float(x) for x in s.split(",")) for s in args.sweep] if args.sweep else list(SWEEP)
    ids = track_ids(args.workers)
    if policy is not None:      # default: the toss the policy was trained with
        args.toss = args.toss or policy.meta.get("toss", "scripted")
        if args.toss_speed_scale is None and "toss_speed_scale" in policy.meta:
            args.toss_speed_scale = float(policy.meta["toss_speed_scale"])
        # a fixed training delay is inherited; a training range is not (sweeps compare fixed delays)
        if args.grip_delay_frames is None and args.grip_delay_range is None and "grip_delay_frames" in policy.meta:
            args.grip_delay_frames = int(policy.meta["grip_delay_frames"])
    env_kw = toss_kwargs(args)
    tag = f"_sweep{args.episodes}{grip_tag(env_kw)}.json"
    if policy is not None:
        out = args.out or args.policy.with_name(args.policy.stem + tag)
    else:
        out = args.out or BASE_DIR / tag[1:]
    refuse_existing_file(out, args.overwrite)
    if policy is not None and policy.meta.get("toss", "scripted") != env_kw["toss"]:
        log(f"note: policy trained with toss {policy.meta.get('toss', 'scripted')!r}, evaluated with {env_kw['toss']!r}")
    pool = Pool(args.workers, ids, res_scale, (0.012, 15.0), env_kw)
    res = {"policy": str(args.policy) if args.policy else "base", "eval_seed": args.eval_seed,
           "episodes": args.episodes, "levels": {}, **env_kw}
    t0 = time.time()
    try:
        for i, lv in enumerate(levels):
            summary, rows = pool.evaluate(policy, args.episodes, args.eval_seed, level=lv, key=i)
            res["levels"][f"{lv[0]:g}mm_{lv[1]:g}deg"] = {"summary": summary, "episodes": rows}
            log(f"{res['policy']} | error {lv[0]:g} mm / {lv[1]:g} deg | success {summary['success']:.1%} | "
                f"picked up {summary['lifted']:.1%} | in box | picked up {summary['in_box_given_lifted']:.1%} | "
                f"phase-1 retries {summary['phase1_retries']} | {(time.time() - t0) / 60:.1f} min")
    finally:
        pool.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    log(f"-> {out}")


def toss_kwargs(args) -> dict:
    from qk_phase2_env import GRIP_DELAY_FRAMES, TOSS_SPEED_SCALE

    scale = TOSS_SPEED_SCALE if args.toss_speed_scale is None else args.toss_speed_scale
    grip = GRIP_DELAY_FRAMES if getattr(args, "grip_delay_frames", None) is None else args.grip_delay_frames
    kw = {"toss": args.toss or "scripted", "toss_speed_scale": float(scale), "grip_delay_frames": int(grip)}
    span = getattr(args, "grip_delay_range", None)
    if span is not None:
        if getattr(args, "grip_delay_frames", None):
            raise SystemExit("--grip-delay-frames and --grip-delay-range exclude each other")
        kw["grip_delay_frames"] = 0
        kw["grip_delay_range"] = [int(span[0]), int(span[1])]
    if getattr(args, "toss_id", None) is not None:
        kw["toss_id"] = args.toss_id
    return kw


def grip_tag(env_kw: dict) -> str:
    """File-name suffix of the gripper timing: '' for the simulator's gripper as it is (0, every result
    before 2026-12-19 15:00), '_grip<n>' for a fixed delay, '_griprand<lo>-<hi>' for a per-episode range."""
    if env_kw.get("grip_delay_range") is not None:
        lo, hi = env_kw["grip_delay_range"]
        return f"_griprand{lo}-{hi}"
    n = int(env_kw.get("grip_delay_frames", 0))
    return f"_grip{n}" if n else ""


def refuse_existing_run(out: Path, overwrite: bool) -> None:
    """A training run never writes into a directory that already holds results (policy, checkpoints, curves)."""
    if out.is_dir() and any(out.iterdir()) and not overwrite:
        raise SystemExit(f"{out} already holds a run - choose a new --out-dir (or QK_RUN_NAME), or pass --overwrite")


def refuse_existing_file(out: Path, overwrite: bool) -> None:
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} exists - choose another --out, or pass --overwrite")


def _frame_range(text: str) -> tuple[int, int]:
    try:
        lo, hi = (int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected 'lo,hi' in frames, e.g. 0,6") from None
    if not 0 <= lo <= hi:
        raise argparse.ArgumentTypeError("need 0 <= lo <= hi")
    return lo, hi


def add_toss_args(p) -> None:
    p.add_argument("--toss", choices=("scripted", "real"),
                   help="scripted wind-up/swing (default) or a recorded toss from rl/qk_real_tosses.json; "
                        "eval --policy defaults to the policy's own")
    p.add_argument("--toss-speed-scale", type=float,
                   help="max_delta factor while a recorded throw is replayed (default qk_phase2_env.TOSS_SPEED_SCALE)")
    p.add_argument("--grip-delay-frames", type=int,
                   help="gripper command dead time in 30 Hz frames (default qk_phase2_env.GRIP_DELAY_FRAMES; "
                        "eval --policy defaults to the policy's own fixed delay)")
    p.add_argument("--grip-delay-range", type=_frame_range, metavar="LO,HI",
                   help="draw the gripper dead time per episode, uniform over LO..HI frames (e.g. 0,6 = 0-200 ms); "
                        "never inherited by eval")
    p.add_argument("--overwrite", action="store_true",
                   help="allow writing into an existing run directory / over an existing result file")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=300_000, help="phase-2 environment steps at 10 Hz")
    t.add_argument("--eval-every", type=int, default=10_000)
    t.add_argument("--eval-episodes", type=int, default=50)
    t.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    t.add_argument("--workers", type=int, default=7)
    t.add_argument("--demo-episodes", type=int, default=60)
    t.add_argument("--demo-noise", type=float, default=0.05, help="DART noise on the executed demo step")
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--n-step", type=int, default=3)
    t.add_argument("--gamma", type=float, default=0.99)
    t.add_argument("--demo-ratio", type=float, default=0.5)
    t.add_argument("--utd", type=int, default=1)
    t.add_argument("--warmup", type=int, default=3_000, help="critic-only updates on the demos")
    t.add_argument("--actor-delay", type=int, default=10_000, help="online critic-only updates (burn-in)")
    t.add_argument("--res-reg", type=float, default=0.05,
                   help="pull of the residual towards 0 (= base), Q-normalised as the Vision-SAC BC anchor; 0 = off")
    t.add_argument("--critic-lr", type=float, default=3e-4)
    t.add_argument("--actor-lr", type=float, default=1e-4)
    t.add_argument("--init-alpha", type=float, default=0.05)
    t.add_argument("--sigma", type=float, default=0.2, help="initial residual exploration std")
    t.add_argument("--res-scale", type=float, help="arm residual scale in max_delta units (default 0.3)")
    t.add_argument("--pos-sigma-max", type=float, default=12.0, help="mm, measurement error range per axis")
    t.add_argument("--angle-sigma-max", type=float, default=35.0,
                   help="degrees, long-axis error range (measured OpenCV error: median 21-35 deg)")
    t.add_argument("--no-dr", action="store_true")
    t.add_argument("--cpu", action="store_true")
    t.add_argument("--out-dir", type=Path)
    add_toss_args(t)
    e = sub.add_parser("eval")
    e.add_argument("--policy", type=Path)
    e.add_argument("--base-only", action="store_true")
    e.add_argument("--episodes", type=int, default=200)
    e.add_argument("--eval-seed", type=int, default=FRESH_SEED)
    e.add_argument("--workers", type=int, default=7)
    e.add_argument("--sweep", nargs="*", help="levels 'mm,deg' (default 0,0 5,10 5,25 10,35)")
    e.add_argument("--out", type=Path)
    add_toss_args(e)
    e.add_argument("--toss-id", type=int, help="always this recorded toss (index into qk_real_tosses.json)")
    args = parser.parse_args()
    if args.cmd == "train":
        if min(args.steps, args.batch, args.utd, args.eval_every, args.eval_episodes, args.n_step,
               args.demo_episodes, args.workers) < 1:
            parser.error("positive counts required")
        train(args)
    else:
        sweep(args)


if __name__ == "__main__":
    main()
