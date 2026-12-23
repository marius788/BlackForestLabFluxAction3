"""Evaluation, learning curves and rollout GIFs for the Queens Kiss vision policies.

Fixed evaluation scenarios: episode k of an evaluation always runs with env.rng = default_rng([eval_seed, k])
(start pose, domain randomization, latency, joint noise), so every checkpoint, seed and method is scored
on the same 50 randomized episodes. Policies act deterministically (tanh(mu)).

    python rl/qk_evaluate.py eval  --policy outputs/rl/qk_sac/seed0/policy.pt --episodes 100
    python rl/qk_evaluate.py plot                 # qk_learning_curves.png + qk_results.md
    python rl/qk_evaluate.py reeval               # qk_reeval.md: final/best checkpoints on fresh scenarios
    python rl/qk_evaluate.py gif --a outputs/rl/qk_bc/seed0/policy.pt --b outputs/rl/qk_sac/seed0/policy.pt
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import time
from pathlib import Path

import common
import numpy as np

EVAL_SEED = 7000
OUT = common.OUT_DIR
RUN_DIRS = {"bc": OUT / "qk_bc", "sac": OUT / "qk_sac", "residual": OUT / "qk_residual"}

_E: dict = {}


# ------------------------------------------------------------------------------------------ eval pool
def _make_env(residual: bool, randomize: bool, track_ids, render_images: bool = True, seed=None, dr=None):
    if residual:
        from qk_residual_env import ResidualQueensKissEnv
        return ResidualQueensKissEnv(randomize=randomize, render_images=render_images, track_ids=track_ids, seed=seed, dr=dr)
    from qk_env import QueensKissEnv
    return QueensKissEnv(randomize=randomize, render_images=render_images, seed=seed, dr=dr)


def _init_eval(residual: bool, randomize: bool, track_ids, dr=None) -> None:
    import torch

    torch.set_num_threads(1)
    _E.update(env=_make_env(residual, randomize, track_ids, dr=dr), key=None, policy=None)


def _policy_from_blob(blob: bytes):
    import torch
    from qk_vision_models import PixelPolicy

    key = hashlib.sha1(blob).hexdigest()
    if _E.get("key") != key:
        ckpt = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
        p = PixelPolicy(tuple(ckpt["img_shape"]), ckpt["prop_dim"], ckpt["act_dim"], ckpt["hidden"])
        p.load_state_dict(ckpt["state_dict"])
        _E["policy"], _E["key"] = p.eval(), key
    return _E["policy"]


def _eval_episode(task) -> dict:
    blob, eval_seed, ep = task
    policy = _policy_from_blob(blob)
    env = _E["env"]
    inner = getattr(env, "env", env)
    inner.rng = np.random.default_rng([eval_seed, ep])
    o = env.reset()
    done, ret, info, t0 = False, 0.0, {}, time.time()
    while not done:
        o, r, done, info = env.step(policy.act(o, "cpu"))
        ret += r
    res = inner.checker.result() if info.get("physics_stable", True) else {}
    return {"ep": ep, "ret": ret, "success": bool(info.get("success", False)),
            "phase1": bool(res.get("phase1_passed", False)), "stable": bool(info.get("physics_stable", True)),
            "failed": info.get("failed_checks", ""), "king_lift_mm": res.get("king_lift_mm", 0.0),
            "queen_e5_error_mm": res.get("queen_e5_error_mm", 0.0),
            "queen_upright": bool(inner.checker.queen.xmat[8] >= inner.checker.queen_upright_cos), "seconds": time.time() - t0}


def policy_blob(policy) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                "img_shape": list(policy.img_shape), "prop_dim": policy.prop_dim, "act_dim": policy.act_dim,
                "hidden": policy.hidden}, buf)
    return buf.getvalue()


def summarize(rows: list[dict]) -> dict:
    fails: dict[str, int] = {}
    for r in rows:
        for chk in (r["failed"] or "").split():
            fails[chk] = fails.get(chk, 0) + 1
    return {"episodes": len(rows), "success": float(np.mean([r["success"] for r in rows])),
            "phase1": float(np.mean([r["phase1"] for r in rows])), "ret": float(np.mean([r["ret"] for r in rows])),
            "ret_std": float(np.std([r["ret"] for r in rows])),
            "king_lift_mm": float(np.mean([r["king_lift_mm"] for r in rows])),
            "queen_error_mm_median": float(np.median([r["queen_e5_error_mm"] for r in rows])),
            "queen_error_mm_p90": float(np.percentile([r["queen_e5_error_mm"] for r in rows], 90)),
            "queen_upright": float(np.mean([r["queen_upright"] for r in rows])),
            "unstable": int(sum(not r["stable"] for r in rows)), "failed_checks": fails}


class EvalPool:
    """Worker processes with their own (EGL) environment; the policy travels as a state-dict blob."""

    def __init__(self, residual: bool, workers: int = 16, randomize: bool = True, track_ids=None, dr=None):
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_init_eval,
                                                 initargs=(residual, randomize, track_ids, dr))

    def evaluate(self, policy, episodes: int = 50, eval_seed: int = EVAL_SEED) -> tuple[dict, list[dict]]:
        blob = policy_blob(policy)
        rows = sorted(self.pool.map(_eval_episode, [(blob, eval_seed, k) for k in range(episodes)], chunksize=1),
                      key=lambda r: r["ep"])
        return summarize(rows), rows

    def close(self):
        self.pool.terminate()
        self.pool.join()


# ------------------------------------------------------------------------------------------ GIFs
def _free_camera(model):
    import mujoco

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    # From the +x side: board, red box and arm in view (the V3 walls block azimuths 60..120).
    cam.lookat[:] = [-0.12, -0.30, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.66, 165.0, -50.0
    return cam


def record_gif(env, policy, path: Path, eval_seed: int = EVAL_SEED, episode: int = 0, size: int = 240,
               every: int = 3, fps: int = 12, label: str = "") -> dict:
    """lab12_vision.record_gif layout: bystander view | scene 84x84 | wrist 84x84 (enlarged)."""
    import mujoco
    from PIL import Image, ImageDraw

    inner = getattr(env, "env", env)
    inner.rng = np.random.default_rng([eval_seed, episode])
    o = env.reset()
    renderer = mujoco.Renderer(inner.robot.model, size, size)
    cam = _free_camera(inner.robot.model)
    frames, done, info, step = [], False, {}, 0
    while True:
        if step % every == 0 or done:
            renderer.update_scene(inner.robot.data, camera=cam)
            sheet = Image.new("RGB", (size * 3 + 12, size + 22), "white")
            sheet.paste(Image.fromarray(renderer.render()), (0, 22))
            for j in range(2):
                view = np.ascontiguousarray(o["img"][3 * j:3 * j + 3].transpose(1, 2, 0))
                sheet.paste(Image.fromarray(view).resize((size, size), Image.NEAREST), ((j + 1) * (size + 6), 22))
            draw = ImageDraw.Draw(sheet)
            status = "SUCCESS" if info.get("success") else ("phase 1 ok" if info.get("phase1_success") else "")
            draw.text((4, 4), f"{label}  t={inner.t:3d}  {status}", fill=(20, 20, 20))
            frames.append(sheet.quantize(colors=128))
        if done:
            break
        o, _, done, info = env.step(policy.act(o, "cpu"))
        step += 1
    renderer.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return {"path": str(path), "success": bool(info.get("success")), "phase1": bool(info.get("phase1_success")),
            "failed": info.get("failed_checks", "")}


def hstack_gifs(paths, out, fps=12, gap=6, max_colors=128):
    """lab12_util.hstack_gifs: GIFs side by side, the shorter one holds its last frame."""
    try:
        return common.load_course().hstack_gifs([str(p) for p in paths], out=str(out), fps=fps, gap=gap,
                                                max_colors=max_colors)
    except (FileNotFoundError, ImportError, AttributeError):   # course file missing: same layout here
        pass
    from PIL import Image

    clips = []
    for p in paths:
        im = Image.open(p)
        frames = []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            frames.append(im.copy().convert("RGB"))
        clips.append(frames)
    n = max(len(c) for c in clips)
    w, h = clips[0][0].size
    sheets = []
    for t in range(n):
        sheet = Image.new("RGB", (w * len(clips) + gap * (len(clips) - 1), h), "white")
        for j, c in enumerate(clips):
            sheet.paste(c[min(t, len(c) - 1)], (j * (w + gap), 0))
        sheets.append(sheet.quantize(colors=max_colors))
    sheets[0].save(out, save_all=True, append_images=sheets[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return str(out)


# ------------------------------------------------------------------------------------------ plots
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#2a9d5c", "#666666"


def load_runs(kind: str) -> list[dict]:
    runs = []
    for d in sorted(RUN_DIRS[kind].glob("seed*")):
        f = d / "hist.json"
        if f.is_file():
            h = json.loads(f.read_text(encoding="utf-8"))
            h["dir"] = str(d)
            runs.append(h)
    return runs


def _aligned(runs: list[dict], key: str):
    steps = sorted(set.intersection(*(set(r["steps"]) for r in runs)))
    vals = np.array([[r[key][r["steps"].index(s)] for s in steps] for r in runs], dtype=float)
    return np.array(steps), vals


def plot(out_png: Path = OUT / "qk_learning_curves.png", out_md: Path = OUT / "qk_results.md") -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bc = load_runs("bc")
    curves = {"Vision-BC -> Vision-SAC": (load_runs("sac"), BLUE), "Vision-Residual-SAC": (load_runs("residual"), ORANGE)}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    table = {}
    for name, (runs, color) in curves.items():
        if not runs:
            continue
        for k, (key, scale) in enumerate((("succ", 100.0), ("ret", 1.0))):
            steps, vals = _aligned(runs, key)
            m, s = vals.mean(0) * scale, vals.std(0) * scale
            ax[k].plot(steps / 1000, m, "-o", ms=3, lw=1.9, color=color, label=f"{name} ({len(runs)} seeds)")
            ax[k].fill_between(steps / 1000, m - s, m + s, color=color, alpha=0.18, lw=0)
        steps, succ = _aligned(runs, "succ")
        _, ret = _aligned(runs, "ret")
        table[name] = {"seeds": len(runs), "steps": int(steps[-1]), "start_succ": succ[:, 0].tolist(),
                       "final_succ": succ[:, -1].tolist(), "best_succ": succ.max(1).tolist(),
                       "final_ret": ret[:, -1].tolist()}
    if bc:
        b = np.array([r["succ"][-1] for r in bc]) * 100
        br = np.array([r["ret"][-1] for r in bc])
        for k, (m, s) in enumerate(((b.mean(), b.std()), (br.mean(), br.std()))):
            ax[k].axhline(m, color=GREY, ls="--", lw=1.2, label=f"Vision-BC ({len(bc)} seeds)")
            ax[k].axhspan(m - s, m + s, color=GREY, alpha=0.12, lw=0)
        table["Vision-BC"] = {"seeds": len(bc), "final_succ": (b / 100).tolist(), "final_ret": br.tolist()}
    ax[0].set_ylabel("evaluation success rate (%)")
    ax[0].set_ylim(-3, 103)
    ax[1].set_ylabel("evaluation episode return")
    for a in ax:
        a.set_xlabel("environment steps (thousands, 10 Hz)")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8.5, loc="best")
    fig.suptitle("Queens Kiss, V3 twin, images (scene + wrist 84x84) + proprioception, "
                 "mean +- std over seeds, 50 fixed randomized episodes per point")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    lines = ["# Queens Kiss - Vision-BC / Vision-SAC / Vision-Residual-SAC", "",
             f"Figure: `{out_png.name}`. Success = all checks of QueensKissChecker (Queen upright on e5, King in "
             "the box, bystanders, no board penetration) on 50 fixed randomized evaluation episodes.", "",
             "| method | seeds | start | final (mean +- std) | best | final return |", "|---|---|---|---|---|---|"]
    for name, row in table.items():
        f = np.array(row["final_succ"]) * 100
        start = np.array(row.get("start_succ", [np.nan])) * 100
        best = np.array(row.get("best_succ", [np.nan])) * 100
        lines.append(f"| {name} | {row['seeds']} | {np.nanmean(start):.0f} % | {f.mean():.0f} +- {f.std():.0f} % | "
                     f"{np.nanmean(best):.0f} % | {np.mean(row['final_ret']):.2f} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "qk_results.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"-> {out_png}\n-> {out_md}")
    return table


def _reeval_file(d: Path, tag: str, n: int, max_step: int | None) -> Path | None:
    """Fresh-eval file of the final or best policy of one seed. Runs longer than max_step (the 600k
    residual seeds) are compared at max_step: their checkpoint there counts as "final", and "best" is
    searched only up to max_step, so they stay comparable with the 300k runs."""
    hist = d / "hist.json"
    h = json.loads(hist.read_text(encoding="utf-8")) if hist.is_file() else None
    long_run = bool(max_step and h and h.get("steps") and h["steps"][-1] > max_step)
    if tag == "final":
        return d / "ckpt" / f"step_{max_step:06d}_eval{n}.json" if long_run else d / f"policy_eval{n}.json"
    if not h or not h.get("succ"):
        return None
    pairs = [(st, sc) for st, sc in zip(h["steps"], h["succ"]) if not max_step or st <= max_step]
    best = max(pairs, key=lambda x: x[1])[0]          # first maximum, as the sbatch re-eval picks it
    return d / "ckpt" / f"step_{best:06d}_eval{n}.json"


def reeval_table(n: int = 200, out_md: Path = OUT / "qk_reeval.md", max_step: int | None = 300_000) -> dict:
    """Table of the fresh-scenario re-evaluations written by qk_train.sbatch (policy*_eval<n>.json).

    Per method: final policy and best training checkpoint of every seed, pooled over seeds, and a
    two-proportion z-test of each pooled success rate against the pooled final Vision-BC rate.
    Runs longer than max_step are compared at max_step (see _reeval_file).
    """
    from math import erf, sqrt

    table: dict = {}
    for kind, root in RUN_DIRS.items():
        for tag in ("final", "best"):
            per_seed = {}
            for d in sorted(root.glob("seed*")):
                f = _reeval_file(d, tag, n, max_step) if kind != "bc" or tag == "final" else None
                if f is not None and f.is_file():
                    s = json.loads(f.read_text(encoding="utf-8"))["summary"]
                    per_seed[d.name] = {"success": s["success"], "phase1": s["phase1"], "episodes": s["episodes"],
                                        "source": f.name}
            if per_seed:
                k = sum(round(v["success"] * v["episodes"]) for v in per_seed.values())
                m = sum(v["episodes"] for v in per_seed.values())
                table[f"{kind}/{tag}"] = {"seeds": per_seed, "succ": k, "episodes": m}
    ref = table.get("bc/final")
    lines = [f"# Queens Kiss re-evaluation on {n} fresh scenarios per seed (eval seed 9000)", "",
             "| method | checkpoint | seeds | success per seed | pooled | phase 1 (mean) | z vs BC | p |",
             "|---|---|---|---|---|---|---|---|"]
    for key, row in table.items():
        kind, tag = key.split("/")
        rate = row["succ"] / row["episodes"]
        z = p_val = float("nan")
        if ref and key != "bc/final":
            p1, p2 = rate, ref["succ"] / ref["episodes"]
            pp = (row["succ"] + ref["succ"]) / (row["episodes"] + ref["episodes"])
            se = sqrt(pp * (1 - pp) * (1 / row["episodes"] + 1 / ref["episodes"]))
            if se > 0:
                z = (p1 - p2) / se
                p_val = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
        row.update(rate=rate, z_vs_bc=z, p_vs_bc=p_val)
        seeds = " / ".join(f"{v['success'] * 100:.0f}" for v in row["seeds"].values())
        ph1 = np.mean([v["phase1"] for v in row["seeds"].values()]) * 100
        lines.append(f"| {kind} | {tag} | {len(row['seeds'])} | {seeds} % | {row['succ']}/{row['episodes']} = "
                     f"{rate * 100:.1f} % | {ph1:.0f} % | {z:+.2f} | {p_val:.4f} |")
    lines += ["", "best = checkpoint with the highest success on the 50 training-eval scenarios (seed 7000); "
              "its fresh score shows how much that selection inflated the number."]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "qk_reeval.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return table


# ------------------------------------------------------------------------------------------ CLI
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--policy", type=Path, required=True)
    e.add_argument("--episodes", type=int, default=50)
    e.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    e.add_argument("--workers", type=int, default=16)
    e.add_argument("--no-dr", action="store_true")
    sub.add_parser("plot")
    r = sub.add_parser("reeval")
    r.add_argument("--episodes", type=int, default=200)
    g = sub.add_parser("gif")
    g.add_argument("--a", type=Path, required=True, help="left policy (e.g. Vision-BC)")
    g.add_argument("--b", type=Path, required=True, help="right policy (e.g. Vision-SAC)")
    g.add_argument("--episode", type=int, default=-1, help="-1: first scenario where b succeeds")
    g.add_argument("--search", type=int, default=20)
    g.add_argument("--out", type=Path, default=OUT / "qk_bc_vs_sac.gif")
    args = parser.parse_args()

    if args.cmd == "plot":
        plot()
        return
    if args.cmd == "reeval":
        reeval_table(args.episodes)
        return
    from qk_vision_models import load_policy

    if args.cmd == "eval":
        from qk_env import DR_SCENES

        policy = load_policy(args.policy)
        residual = policy.meta.get("kind") == "residual"
        pool = EvalPool(residual, args.workers, not args.no_dr, policy.meta.get("track_ids"),
                        dr=DR_SCENES[policy.meta.get("scene", "default")])
        try:
            summary, rows = pool.evaluate(policy, args.episodes, args.eval_seed)
        finally:
            pool.close()
        out = args.policy.with_name(args.policy.stem + f"_eval{args.episodes}.json")
        out.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1), encoding="utf-8")
        print(json.dumps(summary, indent=1))
        return

    pa, pb = load_policy(args.a), load_policy(args.b)
    envs = [_make_env(p.meta.get("kind") == "residual", True, p.meta.get("track_ids")) for p in (pa, pb)]
    ep = args.episode
    if ep < 0:   # first fixed scenario in which the right-hand policy succeeds
        ep = 0
        for k in range(args.search):
            inner = getattr(envs[1], "env", envs[1])
            inner.rng = np.random.default_rng([EVAL_SEED, k])
            o, done, info = envs[1].reset(), False, {}
            while not done:
                o, _, done, info = envs[1].step(pb.act(o, "cpu"))
            if info.get("success"):
                ep = k
                break
    names = (pa.meta.get("kind", "a"), pb.meta.get("kind", "b"))
    paths = [args.out.with_name(f"{args.out.stem}_{n}.gif") for n in names]
    infos = [record_gif(env, p, path, episode=ep, label=f"{n} (scenario {ep})")
             for env, p, path, n in zip(envs, (pa, pb), paths, names)]
    hstack_gifs(paths, args.out)
    print(json.dumps({"scenario": ep, "left": infos[0], "right": infos[1], "out": str(args.out)}, indent=1))


if __name__ == "__main__":
    main()
