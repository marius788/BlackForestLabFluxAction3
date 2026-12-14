"""Figures and a results table from the evaluate.py JSON files.

1. learning_curve.png: success over training steps, mean +- std over the training seeds (each
   checkpoint on the same randomized episodes), with the base controller and pure BC as
   reference lines.
2. offset_robustness.png: success over a fixed pawn offset, base vs. residual SAC.
3. results.md: the numbers behind both, plus the failed checks of base vs. RL.

Usage (in nexarm-f3a/, after the evaluations listed in rl/README.md):
    uv run --project plugin --with matplotlib python rl/plot_results.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import common
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 of the reference palette
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def need(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run the evaluations in rl/README.md first")
    return json.loads(path.read_text(encoding="utf-8"))


def matched_episodes(results: list[dict]) -> int:
    """The evaluator uses consecutive episode indices starting at zero for each seed."""
    if not results:
        raise ValueError("No complete evaluation points found. Run rl/evaluate.py first.")
    grids = []
    for result in results:
        n = result["episodes"]
        seeds = result["success_per_seed"]
        if n <= 0 or not seeds or n % len(seeds):
            raise ValueError("Invalid evaluation episode counts")
        counts = result.get("episodes_per_seed", {s: n // len(seeds) for s in seeds})
        if set(counts) != set(seeds) or sum(counts.values()) != n:
            raise ValueError("Inconsistent evaluation summary")
        grids.append((counts, result.get("protocol_version"), result.get("randomize")))
    if any(grid != grids[0] for grid in grids):
        raise ValueError("Evaluation points use different seeds, episode counts or protocols. Re-evaluate together.")
    return results[0]["episodes"]


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)


def learning_curve(runs: list[Path], base: dict | None, bc: list[dict], out: Path) -> dict:
    import matplotlib.pyplot as plt

    per_run = []
    for run in runs:
        points = {}
        for f in sorted((run / "ckpt" / "eval").glob("step_*_dr.json")):
            step = int(f.name.split("_")[1])
            points[step] = need(f)
        per_run.append(points)
    steps = sorted(set.intersection(*(set(p) for p in per_run))) if per_run else []
    episodes = matched_episodes([p[s] for p in per_run for s in steps])
    values = np.array([[p[s]["success_mean"] * 100 for s in steps] for p in per_run])
    mean, std = values.mean(0), values.std(0, ddof=1) if len(values) > 1 else np.zeros(len(steps))
    x = np.array(steps) / 1000

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.axvspan(0, 5, color="#f3f3f3", zorder=0)
    ax.text(2.5, 3, "critic\nburn-in", ha="center", va="bottom", fontsize=8, color=INK_2)
    if base:
        b, bs = base["success_mean"] * 100, base["success_std"] * 100
        ax.axhspan(b - bs, b + bs, color=INK_2, alpha=0.08, linewidth=0)
        ax.axhline(b, color=INK_2, linestyle="--", linewidth=1.5)
        ax.text(x[-1] + 0.8, b, f"base controller\n{b:.1f} %", va="center", fontsize=8.5, color=INK)
    if bc:
        v = np.mean([r["success_mean"] for r in bc]) * 100
        ax.axhline(v, color=INK_2, linestyle=":", linewidth=1.5)
        ax.text(x[-1] + 0.8, v + 1, f"pure BC (MLP)\n{v:.1f} %", va="bottom", fontsize=8.5, color=INK)
    ax.fill_between(x, mean - std, mean + std, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(x, mean, color=BLUE, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    ax.text(x[-1] + 0.8, mean[-1], f"residual SAC\n{mean[-1]:.1f} %", va="center", fontsize=8.5,
            color=INK, fontweight="bold")
    style(ax, "training steps (thousands, 10 Hz)", "success rate (%)")
    ax.set_xlim(0, x[-1] + 0.5)
    ax.set_title(f"Residual SAC in the randomized twin (mean ± std over {len(runs)} training seeds,\n"
                 f"episodes per checkpoint and seed = {episodes})", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return {"steps": steps, "episodes": episodes, "mean": mean.round(1).tolist(), "std": std.round(1).tolist(),
            "per_seed": values.round(1).tolist()}


def offset_curve(runs: list[Path], out: Path) -> dict | None:
    import matplotlib.pyplot as plt

    offsets = sorted({float(m.group(1)) for f in (common.OUT_DIR / "eval").glob("base_dr_off*mm.json")
                      if (m := re.search(r"off([\d.]+)mm", f.name))})
    if not offsets or not any((r / "eval" / f"policy_dr_off{o:g}mm.json").is_file()
                              for r in runs for o in offsets):
        return None
    base_results = [need(common.OUT_DIR / "eval" / f"base_dr_off{o:g}mm.json") for o in offsets]
    rl_results = [[need(r / "eval" / f"policy_dr_off{o:g}mm.json") for o in offsets] for r in runs]
    episodes = matched_episodes(base_results + [v for group in rl_results for v in group])
    base = [v["success_mean"] * 100 for v in base_results]
    rl = np.array([[v["success_mean"] * 100 for v in group] for group in rl_results])
    mean, std = rl.mean(0), rl.std(0, ddof=1) if len(rl) > 1 else np.zeros(len(offsets))

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.plot(offsets, base, color=ORANGE, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.2)
    ax.fill_between(offsets, mean - std, mean + std, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(offsets, mean, color=BLUE, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    ax.text(offsets[-1] + 0.15, base[-1], "base controller", va="center", fontsize=8.5, color=INK)
    ax.text(offsets[-1] + 0.15, mean[-1], "residual SAC", va="center", fontsize=8.5, color=INK, fontweight="bold")
    style(ax, "pawn offset from the square centre (mm, random direction)", "success rate (%)")
    ax.set_xticks(offsets)
    ax.set_xlim(offsets[0] - 0.2, offsets[-1] + 1.6)
    ax.set_title(f"Robustness to pawn placement (n = {episodes} per point, RL mean ± std over seeds)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return {"offsets_mm": offsets, "episodes": episodes, "base": np.round(base, 1).tolist(), "rl_mean": mean.round(1).tolist(),
            "rl_std": std.round(1).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    current = sorted((common.OUT_DIR / "sac_v2").glob("residual_seed[0-9]"))
    parser.add_argument("--runs", type=Path, nargs="+",
                        default=current or sorted((common.OUT_DIR / "sac").glob("residual_seed[0-9]")))
    parser.add_argument("--out-dir", type=Path, default=common.OUT_DIR / "figures")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base = load(common.OUT_DIR / "eval" / "base_dr.json")
    bc = [r for f in sorted((common.OUT_DIR / "bc").glob("seed*/eval/policy_dr.json")) if (r := load(f))]
    finals = [f for r in args.runs if (f := load(r / "eval" / "policy_dr.json"))]
    curve = learning_curve(args.runs, base, bc, args.out_dir / "learning_curve.png")
    offsets = offset_curve(args.runs, args.out_dir / "offset_robustness.png")

    lines = ["# Results (randomized twin)", "",
             "| Policy | Success | Episodes |", "|---|---|---|"]
    if bc:
        rates = np.array([r["success_mean"] for r in bc]) * 100
        lines.append(f"| Pure BC (MLP), {len(bc)} training seeds | {rates.mean():.1f} % ± {rates.std(ddof=1) if len(rates) > 1 else 0:.1f} | "
                     f"{sum(r['episodes'] for r in bc)} |")
    if base:
        lines.append(f"| Base controller (nearest demo) | {base['success_mean']*100:.1f} % ± {base['success_std']*100:.1f} "
                     f"(over eval seeds) | {base['episodes']} |")
    if finals and len(finals) == len(args.runs):
        rates = np.array([f["success_mean"] for f in finals]) * 100
        lines.append(f"| Base + residual SAC, {len(finals)} training seeds | {rates.mean():.1f} % ± "
                     f"{rates.std(ddof=1) if len(rates) > 1 else 0:.1f} (over training seeds) | "
                     f"{sum(f['episodes'] for f in finals)} |")
        lines += ["", "Per training seed: " + ", ".join(f"{r:.1f} %" for r in rates)]
        lines += ["", "## Failed checks per episode", "", "| Check | Base | Residual SAC (all seeds) |",
                  "|---|---|---|"]
        rl_fail: dict[str, int] = {}
        for f in finals:
            for k, v in f["failed_checks"].items():
                rl_fail[k] = rl_fail.get(k, 0) + v
        for k in sorted(set(rl_fail) | set(base["failed_checks"] if base else {})):
            base_rate = f"{base['failed_checks'].get(k, 0) / base['episodes']:.1%}" if base else "–"
            rl_rate = rl_fail.get(k, 0) / sum(f["episodes"] for f in finals)
            lines.append(f"| {k} | {base_rate} | {rl_rate:.1%} |")
    lines += ["", f"## Learning curve (success %, n = {curve['episodes']} per checkpoint and seed)", "",
              "| Steps | " + " | ".join(f"{s // 1000}k" for s in curve["steps"]) + " |",
              "|---|" + "---|" * len(curve["steps"]),
              "| Mean | " + " | ".join(f"{v:.0f}" for v in curve["mean"]) + " |",
              "| Std | " + " | ".join(f"{v:.0f}" for v in curve["std"]) + " |"]
    if offsets:
        lines += ["", f"## Pawn offset (success %, n = {offsets['episodes']} per point)", "",
                  "| Offset (mm) | " + " | ".join(f"{o:g}" for o in offsets["offsets_mm"]) + " |",
                  "|---|" + "---|" * len(offsets["offsets_mm"]),
                  "| Base | " + " | ".join(f"{v:.0f}" for v in offsets["base"]) + " |",
                  "| Residual SAC | " + " | ".join(f"{m:.0f} ± {s:.0f}" for m, s in
                                                   zip(offsets["rl_mean"], offsets["rl_std"])) + " |"]
    (args.out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nfigures -> {args.out_dir}")


if __name__ == "__main__":
    main()
