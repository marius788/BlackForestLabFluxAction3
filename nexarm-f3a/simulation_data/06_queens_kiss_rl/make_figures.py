"""Report figures for the Queens Kiss Vision-RL run of 2026-12-16 (reads ./data, writes PNGs next to this file).

Run from nexarm-f3a:
    uv run --offline --project plugin --no-sync python simulation_data/06_queens_kiss_rl/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEEDS = (0, 1, 2)

# Validated reference palette (dataviz skill): slot 1 blue, slot 2 orange; outcome hues slots 3-5.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOME_COLORS = {"success": "#00b894", "phase1": "#f2a600", "box": "#ee7fac", "other": "#cfcfcf"}
OUTCOME_LABELS = {
    "success": "success",
    "phase1": "phase 1 failed (queen not upright on e5 / king not knocked over)",
    "box": "phase 2 failed (king not in box)",
    "other": "only board penetration / bystander moved",
}
PHASE1_CHECKS = {"queen_grasp", "queen_lift", "king_toppled", "queen_on_e5"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def per_seed_figure():
    bc = [load(DATA / f"qk_bc/seed{s}/bc_eval.json")["summary"] for s in SEEDS]
    bc_lines = {"succ": np.mean([b["success"] for b in bc]), "phase1": np.mean([b["phase1"] for b in bc])}
    methods = (("sac", "Vision-BC -> Vision-SAC", BLUE), ("residual", "Vision-Residual-SAC", ORANGE))
    rows = (("succ", "success rate (%)"), ("phase1", "phase-1 rate (%)"))
    dashes = ("-", "--", ":")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), sharex=True, sharey=True)
    for c, (key, title, color) in enumerate(methods):
        for r, (metric, ylabel) in enumerate(rows):
            ax = axes[r, c]
            style(ax)
            ax.axhline(100 * bc_lines[metric], color=GREY, ls="--", lw=1.2)
            ax.text(3, 100 * bc_lines[metric] + 2.5, "Vision-BC", color=TEXT2, fontsize=8.5, va="bottom")
            ends = []
            for s in SEEDS:
                h = load(DATA / f"qk_{key}/seed{s}/hist.json")
                x = np.asarray(h["steps"]) / 1000
                y = 100 * np.asarray(h[metric])
                ax.plot(x, y, dashes[s], color=color, lw=1.6)
                ends.append([y[-1], s])
            ends.sort()
            for i in range(1, len(ends)):  # keep end labels at least 6 points apart
                ends[i][0] = max(ends[i][0], ends[i - 1][0] + 6)
            for y_end, s in ends:
                ax.text(303, y_end, f"seed {s} {dashes[s]}", color=TEXT2, fontsize=8.5, va="center")
            ax.set_ylim(-3, 103)
            ax.set_xlim(0, 300)
            if r == 0:
                ax.set_title(title, color=TEXT, fontsize=11, loc="left")
            if c == 0:
                ax.set_ylabel(ylabel, color=TEXT2, fontsize=10)
            if r == 1:
                ax.set_xlabel("environment steps (thousands, 10 Hz)", color=TEXT2, fontsize=10)
    fig.suptitle("Queens Kiss: per-seed evaluation (50 fixed randomized episodes per point); "
                 "dashed grey line = Vision-BC mean", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.98, 0.96))
    out = HERE / "qk_per_seed.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def classify(ep: dict) -> str:
    if ep["success"]:
        return "success"
    failed = set(ep["failed"].split())
    if failed & PHASE1_CHECKS:
        return "phase1"
    if "king_in_box" in failed:
        return "box"
    return "other"


def outcome_counts(paths):
    counts = dict.fromkeys(OUTCOME_COLORS, 0)
    for p in paths:
        for ep in load(p)["episodes"]:
            counts[classify(ep)] += 1
    return counts


def outcome_figure():
    bars = (
        ("Residual base controller alone\n(residual = 0, before training)",
         [DATA / f"qk_residual/seed{s}/step_000000_eval.json" for s in SEEDS]),
        ("Vision-BC", [DATA / f"qk_bc/seed{s}/bc_eval.json" for s in SEEDS]),
        ("Vision-BC -> Vision-SAC\n(300k steps)", [DATA / f"qk_sac/seed{s}/step_300000_eval.json" for s in SEEDS]),
        ("Vision-Residual-SAC\n(300k steps)", [DATA / f"qk_residual/seed{s}/step_300000_eval.json" for s in SEEDS]),
    )
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=9.5, length=0)
    y = np.arange(len(bars))[::-1]
    summary = {}
    for yi, (label, paths) in zip(y, bars):
        counts = outcome_counts(paths)
        n = sum(counts.values())
        summary[label.replace("\n", " ")] = {**counts, "n": n}
        left = 0.0
        for k, color in OUTCOME_COLORS.items():
            w = 100 * counts[k] / n
            if w <= 0:
                continue
            ax.barh(yi, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=2)
            if w >= 5:
                ax.text(left + w / 2, yi, f"{w:.0f} %", ha="center", va="center", fontsize=9.5, color=TEXT)
            left += w
        ax.text(101, yi, f"n = {n}", va="center", fontsize=9, color=TEXT2)
    ax.set_yticks(y, [b[0] for b in bars], color=TEXT)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    used = [k for k in OUTCOME_COLORS if any(v[k] for v in summary.values())]
    handles = [plt.Rectangle((0, 0), 1, 1, color=OUTCOME_COLORS[k]) for k in used]
    ax.legend(handles, [OUTCOME_LABELS[k] for k in used], ncol=len(used), frameon=False, fontsize=9,
              loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("Outcome of the evaluation episodes, pooled over 3 seeds x 50 fixed randomized episodes "
                 "(first failed stage)", color=TEXT, fontsize=11, loc="left", pad=30)
    fig.tight_layout()
    out = HERE / "qk_outcomes.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    (DATA / "qk_outcomes.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return out, summary


def gif_frames(path: Path, fractions):
    im = Image.open(path)
    frames = []
    for f in fractions:
        im.seek(min(im.n_frames - 1, int(round(f * (im.n_frames - 1)))))
        frames.append(im.convert("RGB"))
    return frames


def keyframe_sheet(gif: Path, out: Path, fractions=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), cols=2):
    frames = gif_frames(gif, fractions)
    w, h = frames[0].size
    gap = 6
    rows = int(np.ceil(len(frames) / cols))
    sheet = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), "white")
    for i, fr in enumerate(frames):
        sheet.paste(fr, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    sheet.save(out)
    return out


def end_frame(gif: Path, out: Path):
    frame = gif_frames(gif, (1.0,))[0]
    ImageDraw.Draw(frame)
    frame.save(out)
    return out


def main():
    print(per_seed_figure())
    out, summary = outcome_figure()
    print(out)
    print(json.dumps(summary, indent=1))
    print(keyframe_sheet(HERE / "qk_bc_vs_residual_seed0.gif", HERE / "qk_bc_vs_residual_keyframes.png",
                         fractions=(0.0, 0.25, 0.45, 0.6, 0.8, 1.0), cols=1))
    print(end_frame(HERE / "qk_bc_vs_sac_seed0.gif", HERE / "qk_bc_vs_sac_end.png"))


if __name__ == "__main__":
    main()
