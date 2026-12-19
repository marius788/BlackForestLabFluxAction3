"""Results and figures of the Queens Kiss model-2 run (phase 2: pick up the lying King and toss it into the box).

Run 2026-12-19 on sztu-gpu, Slurm jobs 407 (base sweep), 408_0-4 (residual SAC, trained with King measurement
error up to 12 mm / 35 deg) and 409_0-2 (ablation: trained without measurement error); 2M steps each, scripted
toss, physics f8c607a. Every job ends with a sweep of its final policy and of its best training checkpoint on
200 fresh scenarios (eval seed 9100) at four fixed measurement errors. Run from nexarm-f3a:

    # 1) fetch: every JSON, policy and checkpoint (no replay buffers; .pt only if missing here)
    #    -> outputs/experiments/2026-12-19_qk_model2, small JSONs -> ./data
    uv run --offline --project plugin --no-sync python simulation_data/08_queens_kiss_model2/make_figures.py fetch
    #    the random-gripper-delay run (jobs 422_0-4) goes to its own experiment folder:
    uv run --offline --project plugin --no-sync python simulation_data/08_queens_kiss_model2/make_figures.py fetch \
        --runs qk_p2_griprand --dest outputs/experiments/2026-12-19_qk_model2_griprand
    # 2) figures + qk_p2_results.md
    uv run --project plugin --no-sync --with matplotlib python simulation_data/08_queens_kiss_model2/make_figures.py figures

Works with partial results (a seed whose sweep is missing is left out of the sweep figure and listed).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                                   # nexarm-f3a
REMOTE_RL = "/data/keckmarius/queens_kiss/nexarm-f3a/outputs/rl"
LOCAL_RL = REPO / "outputs" / "experiments" / "2026-12-19_qk_model2"
RUN_DIRS = ("qk_p2_base", "qk_p2_residual", "qk_p2_residual_nonoise")
SSH = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
FAMILIES = {"noise": "qk_p2_residual", "nonoise": "qk_p2_residual_nonoise"}
LEVELS = ("0mm_0deg", "5mm_10deg", "5mm_25deg", "10mm_35deg")
LEVEL_LABELS = ("0 mm / 0°", "5 mm / 10°", "5 mm / 25°", "10 mm / 35°")

# Validated reference palette (dataviz skill), as in the V1/V2 figures; the base is context grey.
BLUE, ORANGE, BASE_GREY = "#257de0", "#f47230", "#9a9a9a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"base": BASE_GREY, "noise": ORANGE, "nonoise": BLUE}
NAMES = {"base": "base without RL (scripted pick-up and toss)",
         "noise": "residual SAC, trained with measurement error (5 seeds)",
         "nonoise": "residual SAC, trained without measurement error (3 seeds)"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ fetch
def fetch(host: str = "sztu-gpu", runs: tuple[str, ...] = RUN_DIRS, dest: Path = LOCAL_RL) -> None:
    """Mirror the run folders into dest: every JSON (refreshed from the server) and every policy/checkpoint
    .pt that is not here yet. Replay buffers and demo caches are never fetched."""
    dest.mkdir(parents=True, exist_ok=True)
    ssh = str(SSH) if SSH.exists() else "ssh"
    listing = subprocess.run(
        [ssh, host, f"cd {REMOTE_RL} && find {' '.join(runs)} -type f \\( -name '*.json' -o -name '*.pt' \\)"],
        capture_output=True, text=True, check=True).stdout.split()
    want = [p for p in listing if p.endswith(".json") or not (dest / p).is_file()]
    if want:
        with subprocess.Popen([ssh, host, f"cd {REMOTE_RL} && tar -czf - -T -"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            def feed():          # in a thread: a long file list must not block on the full stdout pipe
                proc.stdin.write(("\n".join(want) + "\n").encode())
                proc.stdin.close()
            writer = threading.Thread(target=feed)
            writer.start()
            with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
                tf.extractall(dest, filter="data")
            writer.join()
        if proc.returncode:
            raise SystemExit(f"ssh/tar failed with exit code {proc.returncode}")
    print(f"fetched {len(want)} of {len(listing)} files -> {dest}")
    if dest.resolve() == LOCAL_RL.resolve():
        copy_data(LOCAL_RL)
        print(f"copied  -> {HERE / 'data'}")


def copy_data(src: Path, data: Path = HERE / "data") -> None:
    """Small JSONs only: base sweep, per seed args/hist/demos, final and best-checkpoint sweeps."""
    data.mkdir(parents=True, exist_ok=True)
    if (src / "qk_p2_base" / "sweep200.json").is_file():
        shutil.copy2(src / "qk_p2_base" / "sweep200.json", data / "base_sweep200.json")
    for fam in FAMILIES.values():
        for run in sorted((src / fam).glob("seed*")):
            dst = data / fam / run.name
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("args.json", "hist.json", "demos.json", "policy_sweep200.json"):
                if (run / name).is_file():
                    shutil.copy2(run / name, dst / name)
            for f in (run / "ckpt").glob("step_*_sweep200.json"):
                shutil.copy2(f, dst / f.name)


# ------------------------------------------------------------------------------------------ data
def sweep_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    lv = load(path)["levels"]
    return {k: lv[k]["summary"] for k in LEVELS if k in lv}


def runs(data: Path, kind: str) -> list[dict]:
    out = []
    for d in sorted((data / FAMILIES[kind]).glob("seed*"), key=lambda p: int(p.name[4:])):
        h = load(d / "hist.json") if (d / "hist.json").is_file() else None
        best = sorted(d.glob("step_*_sweep200.json"))
        out.append({"seed": int(d.name[4:]), "hist": h, "final": sweep_summary(d / "policy_sweep200.json"),
                    "best": sweep_summary(best[0]) if best else None,
                    "best_step": int(best[0].name.split("_")[1]) if best else None})
    return out


def level_stats(rs: list[dict], which: str, key: str = "success"):
    """Mean over seeds and per-seed values for every level; seeds without that sweep are skipped."""
    vals = {lv: [r[which][lv][key] for r in rs if r[which] and lv in r[which]] for lv in LEVELS}
    return {lv: (float(np.mean(v)) if v else math.nan, v) for lv, v in vals.items()}


def window_means(rs: list[dict], width: int = 250_000):
    """Mean training-eval success per step window, over all seeds of a group."""
    acc: dict[int, list[float]] = {}
    for r in rs:
        if not r["hist"]:
            continue
        for s, v in zip(r["hist"]["steps"], r["hist"]["succ"]):
            acc.setdefault(int(s) // width, []).append(v)
    return {k * width: float(np.mean(v)) for k, v in sorted(acc.items())}


# ------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def _smooth(y, k=5):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    pad = np.r_[np.full(k // 2, y[0]), y, np.full(k // 2, y[-1])]
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def learning_curves_figure(data: Path, out: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, kind in zip(axes, ("noise", "nonoise")):
        _style(ax)
        rs = [r for r in runs(data, kind) if r["hist"] and r["hist"]["steps"]]
        start = np.mean([r["hist"]["succ"][0] for r in rs]) if rs else math.nan
        for r in rs:
            x = np.asarray(r["hist"]["steps"]) / 1e6
            ax.plot(x, 100 * _smooth(r["hist"]["succ"]), color=COLORS[kind], lw=1.0, alpha=0.45)
        # mean over the seeds that reached each eval point (a seed that is still running ends early)
        longest = max(rs, key=lambda r: len(r["hist"]["steps"]))
        sm = [_smooth(r["hist"]["succ"]) for r in rs]
        mean = np.array([np.mean([y[i] for y in sm if len(y) > i]) for i in range(len(longest["hist"]["steps"]))])
        x = np.asarray(longest["hist"]["steps"]) / 1e6
        ax.plot(x, 100 * mean, color=COLORS[kind], lw=2.4)
        ax.text(x[-1], 100 * mean[-1] + 4.0, f"mean {100 * mean[-1]:.0f} %", color=TEXT, fontsize=9, ha="right")
        ax.axhline(100 * start, color=BASE_GREY, ls="--", lw=1.2)
        ax.text(1.98, 100 * start - 1.5, f"before RL (step 0): {100 * start:.0f} %", color=TEXT2, fontsize=8.5,
                va="top", ha="right")
        title = ("trained and evaluated with measurement error (12 mm / 35° range)" if kind == "noise"
                 else "trained and evaluated without measurement error")
        running = [r["seed"] for r in rs if len(r["hist"]["steps"]) < len(longest["hist"]["steps"])]
        note = f"\n(seed {', '.join(map(str, running))} still running, ends early)" if running else "\n "
        ax.set_title(f"{title}\n{len(rs)} seeds: thin = one seed, thick = mean (5-eval moving average){note}",
                     color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("environment steps (millions, 10 Hz)", color=TEXT2, fontsize=10)
        ax.set_xlim(0, 2.0)
        ax.set_ylim(40, 100)
    axes[0].set_ylabel("success rate in training evals (%)", color=TEXT2, fontsize=10)
    fig.suptitle("Queens Kiss model 2: learning curves (50 fixed scenarios per eval point)", color=TEXT,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def sweep_figure(data: Path, out: Path, which: str = "final"):
    import matplotlib.pyplot as plt

    base = sweep_summary(data / "base_sweep200.json") or {}
    groups = {"noise": level_stats(runs(data, "noise"), which), "nonoise": level_stats(runs(data, "nonoise"), which)}
    fig, ax = plt.subplots(figsize=(11, 5.8))
    _style(ax)
    xs = np.arange(len(LEVELS))
    w = 0.26
    for i, kind in enumerate(("base", "noise", "nonoise")):
        if kind == "base":
            ys = [100 * base[lv]["success"] if lv in base else math.nan for lv in LEVELS]
            seeds = [[] for _ in LEVELS]
        else:
            ys = [100 * groups[kind][lv][0] for lv in LEVELS]
            seeds = [groups[kind][lv][1] for lv in LEVELS]
        n_seeds = max((len(s) for s in seeds), default=0)
        label = NAMES[kind] if kind == "base" else NAMES[kind].replace(
            f"({5 if kind == 'noise' else 3} seeds)", f"(mean of {n_seeds} seeds; dots = seeds)")
        pos = xs + (i - 1) * (w + 0.02)
        ax.bar(pos, ys, width=w, color=COLORS[kind], label=label, zorder=2)
        for p, s in zip(pos, seeds):
            if s:
                ax.scatter([p] * len(s), [100 * v for v in s], s=14, color="white", edgecolor=TEXT, lw=0.8, zorder=3)
        if kind != "base":
            for p, y, s, lv in zip(pos, ys, seeds, LEVELS):
                if lv in base and not math.isnan(y):
                    d = y - 100 * base[lv]["success"]
                    top = max([y] + [100 * v for v in s])
                    ax.text(p, top + 2.0, f"{d:+.0f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(xs, [f"measurement error\n{t}" for t in LEVEL_LABELS], color=TEXT2)
    ax.set_ylabel("success rate (%), 200 fresh scenarios", color=TEXT2, fontsize=10)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=9, ncol=1)
    what = "final policies" if which == "final" else "best training checkpoints"
    ax.set_title(f"Queens Kiss model 2: before vs after RL ({what}); numbers = change vs. base in points",
                 color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def breakdown_figure(data: Path, out: Path):
    """Where the gain comes from: King picked up, and King in the box given it was picked up."""
    import matplotlib.pyplot as plt

    base = sweep_summary(data / "base_sweep200.json") or {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, key, title in zip(axes, ("lifted", "in_box_given_lifted"),
                              ("King picked up", "King in the box, given it was picked up")):
        _style(ax)
        xs = np.arange(len(LEVELS))
        for kind, marker in (("base", "s"), ("noise", "o"), ("nonoise", "D")):
            if kind == "base":
                ys = [100 * base[lv][key] if lv in base else math.nan for lv in LEVELS]
            else:
                st = level_stats(runs(data, kind), "final", key)
                ys = [100 * st[lv][0] for lv in LEVELS]
            ax.plot(xs, ys, color=COLORS[kind], lw=2, marker=marker, ms=8, label=NAMES[kind].split(" (")[0],
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xticks(xs, LEVEL_LABELS, color=TEXT2)
        ax.set_xlabel("measurement error of the King pose", color=TEXT2, fontsize=10)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_ylim(50, 100)
    axes[0].set_ylabel("rate (%), 200 fresh scenarios, final policies", color=TEXT2, fontsize=10)
    axes[1].legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Queens Kiss model 2: where the success comes from", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------ report
def results_md(data: Path, out: Path) -> str:
    base = sweep_summary(data / "base_sweep200.json") or {}
    lines = ["# Queens Kiss model 2: results", "",
             "Success rate on 200 fresh scenarios (eval seed 9100) per fixed King measurement error.", "",
             "| | " + " | ".join(LEVEL_LABELS) + " |", "|---|" + "---|" * len(LEVELS)]
    lines.append("| base without RL | " + " | ".join(f"{100 * base[lv]['success']:.1f} %" if lv in base else "–"
                                                    for lv in LEVELS) + " |")
    missing = []
    for kind in ("noise", "nonoise"):
        rs = runs(data, kind)
        for which in ("final", "best"):
            st = level_stats(rs, which)
            n = max(len(st[lv][1]) for lv in LEVELS)
            cells = []
            for lv in LEVELS:
                m, v = st[lv]
                cells.append("–" if math.isnan(m) else f"{100 * m:.1f} % ({100 * min(v):.0f}-{100 * max(v):.0f})")
            lines.append(f"| {NAMES[kind].split(' (')[0]}, {which} ({n} seeds) | " + " | ".join(cells) + " |")
        for r in rs:
            for which in ("final", "best"):
                if not r[which]:
                    missing.append(f"{FAMILIES[kind]}/seed{r['seed']} {which}")
    lines += ["", "Brackets: range over seeds. 'best' = training checkpoint with the highest 50-scenario training eval.",
              "", "## Learning curve (mean training-eval success per 250k-step window, all seeds)", "",
              "| steps | trained with measurement error | trained without |", "|---|---|---|"]
    wn, wo = window_means(runs(data, "noise")), window_means(runs(data, "nonoise"))
    for k in sorted(set(wn) | set(wo)):
        f = lambda d: f"{100 * d[k]:.1f} %" if k in d else "–"  # noqa: E731
        lines.append(f"| {k / 1e6:.2f}-{(k + 250_000) / 1e6:.2f} M | {f(wn)} | {f(wo)} |")
    if missing:
        lines += ["", "Missing sweeps: " + ", ".join(missing)]
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    return text


def figures(data: Path, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    made = [learning_curves_figure(data, out_dir / "qk_p2_learning_curves.png"),
            sweep_figure(data, out_dir / "qk_p2_before_after.png", "final"),
            sweep_figure(data, out_dir / "qk_p2_before_after_best.png", "best"),
            breakdown_figure(data, out_dir / "qk_p2_breakdown.png")]
    print(results_md(data, out_dir / "qk_p2_results.md"))
    for p in made:
        print(f"-> {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--host", default="sztu-gpu")
    f.add_argument("--runs", nargs="+", default=list(RUN_DIRS), help="server run folders under outputs/rl")
    f.add_argument("--dest", type=Path, default=LOCAL_RL, help="local experiment folder (relative: to nexarm-f3a)")
    sub.add_parser("figures")
    args = ap.parse_args()
    if args.cmd == "fetch":
        dest = args.dest if args.dest.is_absolute() else REPO / args.dest
        fetch(args.host, tuple(args.runs), dest)
    else:
        figures(HERE / "data", HERE)


if __name__ == "__main__":
    main()
