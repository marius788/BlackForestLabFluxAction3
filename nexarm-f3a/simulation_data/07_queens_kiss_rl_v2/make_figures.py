"""Results, figures and hypothesis check for the Queens Kiss V2 run (2026-12-17, Slurm jobs 338-345, 354, 355).

Main comparison at 300k steps. Extra runs (shown separately, outside the pre-registered hypotheses):
residual seeds 4-6 trained to 600k (job 355; their 300k checkpoint counts in the main comparison) and the
SAC anchor ablation (job 354, BC anchor 1.0 -> 0.5 instead of 1.0 -> 0.1, outputs/rl/ablation_sac_anchor05).

Plan and hypotheses: ../Queens_Kiss_Training_V2.md. Run from nexarm-f3a:

    # 1) fetch: server outputs/rl -> outputs/experiments/2026-12-17_qk_v2_vision_rl (everything but demo/replay
    #    .npz; loose result files sorted into results/ and gifs/), small JSONs -> ./data
    uv run --offline --project plugin --no-sync python simulation_data/07_queens_kiss_rl_v2/make_figures.py fetch
    # 2) figures + qk_v2_results.md (matplotlib needs the online uv resolve)
    uv run --project plugin --no-sync --with matplotlib python simulation_data/07_queens_kiss_rl_v2/make_figures.py figures

Works with partial results (first wave: residual seeds 0-3 only); rerun both steps after the last job.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                                   # nexarm-f3a
V1_DATA = HERE.parent / "06_queens_kiss_rl" / "data"
REMOTE_RL = "/data/keckmarius/queens_kiss/nexarm-f3a/outputs/rl"
LOCAL_RL = REPO / "outputs" / "experiments" / "2026-12-17_qk_v2_vision_rl"
SSH = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
N_FRESH = 200
MAX_STEP = 300_000            # main comparison; longer residual seeds (600k) are cut here and shown separately
ABLATION = "ablation_sac_anchor05"   # BC -> SAC with the BC anchor decaying only to 0.5 (jobs 354)
GREEN = "#00b894"

# Validated reference palette (dataviz skill), same as the V1 figures.
BLUE, ORANGE, GREY, LIGHT = "#257de0", "#f47230", "#666666", "#cfcfcf"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOME_COLORS = {"success": "#00b894", "phase1": "#f2a600", "box": "#ee7fac", "other": LIGHT}
OUTCOME_LABELS = {
    "success": "success",
    "phase1": "phase 1 failed (queen not upright on e5 / king not knocked over)",
    "box": "phase 2 failed (king not in box)",
    "other": "only board penetration / bystander moved",
}
PHASE1_CHECKS = {"queen_grasp", "queen_lift", "king_toppled", "queen_on_e5"}
SEED_DASHES = ("-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)))
METHOD_NAMES = {"bc": "Vision-BC", "sac": "Vision-BC -> Vision-SAC", "residual": "Vision-Residual-SAC"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ fetch
def fetch(host: str = "sztu-gpu") -> None:
    """Stream the server results into LOCAL_RL and copy the small JSONs/images used here."""
    LOCAL_RL.mkdir(parents=True, exist_ok=True)
    ssh = str(SSH) if SSH.exists() else "ssh"
    remote = (f"cd {REMOTE_RL} && tar --exclude='*.npz' --exclude='online_replay*' --exclude='qk_smoke' "
              "-czf - qk_* ablation_*")
    with subprocess.Popen([ssh, host, remote], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
            tf.extractall(LOCAL_RL, filter="data")
    if proc.returncode:
        raise SystemExit(f"ssh/tar failed with exit code {proc.returncode}")
    tidy(LOCAL_RL)
    copy_data(LOCAL_RL)
    print(f"fetched -> {LOCAL_RL}\ncopied  -> {HERE / 'data'}")


def tidy(root: Path) -> None:
    """Experiment-folder layout: loose top-level GIFs -> gifs/, other loose result files -> results/."""
    for f in [p for p in root.iterdir() if p.is_file()]:
        sub = root / ("gifs" if f.suffix == ".gif" else "results")
        sub.mkdir(exist_ok=True)
        f.replace(sub / f.name)           # a fresh server copy of the same result file


def _find(src: Path, name: str) -> Path:
    """A top-level result file: in results/ or gifs/ (experiment layout) or loose in src (server layout)."""
    for p in (src / "results" / name, src / "gifs" / name):
        if p.is_file():
            return p
    return src / name


def copy_data(src: Path, data: Path = HERE / "data", img_dir: Path = HERE) -> None:
    """Flat V1-style layout: data/qk_<kind>/seed<k>/{args,hist,bc_eval,policy_eval200,step_*_eval*}.json."""
    data.mkdir(parents=True, exist_ok=True)
    for name in ("qk_demos_vision.json", "qk_demos_residual.json", "qk_track_screen.json", "qk_results.json",
                 "qk_results.md", "qk_reeval.json", "qk_reeval.md"):
        if _find(src, name).is_file():
            shutil.copy2(_find(src, name), data / name)
    for family in [f"qk_{k}" for k in METHOD_NAMES] + [ABLATION]:
        for run in sorted((src / family).glob("seed*")):
            dst = data / family / run.name
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("args.json", "hist.json", "bc_hist.json", "bc_eval.json", f"policy_eval{N_FRESH}.json"):
                if (run / name).is_file():
                    shutil.copy2(run / name, dst / name)
            ckpt = run / "ckpt"
            fixed = sorted(ckpt.glob("step_*_eval.json"))
            fresh = sorted(ckpt.glob(f"step_*_eval{N_FRESH}.json"))
            keep = set(fixed[:1] + fixed[-1:] + fresh + [ckpt / f"step_{MAX_STEP:06d}_eval.json"])
            keep |= {ckpt / f.name.replace(f"_eval{N_FRESH}", "_eval") for f in fresh}   # fixed score of the best
            for f in keep:
                if f.is_file():
                    shutil.copy2(f, dst / f.name)
    for pattern in ("qk_learning_curves.png", "qk_bc_vs_sac_seed*.gif", "qk_bc_vs_residual_seed*.gif"):
        for f in [*src.glob(pattern), *(src / "results").glob(pattern), *(src / "gifs").glob(pattern)]:
            if not f.stem.endswith(("_bc", "_sac", "_residual")):
                shutil.copy2(f, img_dir / f.name)


# ------------------------------------------------------------------------------------------ data access
class Runs:
    """All seeds of one method in a data dir (V1 and V2 share the layout)."""

    def __init__(self, data: Path, kind: str, family: str | None = None, max_step: int | None = MAX_STEP):
        self.kind = kind
        self.max_step = max_step
        root = data / (family or f"qk_{kind}")
        self.dirs = sorted((p for p in root.glob("seed*") if (p / "args.json").is_file()),
                           key=lambda p: int(p.name.removeprefix("seed")))

    def __len__(self):
        return len(self.dirs)

    def seed(self, d: Path) -> int:
        return int(d.name.removeprefix("seed"))

    def hist(self, d: Path, full: bool = False) -> dict | None:
        """Training-eval history, cut at max_step unless full (long runs keep going to 600k)."""
        if self.kind == "bc" or not (d / "hist.json").is_file():
            return None
        h = load(d / "hist.json")
        if full or self.max_step is None:
            return h
        n = sum(1 for st in h["steps"] if st <= self.max_step)
        return {k: (v[:n] if isinstance(v, list) and len(v) == len(h["steps"]) else v) for k, v in h.items()}

    def is_long(self, d: Path) -> bool:
        h = self.hist(d, full=True)
        return bool(h and self.max_step and h["steps"] and h["steps"][-1] > self.max_step)

    def fixed_final(self, d: Path) -> float | None:
        """Success of the final policy on the 50 fixed training-eval scenarios (eval seed 7000)."""
        if self.kind == "bc":
            return load(d / "bc_eval.json")["summary"]["success"] if (d / "bc_eval.json").is_file() else None
        h = self.hist(d)
        return h["succ"][-1] if h and h["succ"] else None

    def last5(self, d: Path) -> float | None:
        if self.kind == "bc":
            return self.fixed_final(d)
        h = self.hist(d)
        return float(np.mean(h["succ"][-5:])) if h and len(h["succ"]) >= 5 else None

    def best(self, d: Path) -> tuple[int, float] | None:
        h = self.hist(d)
        if not h or not h["succ"]:
            return None
        i = int(np.argmax(h["succ"]))
        return int(h["steps"][i]), float(h["succ"][i])

    def fresh(self, d: Path, which: str = "final") -> dict | None:
        """Summary of the fresh-scenario re-evaluation (eval seed 9000) of the final or best policy."""
        if which == "final":
            f = d / (f"step_{self.max_step:06d}_eval{N_FRESH}.json" if self.is_long(d) else f"policy_eval{N_FRESH}.json")
        elif which == "end":                       # the policy at the end of a long run
            f = d / f"policy_eval{N_FRESH}.json"
        else:
            b = self.best(d)
            f = d / f"step_{b[0]:06d}_eval{N_FRESH}.json" if b else None
        return load(f)["summary"] if f is not None and f.is_file() else None

    def complete(self, steps: int = 300_000) -> list[Path]:
        if self.kind == "bc":
            return [d for d in self.dirs if (d / "bc_eval.json").is_file()]
        return [d for d in self.dirs if (h := self.hist(d)) and h["steps"] and h["steps"][-1] >= steps]


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (math.nan, math.nan, 0)


def pct(m, s=None, n=None):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "–"
    txt = f"{100 * m:.0f} %"
    if s is not None and n and n > 1:
        txt = f"{100 * m:.0f} ± {100 * s:.0f} %"
    return txt


def two_prop(k1, n1, k2, n2):
    """Two-sided two-proportion z-test (pooled)."""
    if not (n1 and n2):
        return math.nan, math.nan
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return math.nan, math.nan
    z = (k1 / n1 - k2 / n2) / se
    return z, 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def pooled_fresh(runs: Runs, which="final"):
    k = n = 0
    for d in runs.dirs:
        s = runs.fresh(d, which)
        if s:
            k += round(s["success"] * s["episodes"])
            n += s["episodes"]
    return k, n


# ------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def per_seed_figure(data: Path, out: Path):
    import matplotlib.pyplot as plt

    bc = Runs(data, "bc")
    bc_succ = mean_std([bc.fixed_final(d) for d in bc.dirs])[0]
    bc_p1 = mean_std([load(d / "bc_eval.json")["summary"]["phase1"] for d in bc.complete()])[0]
    methods = (("sac", BLUE), ("residual", ORANGE))
    rows = (("succ", "success rate (%)", bc_succ), ("phase1", "phase-1 rate (%)", bc_p1))
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, sharey=True)
    for c, (kind, color) in enumerate(methods):
        runs = Runs(data, kind)
        release = None
        for r, (metric, ylabel, bc_line) in enumerate(rows):
            ax = axes[r, c]
            _style(ax)
            if not math.isnan(bc_line):
                ax.axhline(100 * bc_line, color=GREY, ls="--", lw=1.2)
                ax.text(3, 100 * bc_line + 2.5, "Vision-BC", color=TEXT2, fontsize=8.5, va="bottom")
            if kind == "sac" and runs.dirs:
                a = load(runs.dirs[0] / "args.json")
                release = int(a.get("actor_delay", 0)) // max(1, int(a.get("utd", 1)))
                end = release + int(a.get("bc_reg_steps", 0) or 0)
                if float(a.get("bc_reg", 0) or 0) > 0:
                    ax.axvspan(release / 1000, end / 1000, color=GRID, alpha=0.6, lw=0)
                    if r == 0:
                        ax.text((release + end) / 2000, 99, "BC anchor 1.0 -> 0.1", ha="center", va="top",
                                fontsize=8, color=TEXT2)
                ax.axvline(release / 1000, color=GREY, lw=1, ls=":")
            ends = []
            for d in runs.dirs:
                h = runs.hist(d)
                if not h or not h["steps"]:
                    continue
                s = runs.seed(d)
                x = np.asarray(h["steps"]) / 1000
                y = 100 * np.asarray(h[metric])
                ax.plot(x, y, linestyle=SEED_DASHES[s % len(SEED_DASHES)], color=color, lw=1.5)
                ends.append([float(y[-1]), s, float(x[-1])])
            ends.sort()
            for i in range(1, len(ends)):
                ends[i][0] = max(ends[i][0], ends[i - 1][0] + 6)
            for y_end, s, x_end in ends:
                ax.text(x_end + 3, y_end, f"seed {s}", color=TEXT2, fontsize=8.5, va="center")
            ax.set_ylim(-3, 103)
            ax.set_xlim(0, 330)
            if r == 0:
                ax.set_title(f"{METHOD_NAMES[kind]} ({len(runs)} seeds)", color=TEXT, fontsize=11, loc="left")
            if c == 0:
                ax.set_ylabel(ylabel, color=TEXT2, fontsize=10)
            if r == 1:
                ax.set_xlabel("environment steps (thousands, 10 Hz)", color=TEXT2, fontsize=10)
    fig.suptitle("Queens Kiss V2: per-seed evaluation (50 fixed randomized scenarios per point); "
                 "dashed grey = Vision-BC mean, dotted = SAC actor release", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.98, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def classify(ep: dict) -> str:
    if ep["success"]:
        return "success"
    failed = set((ep.get("failed") or "").split())
    if failed & PHASE1_CHECKS:
        return "phase1"
    if "king_in_box" in failed:
        return "box"
    return "other"


def outcome_figure(data: Path, out: Path):
    import matplotlib.pyplot as plt

    def files(kind, fresh_name, fixed_name):
        runs = Runs(data, kind)
        done = runs.complete()
        fr = []
        for d in done:
            name = f"step_{MAX_STEP:06d}_eval{N_FRESH}.json" if runs.is_long(d) else fresh_name
            if (d / name).is_file():
                fr.append(d / name)
        if fr and len(fr) == len(done):
            return fr, f"{N_FRESH} fresh scenarios"
        return [d / fixed_name for d in done if (d / fixed_name).is_file()], "50 fixed scenarios"

    fresh = f"policy_eval{N_FRESH}.json"
    bars = []
    base = [d / "step_000000_eval.json" for d in Runs(data, "residual").dirs if (d / "step_000000_eval.json").is_file()]
    bars.append(("Residual base controller alone\n(residual = 0, before training)", base, "50 fixed scenarios"))
    bars.append(("Vision-BC", *files("bc", fresh, "bc_eval.json")))
    bars.append(("Vision-BC -> Vision-SAC\n(final, 300k steps)", *files("sac", fresh, "step_300000_eval.json")))
    bars.append(("Vision-Residual-SAC\n(final, 300k steps)", *files("residual", fresh, "step_300000_eval.json")))
    bars = [b for b in bars if b[1]]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=9.5, length=0)
    y = np.arange(len(bars))[::-1]
    summary = {}
    for yi, (label, paths, scen) in zip(y, bars):
        counts = dict.fromkeys(OUTCOME_COLORS, 0)
        for p in paths:
            for ep in load(p)["episodes"]:
                counts[classify(ep)] += 1
        n = sum(counts.values())
        if not n:                                   # eval file without per-episode records
            continue
        summary[label.replace("\n", " ")] = {**counts, "n": n, "scenarios": scen, "seeds": len(paths)}
        left = 0.0
        for k, color in OUTCOME_COLORS.items():
            w = 100 * counts[k] / n
            if w <= 0:
                continue
            ax.barh(yi, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=2)
            if w >= 5:
                ax.text(left + w / 2, yi, f"{w:.0f} %", ha="center", va="center", fontsize=9.5, color=TEXT)
            left += w
        kind_txt = "fresh" if scen.startswith(str(N_FRESH)) else "fixed"
        ax.text(101, yi, f"n = {n}\n{len(paths)} seeds x {n // max(1, len(paths))} {kind_txt}", va="center",
                fontsize=8.5, color=TEXT2)
    ax.set_yticks(y, [b[0] for b in bars], color=TEXT)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    used = [k for k in OUTCOME_COLORS if any(v[k] for v in summary.values())]
    handles = [plt.Rectangle((0, 0), 1, 1, color=OUTCOME_COLORS[k]) for k in used]
    ncol = len(used) if len(used) <= 3 else 2
    ax.legend(handles, [OUTCOME_LABELS[k] for k in used], ncol=ncol, frameon=False, fontsize=9,
              loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("Queens Kiss V2: outcome per evaluation episode, pooled over seeds (first failed stage)",
                 color=TEXT, fontsize=11, loc="left", pad=30 if ncol == len(used) else 46)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out, summary


def fixed_vs_fresh_figure(data: Path, out: Path):
    """Dumbbell: score on the 50 fixed training-eval scenarios vs the fresh re-evaluation."""
    import matplotlib.pyplot as plt

    rows = []
    for kind, which in (("bc", "final"), ("sac", "final"), ("sac", "best"), ("residual", "final"),
                        ("residual", "best")):
        runs = Runs(data, kind)
        fixed, fresh = [], []
        for d in runs.dirs:
            fr = runs.fresh(d, which)
            if fr is None:
                continue
            fixed.append(runs.fixed_final(d) if which == "final" else runs.best(d)[1])
            fresh.append(fr["success"])
        if fresh:
            rows.append((f"{METHOD_NAMES[kind]} - {which}", float(np.mean(fixed)), float(np.mean(fresh)), len(fresh)))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(rows) + 1.6))
    _style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    y = np.arange(len(rows))[::-1]
    for yi, (label, fx, fr, n) in zip(y, rows):
        ax.plot([100 * fx, 100 * fr], [yi, yi], color=LIGHT, lw=3, zorder=1)
        ax.scatter(100 * fx, yi, s=70, facecolor="white", edgecolor=GREY, lw=2, zorder=2)
        ax.scatter(100 * fr, yi, s=70, color=BLUE, edgecolor="white", lw=2, zorder=3)
        ax.text(100 * max(fx, fr) + 2.5, yi, f"{100 * fx:.0f} -> {100 * fr:.0f} %  ({n} seeds)", va="center",
                fontsize=9, color=TEXT2)
    ax.set_yticks(y, [r[0] for r in rows], color=TEXT)
    ax.set_xlim(0, 115)
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    h1 = ax.scatter([], [], s=70, facecolor="white", edgecolor=GREY, lw=2)
    h2 = ax.scatter([], [], s=70, color=BLUE)
    ax.legend([h1, h2], ["50 fixed training-eval scenarios (seed 7000)", f"{N_FRESH} fresh scenarios (seed 9000)"],
              frameon=False, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("Success rate (mean over seeds): does it hold on scenarios never used for selection?",
                 color=TEXT, fontsize=11, loc="left", pad=26)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def v1_vs_v2_figure(data: Path, out: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    _style(ax)
    ax.grid(False, axis="x")
    x = np.arange(3)
    width = 0.36
    for j, (label, root, color) in enumerate((("V1 (16.12., before calibration, 20 tracks)", V1_DATA, LIGHT),
                                              ("V2 (17.12., calibrated physics, 68 tracks)", data, BLUE))):
        for i, kind in enumerate(("bc", "sac", "residual")):
            runs = Runs(root, kind)
            vals = [runs.last5(d) for d in runs.complete()]
            m, s, n = mean_std(vals)
            if not n:
                continue
            xi = x[i] + (j - 0.5) * width
            ax.bar(xi, 100 * m, width, color=color, edgecolor="white", lw=2, label=label if i == 0 else None)
            ax.scatter(np.full(n, xi), 100 * np.asarray([v for v in vals if v is not None]), s=14, color=TEXT,
                       zorder=3)
            top = max([m] + [v for v in vals if v is not None])
            ax.text(xi, 100 * top + 2.5, f"{100 * m:.0f} %", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, ["Vision-BC\n(final)", "Vision-BC -> Vision-SAC\n(mean of last 5 evals)",
                      "Vision-Residual-SAC\n(mean of last 5 evals)"], color=TEXT)
    ax.set_ylim(0, 110)
    ax.set_ylabel("success rate (%), 50 fixed scenarios", color=TEXT2, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("V1 vs V2 (dots = seeds). Physics, tracks and horizon changed: compare methods within a run",
                 color=TEXT, fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def extra_runs_figure(data: Path, out: Path):
    """Left: residual seeds trained to 600k. Right: BC -> SAC (anchor 1.0 -> 0.1) vs the ablation (1.0 -> 0.5)."""
    import matplotlib.pyplot as plt

    res = Runs(data, "residual", max_step=None)
    long_runs = [d for d in res.dirs if Runs(data, "residual").is_long(d)]
    abl = Runs(data, "sac", family=ABLATION)
    if not long_runs and not abl.dirs:
        return None
    bc = Runs(data, "bc")
    bc_succ = mean_std([bc.fixed_final(d) for d in bc.dirs])[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax in axes:
        _style(ax)
        if not math.isnan(bc_succ):
            ax.axhline(100 * bc_succ, color=GREY, ls="--", lw=1.2)
            ax.text(3, 100 * bc_succ + 2.5, "Vision-BC", color=TEXT2, fontsize=8.5, va="bottom")
        ax.set_ylim(-3, 103)
        ax.set_xlabel("environment steps (thousands, 10 Hz)", color=TEXT2, fontsize=10)
    ax = axes[0]
    labels = []
    for d in long_runs:
        h = res.hist(d, full=True)
        ax.plot(np.asarray(h["steps"]) / 1000, 100 * np.asarray(h["succ"]), color=ORANGE, lw=1.4,
                linestyle=SEED_DASHES[res.seed(d) % len(SEED_DASHES)])
        labels.append([100 * h["succ"][-1], h["steps"][-1] / 1000, f"seed {res.seed(d)}"])
    labels.sort(reverse=True)
    for i in range(1, len(labels)):                 # keep end labels at least 5 pp apart
        labels[i][0] = min(labels[i][0], labels[i - 1][0] - 5)
    for yv, xv, txt in labels:
        ax.text(xv + 4, yv, txt, fontsize=8.5, color=TEXT2, va="center")
    ax.axvline(MAX_STEP / 1000, color=GREY, lw=1, ls=":")
    ax.set_xlim(0, 650)
    ax.set_ylabel("success rate (%), 50 fixed scenarios", color=TEXT2, fontsize=10)
    ax.set_title(f"Vision-Residual-SAC trained to 600k (n = {len(long_runs)} seeds)", color=TEXT, fontsize=11, loc="left")
    ax = axes[1]
    for runs, color, label in ((Runs(data, "sac"), BLUE, "anchor 1.0 -> 0.1 (main run)"),
                               (abl, GREEN, "anchor 1.0 -> 0.5 (ablation)")):
        hs = [runs.hist(d) for d in runs.dirs]
        hs = [h for h in hs if h and h["steps"]]
        if not hs:
            continue
        n = min(len(h["steps"]) for h in hs)
        x = np.asarray(hs[0]["steps"][:n]) / 1000
        y = 100 * np.asarray([h["succ"][:n] for h in hs])
        ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=color, alpha=0.15, lw=0)
        ax.plot(x, y.mean(0), color=color, lw=2, label=f"{label}, {len(hs)} seeds")
    ax.set_xlim(0, 330)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Vision-BC -> Vision-SAC: how strong must the BC anchor stay?", color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# Failure modes: first failed stage of each fresh-eval episode, finer than the outcome figure.
QUEEN_E5_TOL_MM = 27.0      # checker tolerance for the queen on e5 (QueensKissChecker)
KING_PICKED_MM = 50.0       # king lifted more than this = picked up (successes lift it >= 63 mm, median 238)
FAILURE_MODES = {
    "grasp": ("queen not grasped", "#c27c00"),
    "tipped": ("queen tipped at e5", "#f2a600"),
    "off_e5": ("queen set down off e5 (> 27 mm)", "#f7cd5c"),
    "not_picked": ("king not picked up", "#c2457a"),
    "missed": ("king picked up, box missed", "#ee7fac"),
    "other": ("other (king not knocked over, bystander, physics)", LIGHT),
}


def failure_mode(ep: dict) -> str | None:
    if ep["success"]:
        return None
    failed = set((ep.get("failed") or "").split())
    if "physics_stable" in failed or ("king_toppled" in failed and "queen_grasp" not in failed):
        return "other"
    if "queen_grasp" in failed:
        return "grasp"
    if "queen_on_e5" in failed:
        return "off_e5" if ep.get("queen_e5_error_mm", 0.0) > QUEEN_E5_TOL_MM else "tipped"
    if "king_in_box" in failed:
        return "missed" if ep.get("king_lift_mm", 0.0) > KING_PICKED_MM else "not_picked"
    return "other"


def failure_modes_figure(data: Path, out: Path):
    """Share of all fresh-eval episodes per failure mode (final policies; long runs at 300k and at the end)."""
    import matplotlib.pyplot as plt

    def fresh_files(runs: Runs, which: str = "final"):
        return [d / (f"step_{MAX_STEP:06d}_eval{N_FRESH}.json" if which == "final" and runs.is_long(d)
                     else f"policy_eval{N_FRESH}.json") for d in runs.complete()]

    res, abl = Runs(data, "residual"), Runs(data, "sac", family=ABLATION)
    rows = [("Vision-BC", fresh_files(Runs(data, "bc"))),
            ("BC -> SAC, anchor 1.0 -> 0.1", fresh_files(Runs(data, "sac"))),
            ("BC -> SAC, anchor 1.0 -> 0.5 (extra)", fresh_files(abl)),
            ("Residual-SAC, 300k", fresh_files(res)),
            ("Residual-SAC, 600k (extra)", [d / f"policy_eval{N_FRESH}.json" for d in res.dirs if res.is_long(d)])]
    rows = [(name, [f for f in files if f.is_file()]) for name, files in rows]
    rows = [(name, files) for name, files in rows if files]
    if not rows:
        return None, {}
    summary = {}
    fig, ax = plt.subplots(figsize=(12, 0.62 * len(rows) + 1.9))
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=9.5, length=0)
    y = np.arange(len(rows))[::-1]
    for yi, (name, files) in zip(y, rows):
        eps = [e for f in files for e in load(f)["episodes"]]
        modes = [failure_mode(e) for e in eps]
        n = len(eps)
        share = {k: sum(m == k for m in modes) / n for k in FAILURE_MODES}
        summary[name] = {**share, "success": sum(m is None for m in modes) / n, "episodes": n, "seeds": len(files)}
        left = 0.0
        for k, (_, color) in FAILURE_MODES.items():
            w = 100 * share[k]
            if w <= 0:
                continue
            ax.barh(yi, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=2)
            if w >= 3:
                ax.text(left + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=9, color=TEXT)
            left += w
        ax.text(left + 0.8, yi, f"{left:.0f} % failed  ({len(files)} seeds x {n // len(files)})", va="center",
                fontsize=8.5, color=TEXT2)
    ax.set_yticks(y, [r[0] for r in rows], color=TEXT)
    ax.set_xlim(0, 62)
    ax.set_xticks(range(0, 51, 10), [f"{v} %" for v in range(0, 51, 10)])
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in FAILURE_MODES.values()]
    ax.legend(handles, [lab for lab, _ in FAILURE_MODES.values()], ncol=3, frameon=False, fontsize=9,
              loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(f"Queens Kiss V2: why episodes fail (share of all episodes, {N_FRESH} fresh scenarios per seed)",
                 color=TEXT, fontsize=11, loc="left", pad=46)
    ax.set_xlabel("share of all evaluation episodes (yellow: phase 1, pink: phase 2)", color=TEXT2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out, summary


def keyframes(gif: Path, out: Path, fractions=(0.0, 0.25, 0.45, 0.6, 0.8, 1.0)):
    from PIL import Image

    im = Image.open(gif)
    frames = []
    for f in fractions:
        im.seek(min(im.n_frames - 1, int(round(f * (im.n_frames - 1)))))
        frames.append(im.convert("RGB"))
    w, h = frames[0].size
    sheet = Image.new("RGB", (w, len(frames) * h + (len(frames) - 1) * 6), "white")
    for i, fr in enumerate(frames):
        sheet.paste(fr, (0, i * (h + 6)))
    sheet.save(out)
    return out


# ------------------------------------------------------------------------------------------ results + hypotheses
def results_md(data: Path, out: Path) -> str:
    bc, sac, res = (Runs(data, k) for k in ("bc", "sac", "residual"))
    lines = ["# Queens Kiss V2 - results", "",
             "Generated by `make_figures.py` from `data/`. Fixed = 50 training-eval scenarios (eval seed 7000), "
             f"fresh = {N_FRESH} scenarios never used for selection (eval seed 9000).", "",
             "| method | seeds done | fixed final | last 5 evals | best (fixed) | fresh final | fresh best |",
             "|---|---|---|---|---|---|---|"]
    for runs in (bc, sac, res):
        done = runs.complete()
        ff = mean_std([runs.fixed_final(d) for d in done])
        l5 = mean_std([runs.last5(d) for d in done])
        bst = mean_std([runs.best(d)[1] for d in done if runs.best(d)]) if runs.kind != "bc" else (None,) * 3
        fr = mean_std([(runs.fresh(d) or {}).get("success") for d in done])
        frb = mean_std([(runs.fresh(d, "best") or {}).get("success") for d in done]) if runs.kind != "bc" else (None,) * 3
        lines.append(f"| {METHOD_NAMES[runs.kind]} | {len(done)}/{len(runs)} | {pct(*ff)} | "
                     f"{pct(*l5) if runs.kind != 'bc' else '–'} | {pct(*bst)} | {pct(*fr)} | {pct(*frb)} |")

    # ---- hypotheses (criteria from Queens_Kiss_Training_V2.md, section 4)
    def verdict(ok):
        return "–" if ok is None else ("eingetreten" if ok else "nicht eingetreten")

    hyp = []
    demos = data / "qk_demos_vision.json"
    if demos.is_file():
        d = load(demos)
        ok = d["success_rate"] >= 0.60 and d["phase1_rate"] >= 0.75
        hyp.append(("H1", "Demo-Erfolg >= 60 %, Phase 1 >= 75 %",
                    f"{100 * d['success_rate']:.0f} % / {100 * d['phase1_rate']:.0f} % "
                    f"({d['successful']}/{d['episodes']})", ok))
    else:
        hyp.append(("H1", "Demo-Erfolg >= 60 %, Phase 1 >= 75 %", "–", None))

    bc_fixed = {bc.seed(d): bc.fixed_final(d) for d in bc.complete()}
    bc_m = mean_std(bc_fixed.values())
    bc_fr = mean_std([(bc.fresh(d) or {}).get("success") for d in bc.complete()])
    hyp.append(("H2", "Vision-BC >= 50 %", f"fest {pct(*bc_m)}, frisch {pct(*bc_fr)}",
                None if not bc_m[2] else bc_m[0] >= 0.50))

    sac_done = sac.complete()
    worst = []
    for d in sac_done:
        a, h = load(d / "args.json"), sac.hist(d)
        release = int(a.get("actor_delay", 0)) // max(1, int(a.get("utd", 1)))
        after = [s for st, s in zip(h["steps"], h["succ"]) if st >= release]
        ref = bc_fixed.get(sac.seed(d))
        if after and ref is not None:
            worst.append((sac.seed(d), min(after), ref))
    ok3 = all(w >= 0.5 * r for _, w, r in worst) if worst and len(worst) == len(sac_done) else None
    hyp.append(("H3", "SAC bricht nicht ein: Minimum nach Actor-Start >= 0,5 x BC (je Seed)",
                ", ".join(f"Seed {s}: min {100 * w:.0f} % vs. BC {100 * r:.0f} %" for s, w, r in worst) or "–", ok3))

    sac_l5 = mean_std([sac.last5(d) for d in sac_done])
    ok4 = None if not sac_l5[2] or not bc_m[2] else (sac_l5[0] >= bc_m[0] + 0.10 and sac_l5[1] <= 0.10)
    hyp.append(("H4", "SAC letzte 5 >= BC + 10 Pp., Streuung <= 10 Pp.", f"{pct(*sac_l5)} vs. BC {pct(*bc_m)}", ok4))

    res_done = res.complete()
    res_l5 = mean_std([res.last5(d) for d in res_done])
    base = [load(d / "step_000000_eval.json")["summary"] for d in res.dirs if (d / "step_000000_eval.json").is_file()]
    base_s = float(np.mean([b["success"] for b in base])) if base else math.nan
    base_p1 = float(np.mean([b["phase1"] for b in base])) if base else math.nan
    ok5 = None if not res_l5[2] else (res_l5[0] >= 0.65 and base_s <= 0.02 and base_p1 >= 0.75)
    hyp.append(("H5", "Residual letzte 5 >= 65 %; Basisregler ~0 % Erfolg, >= 75 % Phase 1",
                f"{pct(*res_l5)}; Basis {pct(base_s)} / Phase 1 {pct(base_p1)}", ok5))

    kr, nr = pooled_fresh(res)
    kb, nb = pooled_fresh(bc)
    z, p = two_prop(kr, nr, kb, nb)
    ok6 = None if math.isnan(p) else (z > 0 and p < 0.05)
    hyp.append(("H6", "Residual > BC mit p < 0,05 (frische Szenarien, gepoolt)",
                f"{kr}/{nr} vs. {kb}/{nb}, z = {z:+.2f}, p = {p:.4f}" if nr and nb else "–", ok6))

    gaps = []
    for runs in (bc, sac, res):
        done = runs.complete()
        fx = mean_std([runs.last5(d) for d in done])[0]
        fr = mean_std([(runs.fresh(d) or {}).get("success") for d in done])[0]
        if not (math.isnan(fx) or math.isnan(fr)):
            gaps.append((METHOD_NAMES[runs.kind], fx, fr))
    ok7 = all(fr >= fx - 0.05 for _, fx, fr in gaps) if len(gaps) == 3 else None
    hyp.append(("H7", "Frische Nachevaluation höchstens 5 Pp. unter 'letzte 5' (BC: unter fest)",
                "; ".join(f"{n}: {100 * fx:.0f} -> {100 * fr:.0f} %" for n, fx, fr in gaps) or "–", ok7))

    res_all = Runs(data, "residual", max_step=None)
    long_runs = [d for d in res.dirs if res.is_long(d)]
    abl = Runs(data, "sac", family=ABLATION)
    if long_runs or abl.dirs:
        lines += ["", "## Zusatzläufe (nicht Teil der vorab festgelegten Hypothesen)", "",
                  "| Lauf | Seeds | bei 300k: letzte 5 / frisch | Ende: letzte 5 / frisch |", "|---|---|---|---|"]
        if long_runs:
            l5_300 = mean_std([res.last5(d) for d in long_runs])
            fr_300 = mean_std([(res.fresh(d) or {}).get("success") for d in long_runs])
            l5_end = mean_std([res_all.last5(d) for d in long_runs])
            fr_end = mean_std([(res.fresh(d, "end") or {}).get("success") for d in long_runs])
            end = max(res.hist(d, full=True)["steps"][-1] for d in long_runs) // 1000
            lines.append(f"| Residual bis 600k (Seeds {', '.join(str(res.seed(d)) for d in long_runs)}) | "
                         f"{len(long_runs)} | {pct(*l5_300)} / {pct(*fr_300)} | {pct(*l5_end)} / {pct(*fr_end)} (bei {end}k) |")
        if abl.dirs:
            done = abl.complete()
            l5 = mean_std([abl.last5(d) for d in done])
            fr = mean_std([(abl.fresh(d) or {}).get("success") for d in done])
            lines.append(f"| SAC, Anker 1,0 -> 0,5 (Ablation) | {len(done)}/{len(abl)} | {pct(*l5)} / {pct(*fr)} | – |")
    lines += ["", "## Hypothesen (Kriterien aus Queens_Kiss_Training_V2.md, Abschnitt 4)", "",
              "| # | Kriterium | gemessen | Ergebnis |", "|---|---|---|---|"]
    lines += [f"| {h} | {c} | {m} | {verdict(ok)} |" for h, c, m, ok in hyp]
    lines += ["", "`–` = noch keine (vollständigen) Daten. H6 nutzt die finalen Policies; BC-Referenz ist BC final."]
    txt = "\n".join(lines) + "\n"
    out.write_text(txt, encoding="utf-8")
    return txt


def figures(data: Path, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(per_seed_figure(data, out_dir / "qk_v2_per_seed.png"))
    out, summary = outcome_figure(data, out_dir / "qk_v2_outcomes.png")
    (data / "qk_v2_outcomes.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(out)
    print(fixed_vs_fresh_figure(data, out_dir / "qk_v2_fixed_vs_fresh.png"))
    if V1_DATA.is_dir():
        print(v1_vs_v2_figure(data, out_dir / "qk_v1_vs_v2.png"))
    print(extra_runs_figure(data, out_dir / "qk_v2_extra_runs.png"))
    out, modes = failure_modes_figure(data, out_dir / "qk_v2_failure_modes.png")
    if out:
        (data / "qk_v2_failure_modes.json").write_text(json.dumps(modes, indent=1), encoding="utf-8")
        print(out)
    for gif in sorted(out_dir.glob("qk_bc_vs_residual_seed*.gif"))[:1]:
        print(keyframes(gif, out_dir / "qk_v2_bc_vs_residual_keyframes.png"))
    print(results_md(data, out_dir / "qk_v2_results.md"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "figures"), nargs="?", default="figures")
    ap.add_argument("--host", default="sztu-gpu")
    ap.add_argument("--data", type=Path, default=HERE / "data", help="data dir (default ./data)")
    ap.add_argument("--out", type=Path, default=HERE, help="output dir for figures and qk_v2_results.md")
    args = ap.parse_args()
    if args.cmd == "fetch":
        fetch(args.host)
    else:
        figures(args.data, args.out)


if __name__ == "__main__":
    main()
