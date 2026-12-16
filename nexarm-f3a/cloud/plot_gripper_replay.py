"""Generate synchronized V2 gripper plots from audit_gripper_replay.py traces."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MOVES = {46: "d2 → d4", 21: "e2 → e4", 2: "f2 → f4"}
COLORS = {"real": "#19283d", "state": "#b65024", "optimized": "#008070"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--interventions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("action", "hybrid", "calibrated", "hybrid-calibrated", "detail"),
                        required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.audit / "trajectories.npz") as data:
        figure, axes = plt.subplots(3, 2, figsize=(13, 8), sharey=True, layout="constrained")
        for (idx, move), row in zip(MOVES.items(), axes, strict=True):
            for variant, ax in zip(("slow", "fast"), row, strict=True):
                base, opt = (data[f"{idx}_{variant}_{mode}"] for mode in ("state", args.mode))
                np.testing.assert_equal(base[:, :3], opt[:, :3])
                times = np.arange(len(base)) / 30
                touching = np.flatnonzero(base[:, 7] > 0.5)
                if touching.size:
                    ax.axvspan(
                        times[touching[0]],
                        times[touching[-1]],
                        color="#bdccb9",
                        alpha=0.24,
                        label="Beidseitiger Kontakt (A)",
                    )
                    ax.set_xlim(max(0, times[touching[0]] - 1.2), min(times[-1], times[touching[-1]] + 1.4))
                for name, trace, action, state in (
                    ("real", base, 1, 2),
                    ("state", base, 3, 4),
                    ("optimized", opt, 3, 4),
                ):
                    label = {"real": "Real", "state": "A · State", "optimized": args.mode}[name]
                    ax.plot(times, trace[:, state], color=COLORS[name], label=label, linewidth=1.65)
                    ax.plot(
                        times, trace[:, action], color=COLORS[name], linestyle="--", alpha=0.67, linewidth=1.0
                    )
                ax.set_title(
                    f"{move} · Quelle {idx} · {'90 %' if variant == 'slow' else '110 %'}", loc="left"
                )
                ax.grid(alpha=0.22)
        axes[0, 0].legend(loc="upper center", ncol=2, fontsize=8)
        figure.suptitle(
            "Greiferöffnung beim Greifen, Transportieren und Ablegen\n"
            "Istwerte durchgezogen, Sollwerte gestrichelt",
            fontsize=15,
        )
        figure.supxlabel("Zeit auf der synthetischen 30-Hz-Uhr (s)")
        figure.supylabel("SO-101-Greiferöffnung (%)")
        figure.savefig(args.out / "Greifertrajektorien.png", dpi=150)
        plt.close(figure)

    with np.load(args.interventions / "trajectories.npz") as data:
        figure, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
        variants = {
            "state": ("A · State", "#b65024"),
            "calibrated": ("Reale Befehle + Servokalibrierung", "#008070"),
            "detail": ("CAD-Backen und detaillierte Figurenkollisionen", "#4b57a1"),
            "half_force": ("Halbe Aktuatorkraft", "#997716"),
            "no_target_arm_contact": ("Ohne Arm–Zielbauer-Kontakt", "#4d4d4d"),
        }
        for mode, (label, color) in variants.items():
            trace = data[f"46_fast_{mode}"]
            time = np.arange(len(trace)) / 30
            for ax, col in zip(axes, (4, 5, 8), strict=True):
                ax.plot(time, trace[:, col], label=label, color=color, linewidth=1.6)
        for ax, unit in zip(
            axes, ("Öffnung (%)", "Normalkraft links (N)", "Pad-Penetration (mm)"), strict=True
        ):
            ax.set_ylabel(unit)
            ax.grid(alpha=0.25)
        touch = np.flatnonzero(data["46_fast_state"][:, 7] > 0.5)
        axes[0].set_xlim(time[touch[0]] - 0.4, time[touch[-1]] + 0.4)
        axes[0].legend(ncol=2, loc="upper center", fontsize=8)
        axes[-1].set_xlabel("Zeit auf der synthetischen 30-Hz-Uhr (s)")
        figure.suptitle("Ursache des Öffnungsplateaus · d2 → d4 · Quelle 46 · 110 %", fontsize=15)
        figure.savefig(args.out / "Kontaktversuche.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
