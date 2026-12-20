"""Diagnostic only. Compare the initial image to the later human grasp (FK)."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .data import records, rgb
from .evaluate import quantiles
from .geometry import SceneCamera, angle_error
from .inference import NeuralPoseProvider, RawOpenCV, grid_residual


def run(args):
    cam = SceneCamera(json.loads(args.calibration.read_text())["camera"])
    methods = {"raw": RawOpenCV(cv2.imread(args.reference)[:, :, ::-1], cam)}
    methods.update({Path(w).stem: NeuralPoseProvider(w, cam) for w in args.weights})
    args.out.mkdir(parents=True, exist_ok=False)
    results = defaultdict(list)
    with (args.out / "diagnostic.jsonl").open("x") as f:
        for root in args.data:
            summary = args.old / ("king_measure_" + root.name) / "summary.json"
            fk = {r["ep"]: r for r in json.loads(summary.read_text(encoding="utf8"))["rows"]}
            for r in records([root], pending=True):
                if r["frame"] != 0:
                    continue
                gt = fk[r["episode"]]
                im = rgb(r)
                shift = grid_residual(im, cam)
                for name, model in methods.items():
                    p = model.predict(im)
                    row = {
                        "method": name,
                        "episode": r["group"],
                        "grid_px": shift,
                        "state": p.state,
                        "reason": p.rejection_reason,
                        "release": False,
                    }
                    if p.grasp_xyz_m and "grasp_xyz_mm" in gt:
                        delta = np.array(p.grasp_xyz_m[:2]) * 1000 - gt["grasp_xyz_mm"][:2]
                        phi = np.radians(gt["true_axis_deg"])
                        row.update(
                            xy_mm=float(np.linalg.norm(delta)),
                            across_mm=abs(float(delta @ [-np.sin(phi), np.cos(phi)])),
                            angle_deg=angle_error(p.angle_deg, gt["true_axis_deg"]),
                        )
                    results[name].append(row)
                    print(json.dumps(row), file=f)
    report = {
        name: {
            "trials": len(rows),
            "grid_under_3px": sum(x["grid_px"] < 3 for x in rows),
            **{k: quantiles(r.get(k) for r in rows) for k in ("xy_mm", "across_mm", "angle_deg")},
        }
        for name, rows in results.items()
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("data", nargs="+", type=Path)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--calibration", type=Path, required=True)
    run(p.parse_args())
