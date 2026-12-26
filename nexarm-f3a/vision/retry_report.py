"""Quantify release coverage and distinguish real king motion from jitter in MuJoCo."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import read_jsonl
from .geometry import angle_error
from .live_trials import summary


def motion(trace):
    pts = np.array([sample["truth"]["xyz_m"] for sample in trace])
    axes = np.array([sample["truth"]["axis_xyz"] for sample in trace])
    theta = np.degrees(np.arctan2(axes[:, 1], axes[:, 0]))
    mm = 1000 * float(np.linalg.norm(pts[:, None] - pts, axis=2).max())
    degrees = max(angle_error(a, b) for a in theta for b in theta)
    return {"xyz_span_mm": mm, "axis_span_deg": degrees, "stationary": bool(mm <= 3 and degrees <= 7)}


def stats(rows):
    reasons = []
    accepted = []
    for row in rows:
        trace = row.get("camera_trace", [])
        if row.get("abort") == "moving" and len(trace) >= 4:
            reasons.append({"scenario": row["scenario"], **motion(trace[-4:])})
        if row["measured"]:
            assert trace and trace[-1]["pose"]["valid"]
            accepted.append(
                {
                    "scenario": row["scenario"],
                    "xyz_error_mm": row["error"][0],
                    "angle_error_deg": row["error"][1],
                    "truth_lying": abs(trace[-1]["truth"]["axis_xyz"][2]) < 0.25,
                    "ground_truth_motion": motion([x for x in trace if trace[-1]["t"] - x["t"] <= 0.45]),
                    "release_s": trace[-1]["t"],
                }
            )
    return dict(
        summary(rows),
        moving_rejections=reasons,
        accepted=accepted,
        releases_with_bad_pose=sum(
            (r["xyz_error_mm"] > 10 or r["angle_error_deg"] > 15 or not r["truth_lying"]) for r in accepted
        ),
    )


def compare(root):
    pairs = []
    for retry in ("retry-0", "retry-20"):
        paths = (root / retry).glob("scenario-*/trials.jsonl")
        pairs.append({r["scenario"]: r for p in paths for r in read_jsonl(p)})
    fixed, retry = pairs
    matching = sorted(fixed.keys() & retry.keys())
    if not matching:
        raise ValueError("no matched scenarios")
    for k in matching:
        assert fixed[k]["seed"] == retry[k]["seed"]
        assert fixed[k]["track"] == retry[k]["track"]
        assert fixed[k]["phase1"] == retry[k]["phase1"]
    return {
        "paired_scenarios": matching,
        "fixed": stats([fixed[k] for k in matching]),
        "retry": stats([retry[k] for k in matching]),
        "new_releases": [k for k in matching if retry[k]["measured"] and not fixed[k]["measured"]],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report = compare(a.root)
    with a.out.open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))
