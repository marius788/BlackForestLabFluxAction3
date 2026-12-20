"""Select tentative training labels using two views and adjacent real frames."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import records, rgb
from .geometry import SceneCamera, angle_error
from .inference import geometry, grid_residual
from .models import Predictor


def proposal(predictor, frame, cam, counts):
    """Check stability under a small translation within the same camera setup."""
    first = predictor(frame)
    if first.state != "lying" or min(first.visibility) < 0.70 or first.presence < 0.95:
        counts["initial_visibility_or_state"] += 1
        return None
    shift = np.array([5, -7])
    warped = cv2.warpAffine(
        frame, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (640, 480), borderMode=cv2.BORDER_REFLECT_101
    )
    second = predictor(warped)
    if second.state != "lying" or min(second.visibility) < 0.70 or second.presence < 0.95:
        counts["shift_visibility_or_state"] += 1
        return None
    uv = np.asarray(first.uv)
    shifted_uv = np.asarray(second.uv) - shift
    if np.linalg.norm(uv - shifted_uv, axis=1).max() > 3:
        counts["point_inconsistency"] += 1
        return None
    pooled = replace(
        first,
        uv=tuple(map(tuple, ((uv + shifted_uv) / 2).tolist())),
        confidence=min(first.confidence, second.confidence),
    )
    p = geometry(pooled, cam)
    if (
        not p.grasp_xyz_m
        or pooled.confidence < 0.38
        or p.rejection_reason not in (None, "low_confidence", "uncertain")
        or p.position_uncertainty_mm > 13
        or p.angle_uncertainty_deg > 13
    ):
        counts["confidence_or_geometry"] += 1
        return None
    # geometry checks confidence first. Check shape and support with confidence held at 1.
    check = geometry(replace(pooled, confidence=1.0), cam)
    if check.rejection_reason not in (None, "uncertain"):
        counts["shape"] += 1
        return None
    return p


def compatible(a, b):
    ta, pa = a
    tb, pb = b
    d = abs(ta - tb)
    return (
        0.15 <= d <= 1.2
        and pa.surface == pb.surface
        and np.linalg.norm(np.asarray(pa.grasp_xyz_m) - pb.grasp_xyz_m) <= 0.003
        and angle_error(pa.angle_deg, pb.angle_deg) <= 6
        and np.linalg.norm(np.asarray(pa.uv) - pb.uv, axis=1).max() <= 3.5
    )


def run(args):
    if args.out.resolve().drive.upper() == "F:" or args.out.resolve().is_relative_to(args.data.resolve()):
        raise ValueError("use a separate local output")
    profile = json.loads(args.calibration.read_text())
    if not profile["accepted"]:
        raise ValueError("calibration check failed")
    cam = SceneCamera(profile["camera"])
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    predictor = Predictor(args.weights)
    rows = [
        r
        for r in records([args.data], pending=True)
        if r["split"] == "train" and r["window_ok"] and r["session"] == args.session and "origin" not in r
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    grouped = defaultdict(list)
    counts = Counter(candidates=len(rows))
    for row in rows:
        im = rgb(row)
        residual = grid_residual(im, cam)
        if residual > 3:
            counts["grid_rejected"] += 1
            continue
        p = proposal(predictor, im, cam, counts)
        if p is None:
            counts["teacher_rejected"] += 1
            continue
        grouped[row["group"]].append((row, p))
    with (args.out / "frames.jsonl").open("x", encoding="utf8") as dest:
        for candidates in grouped.values():
            chosen = []
            for r, p in sorted(candidates, key=lambda rp: rp[1].confidence, reverse=True):
                if any(compatible((r["pts"], p), (s["pts"], q)) for s, q in candidates if s is not r):
                    chosen.append((r, p))
            for r, p in chosen[:2]:
                shutil.copyfile(Path(r["root"]) / r["image"], args.out / r["image"])
                row = {k: r[k] for k in ("image", "group", "session", "split", "frame", "pts")}
                row.update(
                    source="real",
                    origin="pseudo",
                    state="lying",
                    uv=p.uv,
                    visible=[True] * 3,
                    confidence=p.confidence,
                )
                print(json.dumps(row), file=dest)
                counts["labels"] += 1
            if chosen:
                counts["episodes"] += 1
    counts["temporal_rejected"] = sum(map(len, grouped.values())) - counts["labels"]
    with (args.out / "summary.json").open("x") as dest:
        json.dump(dict(counts, weights=str(args.weights), session=args.session), dest, indent=2)
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", required=True)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--session", default="nexarm_queens_kiss_20261216_162944")
    run(p.parse_args())
