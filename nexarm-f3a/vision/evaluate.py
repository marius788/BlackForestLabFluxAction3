"""Paired evaluation. Separate single-frame eligibility from actual temporal releases."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .data import read_jsonl, records, rgb
from .geometry import SceneCamera, angle_error, params, support
from .inference import NeuralPoseProvider, OpenCVPoseProvider, RawOpenCV, grid_residual


def quantiles(values):
    vals = [x for x in values if x is not None and np.isfinite(x)]
    return {"n": len(vals), "p50_p90_p95": np.percentile(vals, [50, 90, 95]).tolist() if vals else None}


def score(r, p, cam, ms, opencv=False):
    visible = np.asarray(r["visible"], bool)
    state = r["state"]
    if r["source"] == "sim" and r.get("bbox") is None:
        state = "absent"
    free = state == "lying" and visible.all() and (r.get("occlusion") or 0.0) < 0.15
    truth = r.get("xyz")
    # Only separately surveyed points are metric GT on real recordings.
    if truth is None and state == "lying" and visible.all():
        _, truth = support(cam, np.asarray(r["uv"]))
    proxy = r["source"] == "real" and not r.get("surveyed", False)
    out = {
        "image": r["image"],
        "group": r["group"],
        "state": state,
        "predicted": p.state,
        "presence": p.presence,
        "confidence": p.confidence,
        "detected": p.detected,
        "valid": p.valid,
        "ms": ms,
        "free": bool(free),
        "single_ok": p.rejection_reason in (None, "settling", "moving"),
        "reason": p.rejection_reason,
        "metric_proxy": proxy,
        "occluded": not visible.all(),
        "light": r.get("light"),
        "position_sigma_mm": p.position_uncertainty_mm,
        "angle_sigma_deg": p.angle_uncertainty_deg,
        "kp": [None] * 3,
    }
    if p.detected and p.uv and r.get("uv"):
        dist = np.linalg.norm(np.asarray(p.uv) - r["uv"], axis=1)
        out["kp"] = [
            float(x) if v and (not opencv or i == 1) else None for i, (x, v) in enumerate(zip(dist, visible))
        ]
    if truth is not None and state == "lying" and p.grasp_xyz_m is not None:
        gt = np.asarray(truth)
        ax = gt[2, :2] - gt[0, :2]
        if np.linalg.norm(ax) > 0.001:
            ax /= np.linalg.norm(ax)
            delta = (np.asarray(p.grasp_xyz_m) - gt[1]) * 1000
            theta = np.degrees(np.arctan2(ax[1], ax[0]))
            out.update(
                position_mm=float(np.linalg.norm(delta)),
                xy_mm=float(np.linalg.norm(delta[:2])),
                across_mm=abs(float(delta[:2] @ [-ax[1], ax[0]])),
                along_mm=abs(float(delta[:2] @ ax)),
                angle_deg=float(angle_error(theta, p.angle_deg)),
                delta_mm=delta.tolist(),
                signed_angle_deg=float((p.angle_deg - theta + 90) % 180 - 90),
            )
    out["negative"] = bool(state != "lying" or not visible.all() or r.get("negative", False))
    out["false_release"] = p.valid and out["negative"]
    out["bad_geometry_release"] = p.valid and (out.get("position_mm", 0) > 10 or out.get("angle_deg", 0) > 15)
    return out


def ratio(n, d):
    return n / d if d else None


def summarize(rows):
    pos = [r for r in rows if r["state"] != "absent"]
    tp = sum(r["detected"] for r in pos)
    free = [r for r in rows if r["free"]]
    neg = [r for r in rows if r["negative"]]
    ece = 0
    for b in range(10):
        group = [r for r in rows if min(9, int(r["presence"] * 10)) == b]
        ece += abs(sum(r["presence"] - (r["state"] != "absent") for r in group))

    def coverage(error, sigma, k):
        pairs = [(r[error], r[sigma]) for r in rows if error in r and r.get(sigma) is not None]
        return {"n": len(pairs), "fraction": ratio(sum(err <= k * dev for err, dev in pairs), len(pairs))}

    return dict(
        n=len(rows),
        precision=ratio(tp, sum(r["detected"] for r in rows)),
        recall=ratio(tp, len(pos)),
        free_recall=ratio(sum(r["predicted"] == "lying" for r in free), len(free)),
        n_free=len(free),
        confusion=dict(Counter(r["state"] + " -> " + r["predicted"] for r in rows)),
        presence_ece=ratio(ece, len(rows)),
        rejected=ratio(sum(not r["valid"] for r in rows), len(rows)),
        eligible=sum(r["single_ok"] for r in rows),
        reasons=dict(Counter(r["reason"] or "valid" for r in rows)),
        negative=len(neg),
        false_releases=sum(r["false_release"] for r in rows),
        false_single=sum(r["single_ok"] for r in neg),
        bad_geometry_releases=sum(r["bad_geometry_release"] for r in rows),
        position_within_2_sigma=coverage("position_mm", "position_sigma_mm", 2),
        angle_within_2_sigma=coverage("angle_deg", "angle_sigma_deg", 2),
        keypoints=[quantiles(r["kp"][i] for r in rows) for i in range(3)],
        **{
            k: quantiles(r.get(k) for r in rows)
            for k in ("position_mm", "xy_mm", "across_mm", "along_mm", "angle_deg", "ms")
        },
    )


def compare(a):
    rows = [r for r in records(a.data) if r["split"] == a.split]
    if not rows:
        raise ValueError("no independent annotations for this split")
    if a.survey:
        survey = {}
        for entry in read_jsonl(a.survey):
            key = entry["group"], entry["image"]
            xyz = np.asarray(entry["xyz"], dtype=float)
            if key in survey or xyz.shape != (3, 3) or not np.isfinite(xyz).all():
                raise ValueError(f"invalid surveyed points: {key}")
            survey[key] = xyz.tolist()
        for row in rows:
            key = row["group"], row["image"]
            if row["source"] == "real" and key in survey:
                row.update(xyz=survey[key], surveyed=True)
    if len({r.get("session", "sim") for r in rows}) > 1:
        raise ValueError("evaluate sessions separately with their own calibration/reference")
    a.out.mkdir(parents=True, exist_ok=False)
    cal = json.loads(a.calibration.read_text()) if a.calibration else None
    cam = SceneCamera(cal["camera"] if cal else params())
    methods = {f"net{i}": NeuralPoseProvider(w, cam) for i, w in enumerate(a.weights)}
    if a.reference:
        methods["opencv"] = OpenCVPoseProvider(cv2.imread(str(a.reference))[:, :, ::-1], cam)
        methods["opencv_raw"] = RawOpenCV(cv2.imread(str(a.reference))[:, :, ::-1], cam)
    if not methods:
        raise ValueError("supply weights or a reference")
    results = {}
    rows.sort(key=lambda r: (r["group"], r.get("frame", 0)))
    for name, provider in methods.items():
        observations = []
        previous = None
        provider.predict(rgb(rows[0]))
        with (a.out / (name + ".jsonl")).open("x") as f:
            for row in rows:
                if row["group"] != previous:
                    provider.gate.history.clear()
                    provider.last = None
                previous = row["group"]
                frame = rgb(row)
                ok = row["source"] == "sim" or (cal and cal["accepted"] and grid_residual(frame, cam) <= 3)
                start = perf_counter()
                p = provider(frame, row.get("pts", 0.0), bool(ok))
                result = score(row, p, cam, (perf_counter() - start) * 1000, name.startswith("opencv"))
                observations.append(result)
                print(json.dumps(dict(result, estimate=asdict(p))), file=f)
        groups = {
            "all": observations,
            "accepted": [r for r in observations if r["valid"]],
            "occluded": [r for r in observations if r["occluded"] and r["state"] != "absent"],
            "dim": [r for r in observations if (r["light"] or 1) < 0.9],
            "bright": [r for r in observations if (r["light"] or 1) > 1.1],
        }
        results[name] = {k: summarize(v) for k, v in groups.items()}
        print(name, results[name]["all"])
    report = {
        "config": vars(a),
        "temporal_sequences": sum(n >= 4 for n in Counter(r["group"] for r in rows).values()),
        "metric_reference": "simulation" if rows[0]["source"] == "sim" else "check metric_proxy per row",
        "methods": results,
    }
    (a.out / "report.json").write_text(json.dumps(report, default=str, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path, nargs="+")
    p.add_argument("--weights", nargs="+", default=[])
    p.add_argument("--reference", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--survey", type=Path, help="JSONL of independently surveyed V3 xyz triplets in metres")
    p.add_argument("--split", choices=["val", "test"], default="test")
    compare(p.parse_args())
