"""Offline OpenCV sketch for the unmarked black king. All results are camera pixels.

    python tools/qk_scene_probe.py outputs/qk_vision/<session>

The fitted rectangle and local shaft estimate are two hypotheses to compare by eye.
Neither verifies identity, stillness, graspability or the robot's coordinates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_gray(path: Path) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (480, 640):
        raise ValueError(f"Erwartet wird ein Kamerabild mit 640 × 480 Pixeln: {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def board_mask(reference: np.ndarray) -> np.ndarray:
    """Restrict detection to the board using its 7 × 7 inside corners."""
    ok, corners = cv2.findChessboardCornersSB(reference, (7, 7), flags=cv2.CALIB_CB_EXHAUSTIVE)
    if not ok:
        raise ValueError("Brettraster nicht gefunden. Optionales Foto mit leerem Brett aufnehmen.")
    grid = np.mgrid[1:8, 1:8].reshape(2, -1).T.astype(np.float32)
    mapping, inliers = cv2.findHomography(corners[:, 0], grid, cv2.RANSAC, 0.075)
    if mapping is None or inliers.sum() < 35:
        raise ValueError("Zu wenige passende Gitterpunkte für den Brettausschnitt.")
    border = np.float32([[[0, 0], [8, 0], [8, 8], [0, 8]]])
    polygon = cv2.perspectiveTransform(border, np.linalg.inv(mapping))[0]
    return cv2.fillConvexPoly(np.zeros_like(reference), polygon.astype(np.int32), 255)


def estimate(contour: np.ndarray) -> dict:
    """Estimate shaft cross-section midpoints in the central quarter of a rotated rectangle."""
    (x, y), (w, h), angle = cv2.minAreaRect(contour)
    length, width = max(w, h), min(w, h)
    angle = (angle + (90 if w < h else 0) + 90) % 180 - 90
    axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    normal = np.array([-axis[1], axis[0]])
    left, top, cw, ch = cv2.boundingRect(contour)
    region = np.zeros((ch, cw), np.uint8)
    cv2.drawContours(region, [contour], -1, 1, cv2.FILLED, offset=(-left, -top))
    points = np.column_stack(np.where(region))[:, ::-1] + [left - x, top - y]
    along, across = points @ axis, points @ normal
    radius = int(length * 0.12)
    offsets = []
    for i in range(-radius, radius + 1):
        section = across[np.abs(along - i) <= 0.7]
        if section.size >= 3:
            offsets.append((section.min() + section.max()) / 2)
    middle = np.array([x, y])
    shaft = middle + np.median(offsets) * normal if len(offsets) > radius else None
    return {
        "box_center_px": middle.round(1).tolist(),
        "shaft_guess_px": None if shaft is None else shaft.round(1).tolist(),
        "size_px": [round(length, 1), round(width, 1)],
        "image_angle_deg": round(angle, 1),
    }


def candidates(reference: np.ndarray, photo: np.ndarray, mask: np.ndarray) -> list[dict]:
    # Empirical thresholds for this setup. Shadows and dark squares can merge with the king.
    current = cv2.medianBlur(photo, 5)
    change = cv2.subtract(cv2.medianBlur(reference, 5), current)
    dark = ((change > 8) & (current <= 38) & (mask != 0)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    shapes = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(shapes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # A contour touching the board mask can be truncated even if the original image is sharp.
    inside = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    found = []
    for c in contours:
        if cv2.contourArea(c) <= 70:
            continue
        candidate = estimate(c)
        candidate["near_edge"] = bool((inside[c[:, 0, 1], c[:, 0, 0]] == 0).any())
        found.append(candidate)
    return found


def motion_window(samples: list[tuple[float, dict]]) -> dict | None:
    """Measure repeatability in a short series of distinct frames, not physical accuracy."""
    if len(samples) < 5 or samples[-1][0] - samples[0][0] < 0.30:
        return None
    xy = np.array([item["shaft_guess_px"] for _, item in samples])
    angles = np.array([item["image_angle_deg"] for _, item in samples])
    # The axis of the jaws is the same after a half turn.
    differences = (angles[:, None] - angles + 90) % 180 - 90
    return {
        "frames": len(samples),
        "span_s": round(samples[-1][0] - samples[0][0], 3),
        "median_px": np.median(xy, axis=0).round(1).tolist(),
        "max_distance_px": round(float(np.linalg.norm(xy[:, None] - xy, axis=2).max()), 1),
        "max_angle_change_deg": round(float(np.abs(differences).max()), 1),
    }


def update_history(samples: list, now: float, found: list[dict], *, duplicate: bool) -> None:
    """Use the same half-second window and freshness rules for playback and inspection."""
    if samples and not 0 < now - samples[-1][0] <= 0.15:
        samples.clear()
    samples[:] = [sample for sample in samples if sample[0] >= now - 0.5]
    if duplicate:
        return
    if len(found) != 1 or found[0]["shaft_guess_px"] is None or found[0]["near_edge"]:
        samples.clear()
        return
    samples.append((now, found[0]))


def inspect_roll(folder: Path, ref: np.ndarray, mask: np.ndarray) -> dict:
    """Inspect the last 0.5 s of a saved roll. Lost or ambiguous targets reset the history."""
    rows = [json.loads(s) for s in (folder / "frames.jsonl").read_text().splitlines() if s.strip()]
    if not rows:
        return {"frames": 0, "last_window": None}
    end = rows[-1]["t_s"]
    samples = []
    previous = None
    for row in rows:
        now = row["t_s"]
        if now < end - 0.5:
            continue
        image = load_gray(folder / Path(row["file"]).name)
        duplicate = np.array_equal(previous, image)
        found = [] if duplicate else candidates(ref, image, mask)
        update_history(samples, now, found, duplicate=duplicate)
        previous = image
    return {"frames": len(rows), "duration_s": round(end, 2), "last_window": motion_window(samples)}


def inspect_session(session: Path) -> dict:
    refs = sorted(session.glob("*_referenz_*/0000.png"))
    if not refs:
        raise ValueError("Referenzfoto ohne Zielfigur fehlt.")
    ref = load_gray(refs[-1])
    empty = sorted(session.glob("*_leer_*/0000.png"))
    mask = board_mask(load_gray(empty[-1]) if empty else ref)
    results = {}
    for path in sorted(session.glob("*/0000.png")):
        meta = json.loads((path.parent / "take.json").read_text(encoding="utf-8"))
        if meta["step"] in ("referenz", "leer"):
            continue
        if meta["target"] != "Schwarz" or meta["marked"]:
            results[path.parent.name] = "Ausgelassen. Probe nur für Schwarz ohne Farbringe."
            continue
        results[path.parent.name] = candidates(ref, load_gray(path), mask)
    rolls = {}
    for log in sorted(session.glob("*_rollen_*/frames.jsonl")):
        info = json.loads((log.parent / "take.json").read_text(encoding="utf-8"))
        if info["target"] == "Schwarz" and not info["marked"]:
            rolls[log.parent.name] = inspect_roll(log.parent, ref, mask)
    return {"reference": refs[-1].parent.name, "candidates": results, "rolls": rolls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_session(args.session), ensure_ascii=False, indent=2))
