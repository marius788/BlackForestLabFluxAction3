"""Collect the board-camera frames of the King measurement phase of real 3-stage runs as labelling data.

For every run folder (outputs/runs/<name>, recorded with --scene-size 640x480) the server's stage events
(outputs/qk_pipeline_events.jsonl) give the time window in which the arm stood parked and the camera
measured the King (measure_start -> park_back / abort). A few frames spread over that window are copied
into <out>/<session>/ with a frames.jsonl for vision.annotate (state / points are labelled by hand).
Each run is one group; --test-runs go to the "test" split (independent evaluation), the rest to "train".

    python tools/qk_extract_run_frames.py king_runs_20261221 qk3_park_04 qk3_park_05 ... --test-runs qk3_park_09
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from vision.geometry import SceneCamera  # noqa: E402
from vision.inference import grid_residual  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("session")
    a.add_argument("runs", nargs="+")
    a.add_argument("--per-run", type=int, default=6, help="frames per run (default 6)")
    a.add_argument("--test-runs", nargs="*", default=[], help="runs that go to the test split")
    a.add_argument("--out", type=Path, default=ROOT / "outputs/real_king")
    a.add_argument("--events", type=Path, default=ROOT / "outputs/qk_pipeline_events.jsonl")
    a.add_argument("--calibration", type=Path, default=ROOT / "outputs/vision/scene_20261221_1825_empty.json")
    args = a.parse_args()
    root = args.out / args.session
    if root.exists():
        raise SystemExit(f"{root} exists: use a new session name")
    root.mkdir(parents=True)
    cam = SceneCamera(json.loads(args.calibration.read_text(encoding="utf-8"))["camera"])
    events = [json.loads(line) for line in args.events.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for k, run in enumerate(args.runs):
        folder = ROOT / "outputs/runs" / run
        if not (folder / "ticks.jsonl").exists():
            print(f"{run}: no recording, skipped")
            continue
        ticks = [json.loads(line) for line in (folder / "ticks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        if not ticks:
            continue
        t0, t1 = ticks[0]["time"], ticks[-1]["time"]
        mine = [e for e in events if t0 - 5 <= e["time"] <= t1 + 5 and e["event"] in ("measure_start", "park_back", "abort")]
        spans, start = [], None
        for e in mine:
            if e["event"] == "measure_start":
                start = e["time"]
            elif start is not None:
                spans.append((start, e["time"]))
                start = None
        if start is not None:
            spans.append((start, t1))
        if not spans:
            print(f"{run}: no measurement phase, skipped")
            continue
        lo, hi = spans[0]
        window = [r for r in ticks if lo <= r["time"] <= hi and not r.get("scene_repeat")]
        step = max(1, len(window) // args.per_run)
        picked = window[step // 2::step][: args.per_run]
        for j, r in enumerate(picked):
            name = f"{run}_{j:02d}.png"
            im = cv2.imread(str(folder / r["scene"]))
            if im is None or im.shape != (480, 640, 3):
                continue
            cv2.imwrite(str(root / name), im)
            rows.append({
                "episode": k, "frame": j, "timestamp": r["time"], "group": f"{args.session}-{run}",
                "session": args.session, "split": "test" if run in args.test_runs else "train",
                "source": "real", "window_ok": True, "phase": "run_measure", "image": name, "tape": False,
                "run": run, "grid_px": round(float(grid_residual(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cam)), 2),
                "state": "unknown"})
        print(f"{run}: {len(picked)} frames from a {hi - lo:.0f} s measurement phase")
    (root / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    shutil.copy(args.calibration, root / "calibration.json")
    print(f"{len(rows)} frames -> {root}")


if __name__ == "__main__":
    main()
