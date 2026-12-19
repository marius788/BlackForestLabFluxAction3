"""Protocol checks on the guided Dec 17 session, kept separate from point ground truth."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2

from .dashboard import frames
from .geometry import SceneCamera
from .inference import NeuralPoseProvider, OpenCVPoseProvider, Stability, grid_residual


def run(args):
    report = json.loads(args.calibration.read_text())
    cam = SceneCamera(report["camera"])
    ref = cv2.imread(str(next(args.session.glob("01_referenz_*/0000.png"))))[:, :, ::-1]
    methods = {"opencv": OpenCVPoseProvider(ref, cam)}
    methods.update({f"net{i}": NeuralPoseProvider(w, cam) for i, w in enumerate(args.weights)})
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {name: Counter() for name in methods}
    with (args.out / "observations.jsonl").open("x") as f:
        for folder in sorted(args.session.iterdir()):
            if not (folder / "frames.jsonl").is_file():
                continue
            # Never evaluate the OpenCV reference against itself.
            step = int(folder.name[:2])
            if step == 1:
                continue
            kind = "lying" if step <= 11 else "standing" if step == 12 else "absent" if step == 15 else "roll"
            for model in methods.values():
                model.gate = Stability()
                model.last = None
            for i, (t, im) in enumerate(frames(str(folder))):
                err = grid_residual(im, cam)
                for name, model in methods.items():
                    p = model(im, t, report["accepted"] and err < 3)
                    s = summary[name]
                    s[kind] += 1
                    s[kind + "_as_lying"] += int(p.lying)
                    s[kind + "_eligible"] += int(p.rejection_reason in ("settling", "moving", None))
                    s[kind + "_released"] += int(p.valid)
                    print(
                        json.dumps(
                            {
                                "method": name,
                                "take": folder.name,
                                "frame": i,
                                "t": t,
                                "grid_px": err,
                                "protocol": kind,
                                "estimate": asdict(p),
                            }
                        ),
                        file=f,
                    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("session", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--calibration", type=Path, required=True)
    run(p.parse_args())
