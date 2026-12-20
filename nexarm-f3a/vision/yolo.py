"""Optional Ultralytics adapter. Export native images plus three visibility-aware points."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml

from .data import STATES, records


def line(r):
    if r["state"] == "absent":
        return ""
    uv = np.asarray(r["uv"])
    visible = np.asarray(r["visible"], bool)
    if not visible.any():
        return ""
    if r.get("bbox"):
        x, y, X, Y = r["bbox"]
    else:
        # Human keypoints do not specify a tight contour, use a training-only padded box.
        x, y = np.maximum(uv[visible].min(0) - 16, 0)
        X, Y = np.minimum(uv[visible].max(0) + 16, [640, 480])
    values = [STATES.index(r["state"]) - 1, (x + X) / 1280, (y + Y) / 960, (X - x) / 640, (Y - y) / 480]
    for (u, v), ok in zip(uv, visible, strict=True):
        values.extend((u / 640, v / 480, 2) if ok else (0, 0, 0))
    return " ".join(str(x) for x in values) + "\n"


def export(data, out):
    out.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val", "test"):
        for folder in ("images", "labels"):
            (out / folder / split).mkdir(parents=True)
    for i, r in enumerate(records(data)):
        if r["state"] != "absent" and not any(r["visible"]):
            continue
        src = Path(r["root"]) / r["image"]
        name = f"{i:07d}"
        shutil.copyfile(src, out / "images" / r["split"] / (name + src.suffix))
        (out / "labels" / r["split"] / (name + ".txt")).write_text(line(r))
    cfg = {
        "path": out.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": list(STATES[1:]),
        "kpt_shape": [3, 3],
        "flip_idx": [0, 1, 2],
    }
    (out / "king.yaml").write_text(yaml.safe_dump(cfg))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path, nargs="+")
    p.add_argument("--model", help="local YOLO pose weights, omit for export only")
    args = p.parse_args()
    export(args.data, args.out)
    if args.model:
        from ultralytics import YOLO

        YOLO(args.model, task="pose").train(
            data=str((args.out / "king.yaml").resolve()),
            project=str(args.out.resolve()),
            name="run",
            exist_ok=False,
            imgsz=640,
            epochs=50,
            patience=8,
            seed=47,
            batch=8,
            amp=True,
            fliplr=0.0,
            mosaic=0.0,
            mixup=0.0,
            scale=0.05,
            translate=0.03,
        )
