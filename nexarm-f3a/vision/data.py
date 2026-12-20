import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

STATES = ("absent", "standing", "lying", "unknown")


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def records(roots, pending=False, allow_pseudo=False):
    groups, images = {}, set()
    for root in map(Path, roots):
        edits = root / "annotations.jsonl"
        labels = {x["image"]: x for x in read_jsonl(edits)} if edits.exists() else {}
        for r in read_jsonl(root / "frames.jsonl"):
            group = r["group"]
            if groups.setdefault(group, r["split"]) != r["split"]:
                raise ValueError(f"split leakage: {group}")
            identity = group, r.get("frame")
            if identity in images:
                raise ValueError(f"repeated observation: {identity}")
            images.add(identity)
            r["root"] = str(root)
            if r["source"] == "real":
                if r.get("origin") == "pseudo":
                    if r["split"] != "train":
                        raise ValueError("pseudo-labels can only be used for training")
                    if allow_pseudo:
                        yield r
                    continue
                ann = labels.get(r["image"])
                if ann:
                    r.update(ann)
                if not pending and (
                    not ann or ann.get("uncertain") or ann.get("origin") not in ("manual", "assisted")
                ):
                    continue
                if not pending and r["split"] != "train" and ann["origin"] != "manual":
                    raise ValueError("non-independent reference")
            elif r["source"] != "sim":
                raise ValueError("untrusted source")
            yield r


def rgb(r):
    im = cv2.imread(str(Path(r["root"]) / r["image"]))
    if im is None or im.shape != (480, 640, 3):
        raise ValueError(r["image"])
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255


def fingerprint(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps({k: v for k, v in r.items() if k != "root"}, sort_keys=True).encode())
    return h.hexdigest()


class Frames(torch.utils.data.Dataset):
    def __init__(self, rows, augment=False):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image = rgb(r)
        uv = np.array(r["uv"] or np.zeros((3, 2)), dtype=np.float32)
        if self.augment:
            shift = torch.randint(-8, 9, (2,)).numpy()
            image = cv2.warpAffine(
                image,
                np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]),
                (640, 480),
                borderMode=cv2.BORDER_REFLECT,
            )
            uv += shift
            image = np.clip(image * (0.9 + 0.2 * torch.rand(1).item()), 0, 255).astype(np.uint8)
        visible = np.array(r["visible"], bool) & ((uv >= 0) & (uv < [640, 480])).all(1)
        state = r["state"]
        if r["source"] == "sim" and r["bbox"] is None:
            state = "absent"
        return tensor(image), STATES.index(state), uv, visible
