"""Read-only input. Decode by video PTS, never by an episode-global file offset."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

VIDEO = "videos/observation.images.scene/"


def window(actions, toss, fps):
    closed = actions[:, 5] > 50
    opens = np.flatnonzero(closed[:-1] & ~closed[1:]) + 1
    closes = np.flatnonzero(~closed[:-1] & closed[1:]) + 1
    pairs = [(i, opens[opens > i][0]) for i in closes if (opens > i).any()]
    if toss:
        return 0, pairs[0][0] if pairs else min(len(actions), fps), bool(pairs)
    if not pairs:
        return 0, len(actions), False
    release = pairs[0][1]
    close = next((i for i, _ in pairs if i > release + 3), len(actions))
    return max(pairs[0][0], release - round(0.4 * fps)), close, close < len(actions)


def requests(root, stride):
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    meta = pq.read_table(root / "meta/episodes").to_pylist()
    notes = root / "meta/qk_episode_notes.json"
    source = {r["episode"]: r for r in json.loads(notes.read_text())["episodes"]} if notes.exists() else {}
    if len(meta) != info["total_episodes"] or len({m["episode_index"] for m in meta}) != len(meta):
        raise ValueError("episode metadata incomplete or duplicated")
    files = defaultdict(list)
    cache = {}
    for m in sorted(meta, key=lambda m: m["episode_index"]):
        ep = m["episode_index"]
        path = root / info["data_path"].format(
            chunk_index=m["data/chunk_index"], file_index=m["data/file_index"]
        )
        if path not in cache:
            cache[path] = pq.read_table(
                path, columns=["episode_index", "frame_index", "timestamp", "action", "index"]
            )
        t = cache[path]
        t = t.filter(np.asarray(t["episode_index"]) == ep).sort_by("frame_index")
        if len(t) != m["length"] or not np.array_equal(
            np.asarray(t["index"]), np.arange(m["dataset_from_index"], m["dataset_to_index"])
        ):
            raise ValueError(f"bad data range {ep}")
        start, end = m[VIDEO + "from_timestamp"], m[VIDEO + "to_timestamp"]
        ts = start + np.asarray(t["timestamp"], dtype=float)
        if np.any(np.diff(ts) <= 0) or ts[-1] >= end + 1e-4:
            raise ValueError(f"bad timestamp range {ep}")
        vp = root / info["video_path"].format(
            video_key="observation.images.scene",
            chunk_index=m[VIDEO + "chunk_index"],
            file_index=m[VIDEO + "file_index"],
        )
        toss = "king_toss" in root.name
        a, b, ok = window(np.stack(t["action"].to_pylist()), toss, fps)
        note = source.get(ep, {})
        session = note.get("source", root.name)
        original = note.get("source_episode", ep)
        # Hold out the second session completely, validation from complete episodes in session one.
        split = "test" if session.endswith(("172134", "173148")) else "val" if original % 5 == 0 else "train"
        for k in sorted(set(range(a, b, stride)) | {b - 1}):
            if k < a:
                continue
            files[vp].append(
                {
                    "episode": ep,
                    "frame": k,
                    "timestamp": float(ts[k]),
                    "group": f"{session}-{original}",
                    "session": session,
                    "split": split,
                    "source": "real",
                    "window_ok": ok,
                    "video": str(vp.relative_to(root)),
                    "phase": "toss" if toss else "handover",
                }
            )
    return fps, files


def decode(path, wanted, fps):
    items = iter(sorted(wanted, key=lambda r: r["timestamp"]))
    target = next(items, None)
    with av.open(str(path), mode="r") as video:
        stream = video.streams.video[0]
        stream.thread_count = 4
        for f in video.decode(stream):
            if target is None:
                break
            pts = float(f.pts * stream.time_base)
            delta = pts - target["timestamp"]
            if delta < -0.5 / fps:
                continue
            if delta > 0.5 / fps:
                raise ValueError(f"missing video frame: {target}, next pts={pts}")
            yield dict(target, pts=pts), f.to_ndarray(format="bgr24")
            target = next(items, None)
    if target is not None:
        raise ValueError(f"short video {path}: {target}")


def extract(root, out, stride=6, limit=6):
    if out.resolve().drive.upper() == "F:" or out.resolve().is_relative_to(root.resolve()):
        raise ValueError("use a separate output outside the recording drive")
    if stride < 1 or limit < 1:
        raise ValueError("stride and limit must be positive")
    fps, files = requests(root, stride)
    out.mkdir(parents=True, exist_ok=False)
    seen = defaultdict(list)
    with (out / "frames.jsonl").open("x", encoding="utf8") as dest:
        for path, tasks in files.items():
            print(path, len(tasks), flush=True)
            # Sample throughout the entire interval. Keep spare candidates after each
            # target for deduplication, e.g. if the arm pauses in front of the camera.
            by_group = defaultdict(list)
            for task in tasks:
                by_group[task["group"]].append(task)
            for group in by_group.values():
                for j, task in enumerate(group):
                    task["quota"] = 1 + j * (limit - 1) // max(1, len(group) - 1)
            for row, bgr in decode(path, tasks, fps):
                if bgr.shape != (480, 640, 3):
                    raise ValueError(bgr.shape)
                small = cv2.resize(
                    cv2.cvtColor(bgr[185:, 70:535], cv2.COLOR_BGR2GRAY),
                    (116, 74),
                    interpolation=cv2.INTER_AREA,
                )
                past = seen[row["group"]]
                if len(past) >= row.pop("quota") or any(cv2.absdiff(small, x).mean() < 2.0 for x in past):
                    continue
                past.append(small)
                row["image"] = f"e{row['episode']:03d}_f{row['frame']:05d}.png"
                if not cv2.imwrite(str(out / row["image"]), bgr):
                    raise OSError("write failed")
                print(json.dumps(row), file=dest, flush=True)
    print(len(seen), "episodes", sum(map(len, seen.values())), "images")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--limit", type=int, default=6)
    a = p.parse_args()
    extract(a.root, a.out, a.stride, a.limit)
