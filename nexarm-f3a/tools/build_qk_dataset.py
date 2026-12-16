"""Merge Queens Kiss teleoperation recordings into one LeRobot v3 dataset and verify it against the sources.

The sources are only read. LeRobot's aggregate_datasets re-indexes the episodes and aggregates the
statistics; video files are copied byte for byte (concatenate_videos=False: no re-encode, no remux, so
frames and timestamps cannot shift). The task text is kept unchanged, because rl/queens_kiss.py checks it.

Afterwards the script verifies, per episode, that lengths, joint data and timestamps are identical to the
source episode, that every video file is byte-identical to its source file with unchanged episode
timestamps, and runs the project's format check (rl.queens_kiss.load_recordings). It writes per-episode
notes (meta/qk_episode_notes.json) and a dataset card (README.md).

Run from nexarm-f3a (the output folder must not exist yet):
    uv run --offline --project plugin --no-sync python tools/build_qk_dataset.py \
        --sources "F:/queens kiss/nexarm_queens_kiss_20261216_162944" "F:/queens kiss/nexarm_queens_kiss_20261216_172134" \
        --out "F:/queens kiss/nexarm_queenskiss_v1" --replay-json old.json new.json

The output name deliberately does not start with nexarm_queens_kiss_: record-queens-kiss.cmd continue picks
the newest folder with that prefix and must never append to the merged dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"   # a missing local file must fail, never trigger a Hub download
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CAMS = ("observation.images.scene", "observation.images.wrist")
FPS = 30


def read_parquets(folder: Path) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in sorted(folder.rglob("*.parquet"))], ignore_index=True)


def episodes(root: Path) -> pd.DataFrame:
    return read_parquets(root / "meta" / "episodes").sort_values("episode_index").reset_index(drop=True)


def episode_digest(rows: pd.DataFrame) -> str:
    parts = [np.stack(rows[k].to_numpy()).astype(np.float32) for k in ("observation.state", "action")]
    parts.append(rows["timestamp"].to_numpy(np.float32)[:, None])
    parts.append(rows["frame_index"].to_numpy(np.float32)[:, None])
    return hashlib.sha1(np.ascontiguousarray(np.concatenate(parts, 1)).tobytes()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def video_path(root: Path, cam: str, chunk: int, file: int) -> Path:
    return root / "videos" / cam / f"chunk-{int(chunk):03d}" / f"file-{int(file):03d}.mp4"


def merge(sources: list[Path], out: Path) -> None:
    from lerobot.datasets.aggregate import aggregate_datasets

    aggregate_datasets(repo_ids=[f"local/{s.name}" for s in sources], aggr_repo_id=f"local/{out.name}",
                       roots=sources, aggr_root=out, concatenate_videos=False)


def verify(sources: list[Path], out: Path) -> list[dict]:
    """Episode-by-episode comparison with the sources; returns the source mapping of every merged episode."""
    dst_eps, dst_data = episodes(out), read_parquets(out / "data")
    if not np.array_equal(dst_eps["episode_index"].to_numpy(), np.arange(len(dst_eps))):
        raise ValueError("merged episode indices are not 0..N-1")
    if not np.array_equal(dst_data["index"].to_numpy(), np.arange(len(dst_data))):
        raise ValueError("merged frame indices are not 0..N-1")
    mapping, k, hashed = [], 0, {}
    for src in sources:
        src_eps, src_data = episodes(src), read_parquets(src / "data")
        for _, se in src_eps.iterrows():
            de = dst_eps.iloc[k]
            if int(de["length"]) != int(se["length"]):
                raise ValueError(f"episode {k}: length {de['length']} != source {src.name}/{se['episode_index']}")
            s_rows = src_data[src_data["episode_index"] == se["episode_index"]].sort_values("frame_index")
            d_rows = dst_data[dst_data["episode_index"] == k].sort_values("frame_index")
            if episode_digest(s_rows) != episode_digest(d_rows) or not (d_rows["task_index"] == 0).all():
                raise ValueError(f"episode {k}: joint data / timestamps differ from {src.name}/{se['episode_index']}")
            for cam in CAMS:
                for edge in ("from_timestamp", "to_timestamp"):
                    if not np.isclose(de[f"videos/{cam}/{edge}"], se[f"videos/{cam}/{edge}"], atol=1e-6):
                        raise ValueError(f"episode {k}: {cam} {edge} moved during the merge")
                pair = (video_path(src, cam, se[f"videos/{cam}/chunk_index"], se[f"videos/{cam}/file_index"]),
                        video_path(out, cam, de[f"videos/{cam}/chunk_index"], de[f"videos/{cam}/file_index"]))
                if pair not in hashed:
                    hashed[pair] = sha256(pair[0]) == sha256(pair[1])
                if not hashed[pair]:
                    raise ValueError(f"episode {k}: {pair[1].name} of {cam} is not identical to {pair[0]}")
            mapping.append({"episode": k, "source": src.name, "source_episode": int(se["episode_index"]),
                            "session": int(se["meta/episodes/file_index"]), "length_s": round(int(se["length"]) / FPS, 2)})
            k += 1
    if k != len(dst_eps):
        raise ValueError(f"merged dataset has {len(dst_eps)} episodes, the sources {k}")
    print(f"verified: {k} episodes identical to their sources (joint data, timestamps), "
          f"{len(hashed)} video files byte-identical", flush=True)
    return mapping


def notes(mapping: list[dict], replay_files: list[Path] | None, sources: list[Path]) -> dict:
    replay = {}
    for src, path in zip(sources, replay_files or [], strict=False):
        rep = json.loads(path.read_text(encoding="utf-8"))
        replay[src.name] = {int(r["episode"]): r for r in rep["rows"]}
    for m in mapping:
        flags = []
        if m["length_s"] < 10:
            flags.append("short: probably incomplete (Esc during recording)")
        if m["length_s"] > 30:
            flags.append("long (> 30 s): check the video, possibly a second attempt")
        r = replay.get(m["source"], {}).get(m["source_episode"])
        if r is not None:
            m["sim_phase1_passed"] = bool(r["phase1_passed"])
            m["sim_failed_checks"] = r["failed_checks"]
        m["flags"] = flags
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"episodes": mapping, "sim_replay": {"what": "open-loop replay of `action` in the MuJoCo V3 twin "
                                                        "(rl/check_qk_replays.py, nominal scene, no randomization)",
                                                "commit": commit} if replay else None}


CARD = """---
license: {license}
task_categories:
- robotics
tags:
- LeRobot
- nexarm
- chess
- teleoperation
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# NexArm Queens Kiss ({n_ep} teleoperated episodes)

Real-robot demonstrations of the **Queens Kiss** task on a NexArm 6-DoF arm, recorded by leader-follower
teleoperation with [LeRobot](https://github.com/huggingface/lerobot) (format v3.0). The arm picks up the white
piece on d5, knocks over the black king on e5 with it, places the piece upright on e5, then picks up the
fallen king and tosses it into the red box next to the board. Three bystander pieces must stay in place.

| | |
|---|---|
| Robot | `{robot}` (NexArm follower, native joint degrees, gripper 0..100) |
| Episodes / frames | {n_ep} / {n_fr} at {fps} Hz ({minutes:.1f} min) |
| Episode length | {lmin:.1f}-{lmax:.1f} s, median {lmed:.1f} s |
| Cameras | `observation.images.scene` (fixed), `observation.images.wrist`; 640x480, AV1, {fps} fps |
| `observation.state` | measured follower joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper |
| `action` | leader command in the same joint order and units |
| Task text | `{task}` |

The task text is stored exactly as recorded. The MuJoCo twin of the project models the gripped white piece as the queen (hence "Queens Kiss").

## Sources

Merged without re-encoding from {n_src} recordings of 2026-12-16 (video files copied byte for byte):

{sources}

`meta/qk_episode_notes.json` maps every episode to its source recording, source episode and recording
session and lists flags and the result of an open-loop replay in the calibrated MuJoCo twin.

## Known issues

{issues}
"""


def write_card(out: Path, sources: list[Path], mapping: list[dict], license_id: str) -> None:
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    task = pd.read_parquet(out / "meta" / "tasks.parquet").index[0]
    L = np.array([m["length_s"] for m in mapping])
    src_lines = []
    for s in sources:
        eps = [m for m in mapping if m["source"] == s.name]
        sessions = sorted({m["session"] for m in eps})
        src_lines.append(f"- `{s.name}`: {len(eps)} episodes -> {eps[0]['episode']}-{eps[-1]['episode']} "
                         f"({len(sessions)} recording session{'s' if len(sessions) > 1 else ''})")
    issues = [f"- Episode {m['episode']} ({m['source']} #{m['source_episode']}, {m['length_s']} s): {'; '.join(m['flags'])}"
              + (f"; open-loop sim phase 1 {'passed' if m['sim_phase1_passed'] else 'failed'}" if 'sim_phase1_passed' in m else '')
              for m in mapping if m["flags"]]
    p1 = [m for m in mapping if "sim_phase1_passed" in m]
    if p1:
        ok = sum(m["sim_phase1_passed"] for m in p1)
        issues.append(f"- Open-loop sim replay: phase 1 (piece upright on e5, king knocked over) passes in {ok}/{len(p1)} "
                      f"episodes; the open-loop king toss never lands in the box (needs closed-loop control).")
    issues.append("- About 100 episodes were planned; the second recording has 45 (reason unknown: discarded "
                  "attempts or an interrupted session).")
    (out / "README.md").write_text(CARD.format(
        license=license_id, n_ep=info["total_episodes"], n_fr=info["total_frames"], fps=info["fps"],
        minutes=info["total_frames"] / info["fps"] / 60, lmin=L.min(), lmax=L.max(), lmed=float(np.median(L)),
        robot=info["robot_type"], task=task, n_src=len(sources), sources="\n".join(src_lines),
        issues="\n".join(issues)), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-json", type=Path, nargs="*", help="one replay report per source (optional)")
    parser.add_argument("--license", default="unknown")
    args = parser.parse_args()
    sources = [s.resolve() for s in args.sources]
    out = args.out.resolve()
    if out.exists():
        parser.error(f"{out} already exists")
    if out in sources or any(out.is_relative_to(s) for s in sources):
        parser.error("the output must not be inside a source")
    if args.replay_json and len(args.replay_json) != len(sources):
        parser.error("--replay-json needs one file per source")

    merge(sources, out)
    mapping = verify(sources, out)
    from rl.queens_kiss import load_recordings

    dataset, demos = load_recordings(out)
    print(f"format check OK: {len(demos)} episodes, {len(dataset)} frames", flush=True)
    del dataset, demos
    payload = notes(mapping, args.replay_json, sources)
    (out / "meta" / "qk_episode_notes.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    write_card(out, sources, mapping, args.license)
    print(f"-> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
