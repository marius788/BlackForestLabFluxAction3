"""Render a balanced set of 50 V2 training variants on the mounted H: drive."""

import argparse
import csv
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

import sim_record as record
from lerobot.datasets.video_utils import StreamingVideoEncoder
from check_pawn_replays import screen_move
from pawn_variants import VARIANTS, export_candidates, vary_path
from sim import DEFAULT_CAMERA_LATENCY_FRAMES, MujocoRobot

# V2 training split, excluding the five baseline contacts from the housing check.
SOURCES = (
    range(46, 70),
    [i for i in range(19, 40) if i not in (25, 27, 35)],
    [i for i in (*range(19), *range(76, 83)) if i not in (3, 9)],
)
QUOTA = {"fast": 25, "slow": 25}


def schedule():
    order = (i for group in zip_longest(*SOURCES) for i in group if i is not None)
    return [(idx, "slow" if n % 2 else "fast") for n, idx in enumerate(order)]


def candidate(source, info, row, tasks, mapping, idx, variant):
    frame = record.load_episode_dataframe(source, row, info)
    task_id, = frame.task_index.unique()
    states = record.robot_values(np.stack(frame["observation.state"]), mapping)
    return idx, variant, tasks[task_id], vary_path(states, *VARIANTS[variant]), None


def screen(args, info, episodes, tasks, mapping, robot, report):
    candidates = []
    counts = Counter()
    writer = None
    indexed = episodes.set_index("episode_index", drop=False)
    for idx, variant in schedule():
        if counts[variant] >= QUOTA[variant]:
            continue
        item = candidate(args.source, info, indexed.loc[idx], tasks, mapping, idx, variant)
        _, _, task, path, _ = item
        record._apply_initial_episode_state(robot, idx, path[0], None)
        result = screen_move(robot, task, path)
        if result["passed"]:
            candidates.append(item)
            counts[variant] += 1
        if report:
            record_row = dict(episode=idx, variant=variant, speed=VARIANTS[variant][0], frames=len(path), **result)
            if writer is None:
                writer = csv.DictWriter(report, fieldnames=list(record_row))
                writer.writeheader()
            writer.writerow(record_row)
            report.flush()
        print(f"Check {len(candidates)}/50 | {idx} {variant} | {result['failed_checks'] or 'OK'}", flush=True)
        if counts == QUOTA:
            return candidates
    raise RuntimeError(f"Insufficient valid variants: {dict(counts)}. No dataset rendered.")


def saved_plan(args, info, episodes, tasks, mapping):
    """Reuse the original physics decisions, including rejected moves and replacements."""
    with (args.out / "screen.csv").open(encoding="utf-8", newline="") as report:
        rows = [row for row in csv.DictReader(report) if row["passed"] == "True"]
    plan = [(int(row["episode"]), row["variant"]) for row in rows]
    if Counter(v for _, v in plan) != QUOTA or plan != [p for p in schedule() if p in plan]:
        raise RuntimeError("Invalid or incomplete screen.csv")
    indexed = episodes.set_index("episode_index", drop=False)
    candidates = []
    for (idx, variant), row in zip(plan, rows, strict=True):
        item = candidate(args.source, info, indexed.loc[idx], tasks, mapping, idx, variant)
        if (float(row["speed"]) != VARIANTS[variant][0] or len(item[3]) != int(row["frames"])
                or item[2] != "move the white pawn from " + row["move"].replace("-", " to ")):
            raise RuntimeError(f"Source {idx} changed since screening")
        candidates.append(item)
    return candidates


def resume_plan(target, candidates):
    info, episodes, _ = record.load_reference_metadata(target)
    n = info["total_episodes"]
    lengths = [len(c[3]) for c in candidates[:n]]
    if (not 0 < n <= len(candidates) or info["fps"] != 30
            or episodes.episode_index.tolist() != list(range(n))
            or episodes.length.tolist() != lengths or info["total_frames"] != sum(lengths)
            or episodes.dataset_to_index.tolist() != np.cumsum(lengths).tolist()
            or [list(t) for t in episodes.tasks] != [[c[2]] for c in candidates[:n]]):
        raise RuntimeError("Saved episodes do not match screen.csv")
    data = sorted((target / "data").rglob("*.parquet"))
    if sum(pq.read_metadata(p).num_rows for p in data) != sum(lengths):
        raise RuntimeError("Incomplete or unexpected frame data")
    repairs = []
    for camera in ("scene", "wrist"):
        key = f"observation.images.{camera}"
        files = {}
        for _, row in episodes.iterrows():
            path = info["video_path"].format(video_key=key, chunk_index=row[f"videos/{key}/chunk_index"],
                                             file_index=row[f"videos/{key}/file_index"])
            files.setdefault(target / path, []).append(int(row["episode_index"]))
        if set((target / "videos" / key).rglob("*.mp4")) - set(files):
            raise RuntimeError(f"Unexpected {camera} videos")
        for path, indices in files.items():
            expected = sum(lengths[i] for i in indices)
            if not path.exists() or path.stat().st_size == 0:
                if len(indices) != 1:
                    raise RuntimeError(f"Cannot repair a shared video: {path}")
                index = indices[0]
                print(f"Repair needed: {camera} source {candidates[index][0]}, {expected} frames")
                repairs.append((index, camera, path))
                continue
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                if (stream.frames or sum(1 for _ in container.decode(stream))) != expected:
                    raise RuntimeError(f"Unexpected frame count in {path}")
    print(f"Resume: {n}/{len(candidates)} saved ({sum(lengths)} frames), {len(candidates)-n} remaining.")
    if n < len(candidates):
        idx, variant, _, path, _ = candidates[n]
        print(f"Next: source {idx} {variant}, {len(path)} frames", flush=True)
    return n, repairs


def repair_video(target, candidates, robot, mapping, index, camera, dest):
    """Recreate a missing single-episode clip without appending training rows."""
    info, episodes, _ = record.load_reference_metadata(target)
    saved = record.load_episode_dataframe(target, episodes.iloc[index], info)
    idx, _, _, path, _ = candidates[index]
    key = f"observation.images.{camera}"
    encoder = StreamingVideoEncoder(fps=info["fps"], rgb_encoder=record.build_rgb_encoder_config(info),
                                    queue_maxsize=4, encoder_threads=2)
    robot.connect()
    try:
        record._seed_robot_cameras(robot, seed=42, episode_index=index)
        record._apply_initial_episode_state(robot, idx, path[0], None)
        encoder.start_episode([key], target.parent / "_tmp")
        for i, command in enumerate(path):
            state = record.measured_state(robot, mapping)
            frame = robot.render_delayed(camera)
            applied = robot.send_action(dict(zip(record.KEYS, command.tolist(), strict=True)))
            action = [applied[k] for k in record.KEYS]
            action = np.asarray(mapping.to_model(action) if mapping else action, dtype=np.float32)
            if (not np.array_equal(state, saved["observation.state"].iloc[i])
                    or not np.array_equal(action, saved["action"].iloc[i])):
                raise RuntimeError(f"Replay mismatch at frame {i}. Leaving {dest} untouched.")
            encoder.feed_frame(key, np.ascontiguousarray(frame, dtype=np.uint8))
            if (i + 1) % 50 == 0:
                print(f"Repairing {camera} source {idx}: {i+1}/{len(path)}", flush=True)
        clip, _ = encoder.finish_episode()[key]
    finally:
        encoder.close()
        robot.disconnect()
    with av.open(str(clip)) as video:
        if sum(1 for _ in video.decode(video=0)) != len(path):
            raise RuntimeError(f"Incomplete replacement: {clip}")
    if dest.exists() and dest.stat().st_size:
        raise RuntimeError(f"Refusing to replace a nonempty file: {dest}")
    os.replace(clip, dest)
    print(f"Repaired {dest.name} ({camera}, {len(path)} frames)", flush=True)


def verify(target):
    info, episodes, _ = record.load_reference_metadata(target)
    meta = json.loads(record.provenance_path_for(target).read_text(encoding="utf-8"))
    manifest = meta["variants"]
    if (info["total_episodes"] != 50 or len(episodes) != 50
            or len({row["source_episode"] for row in manifest}) != 50
            or Counter(row["variant"] for row in manifest) != QUOTA
            or sum(row["frames"] for row in manifest) != info["total_frames"]):
        raise RuntimeError("Incomplete episode list")
    for camera in ("scene", "wrist"):
        frames = 0
        for path in (target / "videos" / f"observation.images.{camera}").rglob("*.mp4"):
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                if (stream.width, stream.height, stream.average_rate) != (640, 480, 30):
                    raise RuntimeError(f"Unexpected format in {path}")
                frames += sum(1 for _ in container.decode(stream))
        if frames != info["total_frames"]:
            raise RuntimeError(f"Incomplete {camera} video: {frames} frames")
        print(f"{camera}: {frames} frames OK")
    subprocess.run([sys.executable, str(record.REPO_ROOT / "tools/check_f3a_dataset.py"), str(target)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Physics check only, no dataset or files written")
    mode.add_argument("--render", action="store_true", help="Check, render and validate 50 episodes on H:")
    mode.add_argument("--resume", metavar="RUN", help="Continue an interrupted run on H:")
    mode.add_argument("--resume-check", metavar="RUN", help="Read-only check of an interrupted run")
    args = parser.parse_args()
    root = record.GDRIVE_OUT_DIR
    if root.drive.upper() != "H:" or not root.is_dir():
        parser.error(f"Google Drive unavailable: {root}. No local fallback.")
    args.source = root / "nexarm_chess_v2_so101"
    args.camera_config = record.DEFAULT_CAMERA_CONFIG
    cfg = record.replay_camera_config(args.source)
    info, episodes, tasks = record.load_reference_metadata(args.source)
    mapping = record.replay_mapping(args.source, info)
    if info["fps"] != 30 or cfg["board"].get("initial_layout") != "standard" or mapping is None:
        parser.error("Expected V2 at 30 Hz with standard layout and SO-101 mapping")
    run = args.resume if args.resume is not None else args.resume_check
    start = 0
    repairs = []
    if run is not None:
        if not re.fullmatch(r"Schach_V2_Sim50_[0-9]{8}_[0-9]{6}", run) or not (root / run).is_dir():
            parser.error("Expected an existing Schach_V2_Sim50_YYYYMMDD_HHMMSS folder on H:")
        args.out = root / run
        if (args.out / "FERTIG.txt").exists():
            print("Already complete:", args.out)
            return
        candidates = saved_plan(args, info, episodes, tasks, mapping)
        start, repairs = resume_plan(args.out / "sim_variants", candidates)
        if args.resume_check:
            return
    robot = MujocoRobot(record.DEFAULT_SCENE, fps=info["fps"], config_path=record.DEFAULT_CONFIG,
                        camera_config=cfg, camera_latency_frames=DEFAULT_CAMERA_LATENCY_FRAMES)
    if args.check:
        candidates = screen(args, info, episodes, tasks, mapping, robot, None)
        print("Check OK:", len(candidates), "episodes,", sum(len(c[3]) for c in candidates), "frames")
        return

    if args.render:
        args.out = root / datetime.now().strftime("Schach_V2_Sim50_%Y%m%d_%H%M%S")
        args.out.mkdir(exist_ok=False)
    print("Output:", args.out, flush=True)
    # Keep LeRobot/PyAV concatenation files on the same volume as the dataset.
    tmp = args.out / "_tmp"
    tmp.mkdir(exist_ok=True)
    tempfile.tempdir = str(tmp)
    os.environ.update(TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
    # Request wakefulness only while this process is working. The display may turn off.
    set_execution_state = ctypes.windll.kernel32.SetThreadExecutionState
    if not set_execution_state(0x80000001):
        raise OSError("Could not inhibit idle sleep")
    try:
        if args.render:
            with (args.out / "screen.csv").open("x", encoding="utf-8", newline="") as report:
                candidates = screen(args, info, episodes, tasks, mapping, robot, report)
        target = args.out / "sim_variants"
        for repair in repairs:
            repair_video(target, candidates, robot, mapping, *repair)
        # Small chunks avoid rewriting or re-syncing a growing video after every episode.
        export_candidates(args, info, mapping, robot, candidates, video_files_size_in_mb=1, resume_from=start)
        verify(target)
        (args.out / "FERTIG.txt").write_text(
            "50 Episoden geprueft. 25 mit 110 % und 25 mit 90 % Geschwindigkeit.\n"
            "Trainingsordner: sim_variants\nZuordnung: sim_variants_provenance.json\n",
            encoding="utf-8",
        )
        print(f"FERTIG: {target}", flush=True)
    finally:
        set_execution_state(0x80000000)


if __name__ == "__main__":
    main()
