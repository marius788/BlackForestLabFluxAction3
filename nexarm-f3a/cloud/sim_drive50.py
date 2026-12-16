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
import mujoco
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import sim_record as record
from lerobot.datasets.video_utils import StreamingVideoEncoder
from check_pawn_replays import screen_move
from gripper_replay import MODES, TRAIN_EPISODES, camera_config, prepare_replay
from pawn_variants import VARIANTS, export_candidates, vary_path
from sim import DEFAULT_CALIBRATION, DEFAULT_CAMERA_LATENCY_FRAMES, MJCF_DIR, MujocoRobot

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


def candidate(source, info, row, tasks, mapping, idx, variant, *, drive="state", initial_states=None):
    frame = record.load_episode_dataframe(source, row, info)
    task_id, = frame.task_index.unique()
    if drive != "state":
        speed, _ = VARIANTS[variant]
        replay = prepare_replay(frame, mapping, drive, speed)
        initial_states[idx] = replay.state[0].copy()
        return idx, variant, tasks[task_id], replay.commands, None
    states = record.robot_values(np.stack(frame["observation.state"]), mapping)
    return idx, variant, tasks[task_id], vary_path(states, *VARIANTS[variant]), None


def screen(args, info, episodes, tasks, mapping, robot, report, *, drive="state", initial_states=None):
    candidates = []
    counts = Counter()
    writer = None
    indexed = episodes.set_index("episode_index", drop=False)
    order = schedule()
    if drive != "state":
        # Try the other speed and the remaining training sources if screening
        # rejects moves. Each source can contribute at most one accepted variant.
        first = dict(order)
        order += [(idx, v) for idx in TRAIN_EPISODES for v in QUOTA if first.get(idx) != v]
    used = set()
    for idx, variant in order:
        if counts[variant] >= QUOTA[variant] or idx in used:
            continue
        item = candidate(args.source, info, indexed.loc[idx], tasks, mapping, idx, variant,
                         drive=drive, initial_states=initial_states)
        _, _, task, path, _ = item
        initial_state = path[0] if initial_states is None else initial_states[idx]
        record._apply_initial_episode_state(robot, idx, initial_state, None)
        options = {} if drive == "state" else {"strict_physics": True}
        result = screen_move(robot, task, path, **options)
        if result["passed"]:
            candidates.append(item)
            used.add(idx)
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


def verify(target, *, candidates=None, robot=None, mapping=None):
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
        key = f"observation.images.{camera}"
        for path in (target / "videos" / key).rglob("*.mp4"):
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                if (stream.width, stream.height, stream.average_rate) != (640, 480, 30):
                    raise RuntimeError(f"Unexpected format in {path}")
                first_pts = None
                for index, frame in enumerate(container.decode(stream)):
                    if candidates is not None:
                        if frame.pts is None:
                            raise RuntimeError(f"Missing video timestamp in {path}")
                        if first_pts is None:
                            first_pts = frame.pts
                        time = (frame.pts - first_pts) * frame.time_base
                        if abs(float(time) - index / 30) > float(frame.time_base):
                            raise RuntimeError(f"Nonuniform video timestamps in {path}, frame {index}")
                    frames += 1
        if frames != info["total_frames"]:
            raise RuntimeError(f"Incomplete {camera} video: {frames} frames")
        if candidates is not None:
            duration = episodes[f"videos/{key}/to_timestamp"] - episodes[f"videos/{key}/from_timestamp"]
            if not np.allclose(duration, episodes.length / 30, atol=1e-4, rtol=0):
                raise RuntimeError(f"Video ranges do not match the frame clock for {camera}")
        print(f"{camera}: {frames} frames OK")
    if candidates is not None:
        saved_map = record.replay_mapping(target, info)
        if (info["fps"] != 30 or saved_map is None
                or record.sha256_file(Path(saved_map.source)) != record.sha256_file(Path(mapping.source))):
            raise RuntimeError("SO-101 mapping or frame clock changed during export")
        for camera in ("scene", "wrist"):
            if info["features"][f"observation.images.{camera}"]["shape"] != [480, 640, 3]:
                raise RuntimeError(f"Unexpected size for camera {camera}")
        shards = sorted((target / "data").rglob("*.parquet"))
        frames = pd.concat(pq.read_table(path).to_pandas() for path in shards)
        if sorted(frames.episode_index.unique()) != list(range(len(candidates))):
            raise RuntimeError("Frame data does not match episode manifest")
        for index, episode in frames.groupby("episode_index"):
            _, _, _, commands, _ = candidates[index]
            episode = episode.sort_values("frame_index")
            expected = np.array([mapping.to_model(robot.from_sim(robot.to_sim(command))) for command in commands],
                                dtype=np.float32)
            if (not np.array_equal(episode.frame_index, np.arange(len(commands)))
                    or not np.allclose(episode.timestamp, np.arange(len(commands)) / 30, atol=1e-5, rtol=0)
                    or not np.array_equal(np.stack(episode.action), expected)
                    or not np.isfinite(np.stack(episode["observation.state"])).all()):
                raise RuntimeError(f"Invalid actions, states or timestamps in episode {index}")
    subprocess.run([sys.executable, str(record.REPO_ROOT / "tools/check_f3a_dataset.py"), str(target)], check=True)


def replay_provenance(args, mapping):
    meshes = (MJCF_DIR / "../../assets/meshes/visual").resolve()
    files = (
        args.camera_config, record.DEFAULT_CONFIG, DEFAULT_CALIBRATION, Path(mapping.source),
        args.source / "meta/info.json", args.source / "meta/tasks.parquet",
        record.DEFAULT_SCENE, record.DEFAULT_SCENE.with_name("board.xml"),
        record.DEFAULT_SCENE.with_name("pieces.xml"), MJCF_DIR / "nexarm.xml", MJCF_DIR / "workcell.xml",
        *sorted(meshes.glob("*.stl")), *sorted((args.source / "data").rglob("*.parquet")),
        *sorted((args.source / "meta/episodes").rglob("*.parquet")),
    )
    commit, dirty = record.git_info()
    return dict(replay_mode=args.drive, git_commit=commit, git_dirty=dirty,
                mujoco_version=mujoco.__version__,
                inputs_sha256={str(path): record.sha256_file(path) for path in files},
                replay_code_sha256={path: record.sha256_file(Path(__file__).with_name(path)) for path in (
                    "sim_drive50.py", "gripper_replay.py", "pawn_variants.py", "sim.py", "sim_physics.py",
                    "sim_scene.py", "sim_camera.py", "sim_record.py", "joint_map.py", "check_pawn_replays.py",
                )},
                camera_seed_rule="42 + 100 * output_episode_index + camera_index (scene=0, wrist=1)",
                command_channels=("state_arm_and_action_gripper" if args.drive.startswith("hybrid") else "real_action"),
                dataset_timebase="30 Hz; pre-action state; camera lag from capture profile",
                speed_resampling="linear state; zero-order hold source actions; both endpoints preserved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Physics check only, no dataset or files written")
    mode.add_argument("--render", action="store_true", help="Check, render and validate 50 episodes on H:")
    mode.add_argument("--resume", metavar="RUN", help="Continue an interrupted run on H:")
    mode.add_argument("--resume-check", metavar="RUN", help="Read-only check of an interrupted run")
    parser.add_argument("--drive", choices=MODES, default="state", help="Replay commands for a new run")
    args = parser.parse_args()
    if args.drive != "state" and (args.resume or args.resume_check):
        parser.error("--resume and --resume-check use the original state-replay plan")
    root = record.GDRIVE_OUT_DIR
    if root.drive.upper() != "H:" or not root.is_dir():
        parser.error(f"Google Drive unavailable: {root}. No local fallback.")
    args.source = root / "nexarm_chess_v2_so101"
    args.camera_config = record.DEFAULT_CAMERA_CONFIG
    cfg = camera_config(args.source, args.drive)
    info, episodes, tasks = record.load_reference_metadata(args.source)
    mapping = record.replay_mapping(args.source, info)
    if info["fps"] != 30 or cfg["board"].get("initial_layout") != "standard" or mapping is None:
        parser.error("Expected V2 at 30 Hz with standard layout and SO-101 mapping")
    run = args.resume if args.resume is not None else args.resume_check
    start = 0
    repairs = []
    initial_states = None if args.drive == "state" else {}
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
        candidates = screen(args, info, episodes, tasks, mapping, robot, None, drive=args.drive,
                            initial_states=initial_states)
        print("Check OK:", len(candidates), "episodes,", sum(len(c[3]) for c in candidates), "frames")
        return

    if args.render:
        suffix = "" if args.drive == "state" else f"_{args.drive}"
        args.out = root / datetime.now().strftime(f"Schach_V2_Sim50{suffix}_%Y%m%d_%H%M%S")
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
                candidates = screen(args, info, episodes, tasks, mapping, robot, report, drive=args.drive,
                                    initial_states=initial_states)
        target = args.out / "sim_variants"
        for repair in repairs:
            repair_video(target, candidates, robot, mapping, *repair)
        # Small chunks avoid rewriting or re-syncing a growing video after every episode.
        provenance = None if args.drive == "state" else replay_provenance(args, mapping)
        export_candidates(args, info, mapping, robot, candidates, video_files_size_in_mb=1, resume_from=start,
                          initial_states=initial_states, provenance=provenance)
        verify(target, **({} if provenance is None else dict(candidates=candidates, robot=robot, mapping=mapping)))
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
