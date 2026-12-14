"""Export a MuJoCo simulation replay of a real LeRobot dataset as a LeRobot v3.0 dataset.

Replays episodes from a reference LeRobot v3.0 dataset (default: ../local/V1SchachBauer_clean)
in the MuJoCo chess scene and writes a new LeRobot v3.0 dataset via the official
LeRobotDataset.create / add_frame / save_episode / finalize API with identical video encoding
and metadata schema (AV1 / SVT-AV1 via PyAV, 640x480, yuv420p, 30 fps, g=2, crf=30, preset=12).

Provenance metadata (git commit, sim_camera.json SHA-256, seed, source dataset, episodes,
command, timestamp) is written to a sibling JSON file next to the dataset directory
(never inside meta/).

Usage:
    uv run --project plugin --with mujoco python cloud/sim_record.py
    uv run --project plugin --with mujoco python cloud/sim_record.py --episodes 4 --seed 42
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ.setdefault("SVT_LOG", "1")

import av
import mujoco
import numpy as np
import pandas as pd
import pandas.core.arrays.arrow.extension_types  # noqa: F401  # must load before HF datasets unregisters arrow ext
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
CLOUD_DIR = Path(__file__).resolve().parent
if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))

from lerobot.configs.video import RGBEncoderConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

import sim as sim_module  # noqa: E402
from joint_map import JointMap, dataset_mapping  # noqa: E402
from sim import (  # noqa: E402
    DEFAULT_CAMERA_CONFIG,
    DEFAULT_CONFIG,
    KEYS,
    SCHACH_DIR,
    MujocoRobot,
)

DEFAULT_SOURCE = REPO_ROOT.parent / "local" / "V1SchachBauer_clean"
GDRIVE_OUT_DIR = Path(r"H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction\lerobot\local")
DEFAULT_SCENE = SCHACH_DIR / "chess_scene.xml"
DEFAULT_NAME_PREFIX = "V1SchachBauer_sim"


def resolve_default_out_dir() -> Path:
    """Prefer $HF_LEROBOT_HOME/local or Google Drive local dir when accessible, else ../local."""
    candidates: list[Path] = []
    env_home = os.environ.get("HF_LEROBOT_HOME")
    if env_home:
        candidates.append(Path(env_home) / "local")
    candidates.append(GDRIVE_OUT_DIR)
    for cand in candidates:
        try:
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return REPO_ROOT.parent / "local"


DEFAULT_OUT_DIR = resolve_default_out_dir()

# Features created automatically by LeRobotDatasetMetadata.create via DEFAULT_FEATURES.
AUTO_FEATURE_KEYS = frozenset({"timestamp", "frame_index", "episode_index", "index", "task_index"})


def parse_episode_selection(spec: list[str] | None, available: list[int]) -> list[int]:
    """Parse episode selectors like ['4'], ['0,1,2'], or ['0-5', '8'] into sorted unique ints."""
    if not spec:
        return list(available)

    selected: list[int] = []
    avail_set = set(available)
    for token in spec:
        for part in str(token).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if lo > hi:
                    raise ValueError(f"Invalid episode range '{part}': start > end")
                for ep in range(lo, hi + 1):
                    if ep not in avail_set:
                        raise ValueError(f"Episode {ep} not in source dataset (available: {available})")
                    if ep not in selected:
                        selected.append(ep)
            else:
                ep = int(part)
                if ep not in avail_set:
                    raise ValueError(f"Episode {ep} not in source dataset (available: {available})")
                if ep not in selected:
                    selected.append(ep)
    if not selected:
        raise ValueError("Episode selection resolved to an empty list.")
    return selected


def build_output_path(
    out_dir: Path,
    name_prefix: str = DEFAULT_NAME_PREFIX,
    explicit_out: Path | None = None,
    now: dt.datetime | None = None,
) -> Path:
    """Resolve and validate the output dataset directory path (must contain 'sim' in its name)."""
    if explicit_out is not None:
        target = Path(explicit_out)
    else:
        stamp = (now or dt.datetime.now()).strftime("%Y%m%d_%H%M%S")
        target = Path(out_dir) / f"{name_prefix}_{stamp}"
        if target.exists():
            suffix = 1
            while (Path(out_dir) / f"{name_prefix}_{stamp}_{suffix}").exists():
                suffix += 1
            target = Path(out_dir) / f"{name_prefix}_{stamp}_{suffix}"

    if "sim" not in target.name.lower():
        raise ValueError(
            f"Output dataset folder name must contain 'sim' to avoid confusion with real data: {target.name!r}"
        )
    return target


def provenance_path_for(dataset_dir: Path) -> Path:
    """Return the sibling provenance JSON path next to dataset_dir (never inside meta/)."""
    return dataset_dir.parent / f"{dataset_dir.name}_provenance.json"


def sha256_file(path: Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo_dir: Path = REPO_ROOT) -> tuple[str, bool | None]:
    """Return (HEAD commit hash, is_dirty) without modifying git state."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit, bool(status)
    except Exception:
        return "unknown", None


def load_reference_metadata(source: Path) -> tuple[dict[str, Any], pd.DataFrame, dict[int, str]]:
    """Read info.json, episodes table, and task_index -> task string mapping from reference dataset."""
    info_path = source / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Reference dataset meta/info.json not found: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    ep_files = sorted((source / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"No episode metadata parquet files found under {source / 'meta' / 'episodes'}")
    episodes_df = pd.concat((pq.read_table(p).to_pandas() for p in ep_files), ignore_index=True)
    episodes_df = episodes_df.sort_values("episode_index").reset_index(drop=True)

    tasks_path = source / "meta" / "tasks.parquet"
    task_map: dict[int, str] = {}
    if tasks_path.is_file():
        tasks_df = pq.read_table(tasks_path).to_pandas()
        for task_text, row in tasks_df.iterrows():
            task_map[int(row["task_index"])] = str(task_text)

    return info, episodes_df, task_map


def load_episode_dataframe(source: Path, episode_row: pd.Series, info: dict[str, Any]) -> pd.DataFrame:
    """Load and sort the parquet rows for a single episode from the reference dataset."""
    chunk_idx = int(episode_row["data/chunk_index"])
    file_idx = int(episode_row["data/file_index"])
    data_rel = info["data_path"].format(chunk_index=chunk_idx, file_index=file_idx)
    df = pq.read_table(source / data_rel).to_pandas()
    ep_idx = int(episode_row["episode_index"])
    ep_df = df[df["episode_index"] == ep_idx].sort_values("frame_index").reset_index(drop=True)
    return ep_df


def build_user_features(ref_info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract user-defined feature specs from reference info.json for LeRobotDataset.create."""
    features: dict[str, dict[str, Any]] = {}
    for key, spec in ref_info["features"].items():
        if key in AUTO_FEATURE_KEYS:
            continue
        cleaned = {
            "dtype": spec["dtype"],
            "shape": tuple(spec["shape"]),
            "names": copy.deepcopy(spec.get("names")),
        }
        features[key] = cleaned
    return features


def build_rgb_encoder_config(ref_info: dict[str, Any]) -> RGBEncoderConfig:
    """Reconstruct RGBEncoderConfig matching the reference dataset's video.* metadata."""
    for spec in ref_info["features"].values():
        if spec.get("dtype") == "video" and isinstance(spec.get("info"), dict):
            return RGBEncoderConfig.from_video_info(spec["info"])
    return RGBEncoderConfig(
        vcodec="av1",
        pix_fmt="yuv420p",
        g=2,
        crf=30,
        preset=12,
        fast_decode=0,
        video_backend="pyav",
        extra_options={},
    )


def _seed_robot_cameras(robot: MujocoRobot, seed: int, episode_index: int) -> None:
    """Deterministically reseed CameraModel RNGs per episode so outputs are reproducible."""
    cameras = getattr(robot, "cameras", None)
    if not isinstance(cameras, dict):
        return
    for cam_idx, cam_name in enumerate(sorted(cameras)):
        cam = cameras[cam_name]
        if hasattr(cam, "rng"):
            cam.rng = np.random.default_rng(int(seed) + int(episode_index) * 100 + cam_idx)


def _read_episode_scene_frame0(
    source: Path,
    episode_row: pd.Series,
    ref_info: dict[str, Any],
) -> np.ndarray | None:
    """Decode only Frame 0 of the reference episode's scene camera for automatic piece-layout detection."""
    key = "videos/observation.images.scene"
    if f"{key}/chunk_index" not in episode_row or f"{key}/file_index" not in episode_row:
        return None
    video_path_tpl = ref_info.get("video_path")
    if not video_path_tpl:
        return None
    rel = video_path_tpl.format(
        video_key="observation.images.scene",
        chunk_index=int(episode_row[f"{key}/chunk_index"]),
        file_index=int(episode_row[f"{key}/file_index"]),
    )
    mp4_path = source / rel
    if not mp4_path.is_file():
        return None

    from_ts = float(episode_row.get(f"{key}/from_timestamp", 0.0))
    fps = float(ref_info.get("fps", 30))
    tol = 0.5 / fps

    with av.open(str(mp4_path), mode="r") as container:
        stream = container.streams.video[0]
        if from_ts > 0.0:
            container.seek(max(0, int((from_ts - 0.1) * av.time_base)), backward=True)
        last_frame: np.ndarray | None = None
        for frame in container.decode(stream):
            last_frame = frame.to_ndarray(format="rgb24")
            ts = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
            if ts + tol >= from_ts:
                return last_frame
        return last_frame


def _apply_initial_episode_state(
    robot: MujocoRobot,
    episode_index: int,
    first_state: np.ndarray,
    real_scene_frame0: np.ndarray | None = None,
) -> dict[str, str]:
    """Reset MuJoCo, detect Frame-0 piece layout, and initialize arm pose without disturbing pieces."""
    robot.reset()
    detected_layout: dict[str, str] = {}
    if real_scene_frame0 is not None and hasattr(robot, "initialize_pieces_from_frame"):
        detected_layout = robot.initialize_pieces_from_frame(real_scene_frame0)

    if hasattr(robot, "set_initial_pose"):
        robot.set_initial_pose([float(v) for v in first_state])
    else:
        first_q = robot.to_sim([float(v) for v in first_state])
        robot.data.qpos[robot.qpos] = first_q
        left_jaw_id = robot.model.joint("left_jaw_slide_joint").qposadr[0]
        robot.data.qpos[left_jaw_id] = first_q[5]
        robot.data.ctrl[:] = first_q
        mujoco.mj_forward(robot.model, robot.data)
    return detected_layout


def replay_camera_config(source: Path, path: Path | None = None, *, drive: str = "state") -> dict:
    """Select the recording session's board, cameras, lighting and contact geometry."""
    from sim_camera import load_config

    cfg = load_config(path or DEFAULT_CAMERA_CONFIG, dataset=source.resolve().name)
    # Measured state already contains the response delay of the real servos.
    if drive == "action" and "action_dynamics" in cfg:
        cfg.setdefault("physics", {}).update(cfg["action_dynamics"])
    return cfg


def replay_mapping(source: Path, info: dict) -> JointMap | None:
    """Only translate at the simulator boundary. Dataset labels stay in the source frame."""
    path = dataset_mapping(source)
    if path is None:
        if "so101" in source.name.lower():
            raise ValueError(f"{source}: missing meta/so101_mapping.json")
        return None
    for key in ("observation.state", "action"):
        if info["features"][key]["names"] != KEYS:
            raise ValueError(f"{key}: unexpected joint order, expected {KEYS}")
    return JointMap.load(path)


def robot_values(values: np.ndarray, mapping: JointMap | None) -> np.ndarray:
    if mapping is None:
        return values
    return np.asarray([mapping.to_robot(row) for row in values])


def measured_state(robot: MujocoRobot, mapping: JointMap | None) -> np.ndarray:
    state = robot.from_sim(robot.data.qpos[robot.qpos])
    return np.asarray(mapping.to_model(state) if mapping else state, dtype=np.float32)


def _resolve_drive_mode(drive: str) -> str:
    if drive != "auto":
        return drive
    default_drive = getattr(sim_module, "DEFAULT_REPLAY_DRIVE", None)
    if default_drive in ("action", "state"):
        return str(default_drive)
    return "state"


def _resolve_camera_latency(latency_frames: int | None) -> int:
    if latency_frames is not None:
        return max(0, int(latency_frames))
    return max(0, int(getattr(sim_module, "DEFAULT_CAMERA_LATENCY_FRAMES", 2)))


def _render_episode_worker(
    *,
    ep_idx: int,
    source_str: str,
    shard_dir_str: str,
    scene_str: str,
    camera_config_str: str | None,
    config_path_str: str | None,
    raw_render: bool,
    fps: int,
    seed: int,
    drive_mode: str,
    latency: int,
    max_frames: int | None,
) -> dict[str, Any]:
    """Worker process entry point: render one episode to a disk shard with low RAM usage."""
    source = Path(source_str)
    shard_dir = Path(shard_dir_str)
    shard_dir.mkdir(parents=True, exist_ok=True)

    ref_info, episodes_df, task_map = load_reference_metadata(source)
    ep_row = episodes_df[episodes_df["episode_index"] == ep_idx].iloc[0]
    ep_df = load_episode_dataframe(source, ep_row, ref_info)
    if max_frames is not None:
        ep_df = ep_df.iloc[:max_frames].reset_index(drop=True)

    n_frames = len(ep_df)
    actions = np.stack(ep_df["action"].to_numpy()).astype(np.float32)
    real_states = np.stack(ep_df["observation.state"].to_numpy()).astype(np.float32)
    task_indices = ep_df["task_index"].to_numpy(dtype=np.int64)
    tasks = [task_map.get(int(ti), str(ep_row["tasks"][0])) for ti in task_indices]
    mapping = replay_mapping(source, ref_info)
    real_states = robot_values(real_states, mapping)
    commands = real_states if drive_mode == "state" else robot_values(actions, mapping)

    cam_cfg_arg = False if raw_render else replay_camera_config(
        source, Path(camera_config_str) if camera_config_str else None, drive=drive_mode
    )
    robot = MujocoRobot(
        scene=Path(scene_str),
        video=None,
        fps=float(fps),
        config_path=Path(config_path_str) if config_path_str else None,
        camera_config=cam_cfg_arg,
        raw_render=False,
        camera_latency_frames=latency,
    )

    sim_states = np.zeros((n_frames, len(KEYS)), dtype=np.float32)
    scene_path = shard_dir / "scene.zbin"
    wrist_path = shard_dir / "wrist.zbin"

    robot.connect()
    try:
        _seed_robot_cameras(robot, seed=seed, episode_index=ep_idx)
        real_scene_f0 = _read_episode_scene_frame0(source, ep_row, ref_info)
        detected_layout = _apply_initial_episode_state(
            robot, ep_idx, real_states[0], real_scene_frame0=real_scene_f0
        )

        render_fn = robot.render_delayed if hasattr(robot, "render_delayed") else robot.render
        with scene_path.open("wb") as sf, wrist_path.open("wb") as wf:
            for i in range(n_frames):
                sim_states[i] = measured_state(robot, mapping)
                out_scene = np.ascontiguousarray(render_fn("scene"), dtype=np.uint8)
                out_wrist = np.ascontiguousarray(render_fn("wrist"), dtype=np.uint8)
                sz = zlib.compress(out_scene.tobytes(), level=1)
                wz = zlib.compress(out_wrist.tobytes(), level=1)
                sf.write(struct.pack("<I", len(sz)))
                sf.write(sz)
                wf.write(struct.pack("<I", len(wz)))
                wf.write(wz)
                robot.send_action(dict(zip(KEYS, commands[i].tolist(), strict=True)))
                if (i + 1) % 50 == 0 or (i + 1) == n_frames:
                    print(f"  [worker] episode {ep_idx}: {i + 1}/{n_frames} frames", flush=True)
    finally:
        robot.disconnect()

    np.save(shard_dir / "sim_states.npy", sim_states)
    np.save(shard_dir / "actions.npy", actions)
    meta = {
        "ep_idx": int(ep_idx),
        "n_frames": int(n_frames),
        "frame_shape": [480, 640, 3],
        "tasks": tasks,
        "detected_layout": detected_layout,
    }
    (shard_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _ingest_episode_shard(dataset: LeRobotDataset, shard_dir: Path) -> tuple[int, dict[str, str]]:
    """Stream one zlib-compressed episode shard from disk into LeRobotDataset and save_episode."""
    meta = json.loads((shard_dir / "meta.json").read_text(encoding="utf-8"))
    n_frames = int(meta["n_frames"])
    h, w, c = (int(x) for x in meta["frame_shape"])
    tasks: list[str] = meta["tasks"]
    sim_states = np.load(shard_dir / "sim_states.npy")
    actions = np.load(shard_dir / "actions.npy")

    with (shard_dir / "scene.zbin").open("rb") as sf, (shard_dir / "wrist.zbin").open("rb") as wf:
        for i in range(n_frames):
            s_len = struct.unpack("<I", sf.read(4))[0]
            w_len = struct.unpack("<I", wf.read(4))[0]
            scene_img = np.frombuffer(zlib.decompress(sf.read(s_len)), dtype=np.uint8).reshape((h, w, c)).copy()
            wrist_img = np.frombuffer(zlib.decompress(wf.read(w_len)), dtype=np.uint8).reshape((h, w, c)).copy()
            dataset.add_frame(
                {
                    "action": actions[i],
                    "observation.state": sim_states[i],
                    "observation.images.scene": scene_img,
                    "observation.images.wrist": wrist_img,
                    "task": tasks[i],
                }
            )
    dataset.save_episode()
    print(f"Saved episode {meta['ep_idx']} ({n_frames} frames)", flush=True)
    return n_frames, dict(meta["detected_layout"])


def replay_and_export(
    source: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    explicit_out: Path | None = None,
    name_prefix: str = DEFAULT_NAME_PREFIX,
    episodes: list[int] | None = None,
    seed: int = 42,
    scene: Path = DEFAULT_SCENE,
    camera_config: Path | None = DEFAULT_CAMERA_CONFIG,
    config_path: Path | None = DEFAULT_CONFIG,
    raw_render: bool = False,
    drive: str = "auto",
    camera_latency_frames: int | None = None,
    encoder_threads: int = 2,
    streaming_encoding: bool = True,
    encoder_queue_maxsize: int = 4,
    workers: int = 2,
    max_frames: int | None = None,
    command: list[str] | None = None,
) -> tuple[Path, Path]:
    """Replay selected episodes in MuJoCo and write a LeRobot v3.0 dataset + sibling provenance JSON."""
    source = Path(source).resolve()
    ref_info, episodes_df, task_map = load_reference_metadata(source)
    mapping = replay_mapping(source, ref_info)

    available_eps = [int(x) for x in episodes_df["episode_index"].tolist()]
    selected_eps = available_eps if episodes is None else list(episodes)
    for ep in selected_eps:
        if ep not in available_eps:
            raise ValueError(f"Requested episode {ep} not found in {source} (available: {available_eps})")

    target_dir = build_output_path(Path(out_dir), name_prefix=name_prefix, explicit_out=explicit_out)
    if target_dir.resolve() == source:
        raise ValueError("Refusing to write into the reference dataset directory.")

    fps = int(ref_info["fps"])
    robot_type = ref_info.get("robot_type", "nexarm_follower")
    user_features = build_user_features(ref_info)
    rgb_encoder = build_rgb_encoder_config(ref_info)
    drive_mode = _resolve_drive_mode(drive)
    latency = _resolve_camera_latency(camera_latency_frames)
    effective_workers = 1 if (workers <= 1 or len(selected_eps) <= 1) else min(int(workers), len(selected_eps))

    print(
        f"  Quelle: {source}\n"
        f"  Szene:  {Path(scene).resolve()}\n"
        f"  Ziel:   {target_dir.resolve()}\n"
        f"  Episoden: {selected_eps} (drive={drive_mode})",
        flush=True,
    )

    # Pre-sync chess XML assets once before spawning parallel workers to avoid copy races.
    resolved_scene = sim_module.resolve_scene_path(Path(scene))

    dataset = LeRobotDataset.create(
        repo_id=f"local/{target_dir.name}",
        fps=fps,
        features=user_features,
        root=target_dir,
        robot_type=robot_type,
        use_videos=True,
        rgb_encoder=rgb_encoder,
        streaming_encoding=streaming_encoding,
        encoder_queue_maxsize=encoder_queue_maxsize,
        encoder_threads=encoder_threads,
        video_files_size_in_mb=ref_info.get("video_files_size_in_mb"),
        data_files_size_in_mb=ref_info.get("data_files_size_in_mb"),
    )

    total_frames = 0
    detected_layouts: dict[str, dict[str, str]] = {}

    if effective_workers > 1:
        shard_root = target_dir / "_sim_shards_tmp"
        shard_root.mkdir(parents=True, exist_ok=True)
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=effective_workers) as pool:
                pending_iter = iter(selected_eps)
                futures: dict[int, concurrent.futures.Future] = {}

                def _submit_next() -> None:
                    try:
                        ep_idx = next(pending_iter)
                    except StopIteration:
                        return
                    futures[ep_idx] = pool.submit(
                        _render_episode_worker,
                        ep_idx=ep_idx,
                        source_str=str(source),
                        shard_dir_str=str(shard_root / f"ep_{ep_idx:03d}"),
                        scene_str=str(resolved_scene),
                        camera_config_str=str(Path(camera_config).resolve()) if camera_config else None,
                        config_path_str=str(Path(config_path).resolve()) if config_path else None,
                        raw_render=raw_render,
                        fps=fps,
                        seed=seed,
                        drive_mode=drive_mode,
                        latency=latency,
                        max_frames=max_frames,
                    )

                for _ in range(effective_workers):
                    _submit_next()

                for ep_idx in selected_eps:
                    futures[ep_idx].result()
                    shard_dir = shard_root / f"ep_{ep_idx:03d}"
                    n_ep_frames, layout = _ingest_episode_shard(dataset, shard_dir)
                    total_frames += n_ep_frames
                    detected_layouts[str(ep_idx)] = layout
                    shutil.rmtree(shard_dir, ignore_errors=True)
                    _submit_next()
        finally:
            shutil.rmtree(shard_root, ignore_errors=True)
            dataset.finalize()
    else:
        cam_cfg_arg = False if raw_render else replay_camera_config(source, camera_config, drive=drive_mode)
        robot = MujocoRobot(
            scene=resolved_scene,
            video=None,
            fps=float(fps),
            config_path=config_path,
            camera_config=cam_cfg_arg,
            raw_render=False,
            camera_latency_frames=latency,
        )
        robot.connect()
        try:
            for ep_idx in selected_eps:
                ep_row = episodes_df[episodes_df["episode_index"] == ep_idx].iloc[0]
                ep_df = load_episode_dataframe(source, ep_row, ref_info)
                if max_frames is not None:
                    ep_df = ep_df.iloc[:max_frames].reset_index(drop=True)

                actions = np.stack(ep_df["action"].to_numpy()).astype(np.float32)
                real_states = np.stack(ep_df["observation.state"].to_numpy()).astype(np.float32)
                task_indices = ep_df["task_index"].to_numpy(dtype=np.int64)
                real_states = robot_values(real_states, mapping)
                commands = real_states if drive_mode == "state" else robot_values(actions, mapping)

                _seed_robot_cameras(robot, seed=seed, episode_index=ep_idx)
                real_scene_f0 = _read_episode_scene_frame0(source, ep_row, ref_info)
                detected_layouts[str(ep_idx)] = _apply_initial_episode_state(
                    robot, ep_idx, real_states[0], real_scene_frame0=real_scene_f0
                )

                render_fn = robot.render_delayed if hasattr(robot, "render_delayed") else robot.render
                for i in range(len(ep_df)):
                    sim_state = measured_state(robot, mapping)
                    out_scene = np.ascontiguousarray(render_fn("scene"), dtype=np.uint8)
                    out_wrist = np.ascontiguousarray(render_fn("wrist"), dtype=np.uint8)

                    task_text = task_map.get(int(task_indices[i]), str(ep_row["tasks"][0]))
                    dataset.add_frame(
                        {
                            "action": actions[i],
                            "observation.state": sim_state,
                            "observation.images.scene": out_scene,
                            "observation.images.wrist": out_wrist,
                            "task": task_text,
                        }
                    )

                    robot.send_action(dict(zip(KEYS, commands[i].tolist(), strict=True)))
                    total_frames += 1
                    if (i + 1) % 50 == 0 or (i + 1) == len(ep_df):
                        print(f"  episode {ep_idx}: {i + 1}/{len(ep_df)} frames", flush=True)

                dataset.save_episode()
                print(f"Saved episode {ep_idx} ({len(ep_df)} frames)", flush=True)
        finally:
            robot.disconnect()
            dataset.finalize()

    # Losslessly normalize MP4 container timescale to 1/90000 (no re-encoding) to match §2 reference.
    for mp4_path in sorted((target_dir / "videos").rglob("*.mp4")):
        _normalize_mp4_timescale(mp4_path, timescale=90000)

    if mapping:
        shutil.copyfile(mapping.source, target_dir / "meta" / Path(mapping.source).name)
    commit, is_dirty = git_info()
    cfg = {} if raw_render else replay_camera_config(source, camera_config, drive=drive_mode)
    prov = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": is_dirty,
        "sim_camera_sha256": None if raw_render else sha256_file(camera_config),
        "sim_camera_path": None if raw_render else str(Path(camera_config).resolve()) if camera_config else None,
        "seed": int(seed),
        "source_dataset": str(source),
        "joint_mapping_sha256": sha256_file(Path(mapping.source)) if mapping else None,
        "state_source": "simulated",
        "board": cfg.get("board"),
        "physics": cfg.get("physics"),
        "output_dataset": str(target_dir.resolve()),
        "episodes": [int(e) for e in selected_eps],
        "total_episodes": len(selected_eps),
        "total_frames": int(total_frames),
        "drive": drive_mode,
        "camera_latency_frames": int(latency),
        "detected_piece_layouts": detected_layouts,
        "scene": str(Path(scene).resolve()),
        "raw_render": bool(raw_render),
        "encoder_threads": int(encoder_threads),
        "streaming_encoding": bool(streaming_encoding),
        "workers": int(effective_workers),
        "command": list(command) if command is not None else list(sys.argv),
    }
    prov_path = provenance_path_for(target_dir)
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return target_dir, prov_path


def _normalize_mp4_timescale(video_path: Path, timescale: int = 90000) -> None:
    """Losslessly remux MP4 packets to 1/timescale (no re-encoding) so time_base matches §2."""
    target_tb = Fraction(1, timescale)
    with av.open(str(video_path), mode="r") as in_c:
        in_stream = in_c.streams.video[0]
        if in_stream.time_base == target_tb:
            return
        in_tb = in_stream.time_base
        tmp_path = video_path.with_suffix(".timescale.tmp.mp4")
        with av.open(
            str(tmp_path),
            mode="w",
            options={"movflags": "faststart", "video_track_timescale": str(timescale)},
        ) as out_c:
            out_stream = out_c.add_stream_from_template(template=in_stream, opaque=True)
            out_stream.time_base = target_tb
            for pkt in in_c.demux(in_stream):
                if pkt.dts is None:
                    continue
                if pkt.pts is not None:
                    pkt.pts = round(pkt.pts * in_tb / target_tb)
                pkt.dts = round(pkt.dts * in_tb / target_tb)
                if pkt.duration is not None:
                    pkt.duration = round(pkt.duration * in_tb / target_tb)
                pkt.time_base = target_tb
                pkt.stream = out_stream
                out_c.mux(pkt)
    os.replace(tmp_path, video_path)


def inspect_video_stream(video_path: Path) -> dict[str, Any]:
    """Read PyAV container & video stream properties for §2 / §5A verification."""
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        cc = stream.codec_context
        keyframes = [i for i, pkt in enumerate(container.demux(stream)) if pkt.is_keyframe]
        kf_diffs = sorted({b - a for a, b in zip(keyframes, keyframes[1:], strict=False)})
        return {
            "codec": stream.codec.name,
            "profile": cc.profile,
            "width": stream.width,
            "height": stream.height,
            "pix_fmt": stream.pix_fmt,
            "average_rate": str(stream.average_rate),
            "base_rate": str(stream.base_rate),
            "time_base": str(stream.time_base),
            "frames": stream.frames,
            "color_range": cc.color_range,
            "colorspace": cc.colorspace,
            "color_primaries": cc.color_primaries,
            "color_trc": cc.color_trc,
            "keyframe_count": len(keyframes),
            "keyframe_intervals": kf_diffs,
            "major_brand": container.metadata.get("major_brand"),
            "compatible_brands": container.metadata.get("compatible_brands"),
            "encoder": container.metadata.get("encoder"),
        }


def compare_info_json(sim_info: dict[str, Any], ref_info: dict[str, Any]) -> list[str]:
    """Return list of §5A mismatches between sim and reference info.json (excluding episode-count fields)."""
    allowed_diff = {"total_episodes", "total_frames", "splits"}
    mismatches: list[str] = []
    all_keys = sorted(set(sim_info) | set(ref_info))
    for key in all_keys:
        if key in allowed_diff:
            continue
        if sim_info.get(key) != ref_info.get(key):
            mismatches.append(f"{key}: sim={sim_info.get(key)!r} != ref={ref_info.get(key)!r}")
    return mismatches


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        "--dataset",
        dest="source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Reference LeRobot dataset directory (default: {DEFAULT_SOURCE})",
    )
    default_out = resolve_default_out_dir()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out,
        help=f"Parent directory for generated sim dataset (default: {default_out})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Explicit output dataset directory (folder name must contain 'sim')",
    )
    parser.add_argument(
        "--name-prefix",
        type=str,
        default=DEFAULT_NAME_PREFIX,
        help=f"Output folder name prefix (must contain 'sim', default: {DEFAULT_NAME_PREFIX})",
    )
    parser.add_argument(
        "--episodes",
        nargs="+",
        default=None,
        help="Episode indices or ranges to replay, e.g. --episodes 4 or --episodes 0-5 (default: all)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument(
        "--scene",
        type=Path,
        default=DEFAULT_SCENE,
        help=f"MuJoCo scene XML path (default: {DEFAULT_SCENE})",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=DEFAULT_CAMERA_CONFIG,
        help=f"Camera/appearance JSON config (default: {DEFAULT_CAMERA_CONFIG})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Follower inference/calibration YAML (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument("--raw", action="store_true", help="Plain MuJoCo render without CameraModel")
    parser.add_argument(
        "--drive",
        choices=("auto", "action", "state"),
        default="auto",
        help="Replay drive signal: auto (follows sim.py default), action, or state",
    )
    parser.add_argument(
        "--camera-latency-frames",
        type=int,
        default=None,
        help="Camera frame latency in frames (default: sim.CAMERA_LATENCY_FRAMES or 0)",
    )
    parser.add_argument(
        "--encoder-threads",
        type=int,
        default=2,
        help="SVT-AV1 encoder thread count (lp=<N>, default: 2)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel MuJoCo render worker processes across episodes (default: 2; falls back to 1 for 1 episode)",
    )
    parser.add_argument(
        "--no-streaming-encoding",
        action="store_true",
        help="Disable streaming video encoding (write PNGs first)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame cap per episode (for quick smoke tests only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    _, episodes_df, _ = load_reference_metadata(args.source)
    available = [int(x) for x in episodes_df["episode_index"].tolist()]
    selected = parse_episode_selection(args.episodes, available)

    target_dir, prov_path = replay_and_export(
        source=args.source,
        out_dir=args.out_dir,
        explicit_out=args.out,
        name_prefix=args.name_prefix,
        episodes=selected,
        seed=args.seed,
        scene=args.scene,
        camera_config=args.camera_config,
        config_path=args.config,
        raw_render=args.raw,
        drive=args.drive,
        camera_latency_frames=args.camera_latency_frames,
        encoder_threads=args.encoder_threads,
        streaming_encoding=not args.no_streaming_encoding,
        workers=args.workers,
        max_frames=args.max_frames,
        command=sys.argv if argv is None else ["cloud/sim_record.py", *argv],
    )
    print(f"Dataset:    {target_dir}")
    print(f"Provenance: {prov_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
