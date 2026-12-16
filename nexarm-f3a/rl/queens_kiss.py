"""Record Queens Kiss in LeRobot v3 and validate it at the ACT and RL input boundary.

Run from nexarm-f3a with python -m rl.queens_kiss, via the Windows launchers.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from tools.check_f3a_dataset import EXPECTED_CAMERAS, EXPECTED_NAMES, find_dataset

PREFIX = "nexarm_queens_kiss"
TARGET = 70
FPS = 30
CONTROL_HZ = 10
INSTRUCTION = (
    "Pick up the white pawn, knock over the black king with it, "
    "then pick up the king and toss it into the box."
)
TASK = f"Queens Kiss - {INSTRUCTION}"


def record(root: Path | None = None, completed: int = 0) -> int:
    remaining = TARGET - completed
    if remaining <= 0:
        print(f"{root} hat bereits {completed} Episoden.")
        return 0

    name = root.name if root else PREFIX
    # Continue pre-rename sessions with their original task index.
    task = INSTRUCTION if root and name.startswith("nexarm_chess_arena_") else TASK
    command = [
        *os.environ["F3A_RECORD"].split(),
        "--config_path=config/record.yaml",
        f"--robot.port={os.environ['F3A_FOLLOWER_PORT']}",
        f"--teleop.port={os.environ['F3A_LEADER_PORT']}",
        f"--dataset.repo_id=local/{name}",
        f"--dataset.single_task={task}",
        f"--dataset.num_episodes={remaining}",
        "--dataset.episode_time_s=60",
        os.environ["F3A_DISPLAY"],
    ]
    if root:
        command.extend(["--resume=true", f"--dataset.root={root}"])
    print(f"Queens Kiss | local/{name} | {remaining} Episoden | 60 s + 25 s Reset", flush=True)
    result = subprocess.run(command, check=False)
    if result.returncode == 0:
        print("Nach der Aufnahme mit record-queens-kiss.cmd check pruefen.")
    return result.returncode


def check_schema(dataset) -> None:
    meta = dataset.meta
    if meta.robot_type != "nexarm_follower" or meta.fps != FPS or not meta.total_episodes:
        raise ValueError("Erwartet wird eine NexArm-Aufnahme mit 30 Hz und mindestens einer Episode.")
    if len(dataset) != meta.total_frames or len(meta.episodes) != meta.total_episodes:
        raise ValueError("Frame- oder Episodenzahl weicht von meta/info.json ab.")
    expected_task = INSTRUCTION if dataset.root.name.startswith("nexarm_chess_arena_") else TASK
    if meta.tasks.index.tolist() != [expected_task] or meta.tasks["task_index"].tolist() != [0]:
        raise ValueError("Falsche oder gemischte Aufgaben im Queens-Kiss-Datensatz.")
    for key in ("observation.state", "action"):
        spec = meta.features[key]
        if spec["names"] != EXPECTED_NAMES or tuple(spec["shape"]) != (6,) or spec["dtype"] != "float32":
            raise ValueError(f"{key}: erwartet werden sechs float32-Gelenkwerte in NexArm-Reihenfolge.")
    for key in EXPECTED_CAMERAS:
        spec = meta.features[key]
        if spec["dtype"] != "video" or tuple(spec["shape"]) != (480, 640, 3) or spec["info"]["video.fps"] != FPS:
            raise ValueError(f"{key}: RGB-Video mit 640 x 480 bei 30 Hz erwartet.")


def check_episode(rows, episode: int, start: int, length: int) -> None:
    if length < 2 or len(rows["index"]) != length:
        raise ValueError(f"Episode {episode}: unvollstaendige Aufnahme.")
    frames = np.arange(length)
    if not (
        np.array_equal(rows["index"], start + frames)
        and np.array_equal(rows["frame_index"], frames)
        and np.all(rows["episode_index"] == episode)
        and np.all(rows["task_index"] == 0)
        and np.allclose(rows["timestamp"], frames / FPS, rtol=0, atol=1e-5)
    ):
        raise ValueError(f"Episode {episode}: Index, Aufgabe oder Zeitstempel fehlerhaft.")
    for key in ("observation.state", "action"):
        values = rows[key]
        if values.shape != (length, 6) or not np.isfinite(values).all():
            raise ValueError(f"Episode {episode}: ungueltige Werte in {key}.")
        if np.any(np.abs(values[:, :5]) > 180) or np.any((values[:, 5] < 0) | (values[:, 5] > 100)):
            raise ValueError(f"Episode {episode}: {key} ausserhalb Grad / Greifer 0..100.")


def load_recordings(root: Path):
    """Return the camera dataset and 10 Hz demonstration inputs in the native NexArm frame.

    Each step starts at a recorded frame. The target is the next command at the
    control rate, clamped to the episode's final frame as in rl/make_demos.py.
    Camera observations are read on demand with dataset[int(demo['index'][step])].
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if (root / "meta" / "so101_mapping.json").exists():
        raise ValueError("Queens Kiss erwartet die urspruenglichen NexArm-Werte.")
    if not (root / "meta" / "info.json").is_file():
        raise ValueError(f"Fehlende Metadaten in {root}.")
    dataset = LeRobotDataset(f"local/{root.name}", root=root, video_backend="pyav")
    check_schema(dataset)
    table = dataset.hf_dataset.with_format("numpy")
    demos = []
    start = 0
    for episode, meta in enumerate(dataset.meta.episodes):
        length = int(meta["length"])
        end = start + length
        if (meta["episode_index"], meta["dataset_from_index"], meta["dataset_to_index"]) != (
            episode, start, end
        ):
            raise ValueError(f"Episode {episode}: Luecke oder Ueberlappung in den Metadaten.")
        rows = table[start:end]
        check_episode(rows, episode, start, length)
        for key in EXPECTED_CAMERAS:
            duration = meta[f"videos/{key}/to_timestamp"] - meta[f"videos/{key}/from_timestamp"]
            if not np.isclose(duration * FPS, length, rtol=0, atol=0.5):
                raise ValueError(f"Episode {episode}: Videolaenge von {key} passt nicht zu den Gelenkdaten.")
        # Read both views through the same PyAV decoder used for ACT, including resumed shards.
        for index in (start, end - 1):
            sample = dataset[index]
            for camera in EXPECTED_CAMERAS:
                if tuple(sample[camera].shape) != (3, 480, 640):
                    raise ValueError(f"Episode {episode}: falsche Bildgroesse bei {camera}.")
        stride = FPS // CONTROL_HZ
        frames = np.arange(0, length - 1, stride)
        targets = rows["action"][np.minimum(frames + stride, length - 1)]
        states = rows["observation.state"][frames]
        demos.append({
            "episode": episode,
            "index": start + frames,
            "state": states,
            "target": targets,
            "delta": np.diff(targets, axis=0, prepend=states[:1]),
        })
        start = end
    if start != len(dataset):
        raise ValueError("Unzugeordnete Frames am Ende der Aufnahme.")
    return dataset, demos


def train_act(root: Path) -> None:
    from lerobot.common.train_utils import update_last_checkpoint
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts import lerobot_train

    def mark_latest(checkpoint: Path) -> None:
        try:
            update_last_checkpoint(checkpoint)
        except OSError as error:
            # The numbered checkpoint is complete before LeRobot creates its optional link.
            if getattr(error, "winerror", None) != 1314:
                raise
            (checkpoint.parent / "last.txt").write_text(checkpoint.name, encoding="utf-8")

    config = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=f"local/{root.name}", root=str(root), video_backend="pyav"),
        policy=ACTConfig(push_to_hub=False),
        job_name="queens_kiss_act",
        steps=30_000,
        save_freq=5_000,
        num_workers=0,
    )
    lerobot_train.update_last_checkpoint = mark_latest
    try:
        lerobot_train.train(config)
    finally:
        lerobot_train.update_last_checkpoint = update_last_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "continue", "check", "train"))
    parser.add_argument("dataset", nargs="?", help="Ordnername oder Pfad, Standard ist die letzte Aufnahme")
    args = parser.parse_args()
    if args.mode == "record":
        return record()

    root = find_dataset(args.dataset or None, PREFIX).resolve()
    print(f"Queens Kiss | {root}", flush=True)
    # A missing local shard must fail validation rather than trigger a Hub download.
    os.environ["HF_HUB_OFFLINE"] = "1"
    dataset, demos = load_recordings(root)
    count = len(demos)
    steps = sum(len(demo["index"]) for demo in demos)
    print(f"Format OK | {count} Episoden | {len(dataset)} Frames | {steps} RL-Schritte bei 10 Hz", flush=True)
    del dataset, demos
    if args.mode == "continue":
        return record(root, count)
    if args.mode == "train":
        train_act(root)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        sys.exit(f"Queens Kiss - Fehler: {error}")
