"""Try variations of recorded joint paths in MuJoCo. No hardware or model server."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

import sim_record as record
from check_pawn_replays import screen_move
from sim import DEFAULT_CAMERA_LATENCY_FRAMES, KEYS, MujocoRobot

VARIANTS = {"pan_minus": (1, -3), "pan_plus": (1, 3), "slow": (0.9, 0), "fast": (1.1, 0)}


def vary_path(states, speed, pan_deg):
    """Resample at fixed camera FPS and bend the approach before the first grasp."""
    if not 0.8 <= speed <= 1.2 or abs(pan_deg) > 5:
        raise ValueError("Expected speed 0.8..1.2 and pan within +/-5 degrees")
    if len(states) < 3 or states.shape[1:] != (6,) or not np.isfinite(states).all():
        raise ValueError("Expected a finite NexArm trajectory of shape (N, 6)")
    frames = np.arange(len(states))
    t = np.linspace(0, frames[-1], round(frames[-1] / speed) + 1)
    path = np.column_stack([np.interp(t, frames, col) for col in states.T])
    # End the perturbation before the gripper closes. Ignore an initially closed rest pose.
    opened = np.flatnonzero(states[:, 5] < 65)
    closing = np.flatnonzero((frames > opened[0]) & (states[:, 5] >= 75)) if opened.size else []
    if not len(closing) or closing[0] < 10:
        raise ValueError("No distinct approach before closing the gripper")
    phase = np.clip(t / (0.8 * closing[0]), 0, 1)
    path[:, 0] += pan_deg * np.sin(np.pi * phase) ** 2
    return path


def export_candidates(args, info, mapping, robot, candidates, *, video_files_size_in_mb=None, resume_from=0,
                      initial_states=None, provenance=None):
    """Replay screened paths, labeling actions with the targets accepted by MuJoCo."""
    target = args.out / "sim_variants"
    options = dict(
        repo_id="local/sim_variants", root=target,
        rgb_encoder=record.build_rgb_encoder_config(info), streaming_encoding=True,
        encoder_queue_maxsize=4, encoder_threads=2,
    )
    if resume_from:
        dataset = record.LeRobotDataset.resume(**options, video_backend="pyav")
    else:
        dataset = record.LeRobotDataset.create(
            **options, fps=info["fps"], robot_type=info["robot_type"],
            features=record.build_user_features(info), use_videos=True,
            video_files_size_in_mb=video_files_size_in_mb,
        )
    manifest = []
    robot.connect()
    try:
        for index, (idx, variant, task, path, image) in enumerate(candidates):
            record._seed_robot_cameras(robot, seed=42, episode_index=index)
            initial_state = path[0] if initial_states is None else initial_states[idx]
            layout = record._apply_initial_episode_state(robot, idx, initial_state, image)
            speed, pan = VARIANTS[variant]
            manifest.append(dict(episode_index=index, source_episode=idx, variant=variant,
                                 speed=speed, pan_deg=pan, frames=len(path), initial_layout=layout))
            if index < resume_from:
                continue
            for i, command in enumerate(path):
                state = record.measured_state(robot, mapping)
                scene = robot.render_delayed("scene")
                wrist = robot.render_delayed("wrist")
                applied = robot.send_action(dict(zip(KEYS, command.tolist(), strict=True)))
                action = [applied[key] for key in KEYS]
                if mapping:
                    action = mapping.to_model(action)
                dataset.add_frame({
                    "observation.state": state,
                    "action": np.asarray(action, dtype=np.float32),
                    "observation.images.scene": np.ascontiguousarray(scene, dtype=np.uint8),
                    "observation.images.wrist": np.ascontiguousarray(wrist, dtype=np.uint8),
                    "task": task,
                })
                if (i + 1) % 50 == 0:
                    print(f"Rendering {idx} {variant}: {i + 1}/{len(path)}", flush=True)
            dataset.save_episode()
            print(f"Saved {index + 1}/{len(candidates)} (source {idx}, {variant})", flush=True)
    finally:
        robot.disconnect()
        dataset.finalize()
    if mapping:
        shutil.copyfile(mapping.source, target / "meta" / Path(mapping.source).name)
    for video in (target / "videos").rglob("*.mp4"):
        record._normalize_mp4_timescale(video)
    metadata = dict(source_dataset=str(args.source.resolve()), variants=manifest,
                    action_source="simulator_setpoint", state_source="simulated", board=robot.camera_cfg["board"],
                    camera_latency_frames=robot.camera_latency_frames, seed=42,
                    physics=robot.camera_cfg.get("physics"),
                    sim_camera_sha256=record.sha256_file(args.camera_config))
    if provenance is not None:
        metadata.update(provenance)
    record.provenance_path_for(target).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest)} synthetic episodes to {target.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--camera-config", type=Path, default=record.DEFAULT_CAMERA_CONFIG)
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--render", action="store_true", help="Write passing variants as a LeRobot dataset")
    args = parser.parse_args()
    info, episodes, tasks = record.load_reference_metadata(args.source)
    mapping = record.replay_mapping(args.source, info)
    selected = record.parse_episode_selection(args.episodes, episodes.episode_index.tolist())
    robot = MujocoRobot(record.DEFAULT_SCENE, fps=info["fps"], config_path=record.DEFAULT_CONFIG,
                        camera_config=record.replay_camera_config(args.source, args.camera_config),
                        camera_latency_frames=DEFAULT_CAMERA_LATENCY_FRAMES)
    candidates = []
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "screen.csv").open("w", encoding="utf-8", newline="") as f:
        writer = None
        for idx in selected:
            row = episodes[episodes.episode_index == idx].iloc[0]
            data = record.load_episode_dataframe(args.source, row, info)
            task_id, = data.task_index.unique()
            states = record.robot_values(np.stack(data["observation.state"]), mapping)
            image = record._read_episode_scene_frame0(args.source, row, info)
            if image is None:
                raise ValueError(f"Missing scene image for episode {idx}")
            for variant in ["baseline", *dict.fromkeys(args.variants)]:
                speed, pan = VARIANTS.get(variant, (1, 0))
                path = vary_path(states, speed, pan)
                record._apply_initial_episode_state(robot, idx, path[0], image)
                result = {"episode": idx, "speed": speed, "pan_deg": pan, "frames": len(path),
                          **screen_move(robot, tasks[task_id], path)}
                if result["passed"] and variant != "baseline":
                    candidates.append((idx, variant, tasks[task_id], path, image))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
                print(idx, speed, pan, result["failed_checks"] or "OK", flush=True)
    print(f"{len(candidates)} passing variants (excluding baselines)")
    if args.render and candidates:
        export_candidates(args, info, mapping, robot, candidates)


if __name__ == "__main__":
    main()
