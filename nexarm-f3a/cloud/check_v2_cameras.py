"""Check projected board corners against annotated V2 training images at replay time."""

import argparse
import json
from pathlib import Path

import numpy as np

import sim_record as record
from sim import DEFAULT_CAMERA_LATENCY_FRAMES, KEYS, MujocoRobot
from sim_metrics import board_grid_to_world, project_world_to_fisheye

POINTS = Path(__file__).resolve().parents[1] / "simulation_data" / "v2_camera_points.json"
FIT = (5, 33, 52)
CHECK = (7, 34, 53)


def errors(robot, states, samples):
    """Measure at the same pre-action pose and FIFO delay as the exported video."""
    record._apply_initial_episode_state(robot, samples[0]["episode"], states[0])
    cursor = 0
    for sample in sorted(samples, key=lambda s: s["frame"]):
        target = max(0, sample["frame"] - DEFAULT_CAMERA_LATENCY_FRAMES)
        if sample["frame"] >= len(states):
            raise ValueError(f"Missing annotated frame {sample['frame']}")
        while cursor < target:
            robot.send_action(dict(zip(KEYS, states[cursor].tolist(), strict=True)))
            cursor += 1
        camera = sample["camera"]
        cam = robot.data.camera(camera)
        points = np.asarray(sample["points"])
        xyz = board_grid_to_world(points[:, :2], robot.camera_cfg["board"])
        xyz[:, 2] += 0.0007  # visible tile top, above the collision slab
        uv = project_world_to_fisheye(xyz, cam.xpos, cam.xmat, robot.camera_cfg[camera])
        yield camera, np.linalg.norm(uv - points[:, 2:], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    cfg = record.replay_camera_config(args.source)
    if cfg.get("active_profile") != "nexarm_chess_v2_so101":
        parser.error("Expected the nexarm_chess_v2_so101 dataset and camera profile")
    info, episodes, _ = record.load_reference_metadata(args.source)
    mapping = record.replay_mapping(args.source, info)
    samples = json.loads(POINTS.read_text(encoding="utf-8"))
    # Isolate the optical change. Keep board and physics identical between runs.
    baseline = record.replay_camera_config(Path("V1SchachBauer_clean"))
    old = {**cfg, "scene": baseline["scene"], "wrist": baseline["wrist"]}
    robots = [MujocoRobot(record.DEFAULT_SCENE, fps=info["fps"], config_path=record.DEFAULT_CONFIG,
                          camera_config=profile) for profile in (old, cfg)]
    print("split,camera,points,old_median_px,v2_median_px")
    for split, ids in (("fit", FIT), ("check", CHECK)):
        results = {"scene": [[], []], "wrist": [[], []]}
        for idx in ids:
            row = episodes[episodes.episode_index == idx].iloc[0]
            data = record.load_episode_dataframe(args.source, row, info)
            states = record.robot_values(np.stack(data["observation.state"]), mapping)
            selected = [sample for sample in samples if sample["episode"] == idx]
            for i, robot in enumerate(robots):
                for camera, distances in errors(robot, states, selected):
                    results[camera][i].extend(distances)
        for camera, (before, after) in results.items():
            print(f"{split},{camera},{len(after)},{np.median(before):.2f},{np.median(after):.2f}")


if __name__ == "__main__":
    main()
