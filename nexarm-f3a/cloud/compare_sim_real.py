"""Replay a recorded episode in the MuJoCo chess scene and put real and sim frames side by side.

Writes a side-by-side video (real scene | sim scene / real wrist | sim wrist) and PNGs
at selected moments. Pass --rendered to inspect an existing export without re-rendering.

    python cloud/compare_sim_real.py --dataset ../local/V1SchachBauer_clean --episode 0
"""

import argparse
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import DEFAULT_CAMERA_LATENCY_FRAMES, DEFAULT_CONFIG, SCHACH_DIR, MujocoRobot, replay_episode  # noqa: E402
from sim_record import (  # noqa: E402
    load_episode_dataframe, load_reference_metadata, provenance_path_for, replay_camera_config, replay_mapping, robot_values,
)


def episode_frames(root: Path, episode: pd.Series, camera: str, length: int) -> list[np.ndarray]:
    key = f"videos/observation.images.{camera}"
    path = (
        root / f"videos/observation.images.{camera}"
        / f"chunk-{int(episode[f'{key}/chunk_index']):03d}"
        / f"file-{int(episode[f'{key}/file_index']):03d}.mp4"
    )
    start = round(float(episode[f"{key}/from_timestamp"]) * 30)
    frames = []
    with av.open(str(path)) as container:
        for number, frame in enumerate(container.decode(container.streams.video[0])):
            if number >= start:
                frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) >= length:
                break
    return frames


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--rendered", type=Path, help="sim_record export with sibling provenance JSON")
    parser.add_argument("--scene", type=Path, default=SCHACH_DIR / "chess_scene.xml")
    parser.add_argument("--out", type=Path, default=Path("simulation_data/03_calibrated_comparison"))
    parser.add_argument("--moments", type=int, default=5)
    parser.add_argument("--use-state", action="store_true", help="replay observation.state instead of action")
    parser.add_argument("--raw", action="store_true", help="plain MuJoCo render, without the real-camera model")
    parser.add_argument("--av1-roundtrip", action="store_true", help="also run slow SVT-AV1 encode/decode before H.264")
    parser.add_argument("--camera-config", type=Path, default=None, help="path to sim_camera.json")
    args = parser.parse_args()

    info, episodes, _ = load_reference_metadata(args.dataset)
    mapping = replay_mapping(args.dataset, info)
    episode = episodes[episodes["episode_index"] == args.episode].iloc[0]
    data = load_episode_dataframe(args.dataset, episode, info)
    length = len(data)
    if args.rendered:
        if args.use_state or args.raw or args.av1_roundtrip or args.camera_config:
            parser.error("Render options cannot be used with --rendered")
        provenance = json.loads(provenance_path_for(args.rendered).read_text(encoding="utf-8"))
        if Path(provenance["source_dataset"]).resolve() != args.dataset.resolve():
            parser.error("The export was made from a different source path")
        if args.episode not in provenance["episodes"]:
            parser.error("Source episode missing from the export")
        sim_idx = provenance["episodes"].index(args.episode)
        _, sim_eps, _ = load_reference_metadata(args.rendered)
        sim_ep = sim_eps[sim_eps["episode_index"] == sim_idx].iloc[0]
        length = int(sim_ep["length"])

    real_scene = episode_frames(args.dataset, episode, "scene", length)
    real_wrist = episode_frames(args.dataset, episode, "wrist", length)
    if not length or len(real_scene) != length or len(real_wrist) != length:
        raise ValueError("Incomplete reference video")
    if args.rendered:
        sims = {cam: episode_frames(args.rendered, sim_ep, cam, length) for cam in ("scene", "wrist")}
        if any(len(frames) != length for frames in sims.values()):
            raise ValueError("Incomplete simulation video")
    else:
        robot = MujocoRobot(
            args.scene, fps=30, config_path=DEFAULT_CONFIG,
            camera_config=False if args.raw else replay_camera_config(
                args.dataset, args.camera_config, drive="state" if args.use_state else "action"
            ),
            camera_latency_frames=DEFAULT_CAMERA_LATENCY_FRAMES,
        )
        robot.connect()
        try:
            result = replay_episode(
                robot, robot_values(np.stack(data["observation.state"]), mapping),
                robot_values(np.stack(data["action"]), mapping), real_scene_frame0=real_scene[0],
                drive_mode="state" if args.use_state else "action",
            )
            sims = {cam: result[cam] for cam in ("scene", "wrist")}
        finally:
            robot.disconnect()

    args.out.mkdir(parents=True, exist_ok=True)
    video_path = args.out / f"episode_{args.episode:03d}_real_vs_sim.mp4"
    if args.av1_roundtrip and not args.raw:
        from sim_camera import codec_roundtrip

        sims = {cam: codec_roundtrip(frames) for cam, frames in sims.items()}

    picks = set(np.linspace(0, length - 1, args.moments).astype(int).tolist())
    with av.open(str(video_path), "w") as out_container:
        stream = out_container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 1280, 960, "yuv420p"
        stream.options = {"crf": "20", "preset": "veryfast"}
        for i in range(length):
            sim_scene, sim_wrist = sims["scene"][i], sims["wrist"][i]
            grid = np.vstack([
                np.hstack([label(real_scene[i], f"REAL scene #{i}"), label(sim_scene, "SIM scene")]),
                np.hstack([label(real_wrist[i], "REAL wrist"), label(sim_wrist, "SIM wrist")]),
            ])
            for packet in stream.encode(av.VideoFrame.from_ndarray(grid, format="rgb24")):
                out_container.mux(packet)
            if i in picks:
                cv2.imwrite(str(args.out / f"episode_{args.episode:03d}_full_{i:04d}.png"), grid[..., ::-1])
        for packet in stream.encode():
            out_container.mux(packet)

    print(f"video: {video_path}")
    print(f"pngs:  {args.out}")


if __name__ == "__main__":
    main()
