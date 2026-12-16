"""Stream a real / saved baseline / new replay mosaic for each V2 pawn move."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import av
import cv2
import numpy as np
import sim_record as record
from audit_gripper_replay import REPRESENTATIVES, SPEEDS, hold_bounds
from compare_sim_real import label
from gripper_replay import MODES, camera_config, prepare_replay
from sim import DEFAULT_CAMERA_LATENCY_FRAMES, KEYS, MujocoRobot

CAMERAS = ("scene", "wrist")


class Frames:
    """Read synchronized episode images by PTS, retaining one RGB frame."""

    def __init__(self, stack, root, info, episode, camera, first):
        key = f"observation.images.{camera}"
        meta = f"videos/{key}"
        rel = info["video_path"].format(
            video_key=key,
            chunk_index=int(episode[f"{meta}/chunk_index"]),
            file_index=int(episode[f"{meta}/file_index"]),
        )
        container = stack.enter_context(av.open(str(root / rel)))
        stream = container.streams.video[0]
        stream.thread_count = 2
        self.fps = info["fps"]
        self.start = round(float(episode[f"{meta}/from_timestamp"]) * self.fps)
        self.length = int(episode.length)
        self.index = -1
        self.rgb = None
        seek = int((self.start + first) / (self.fps * stream.time_base))
        container.seek(seek, stream=stream, backward=True)
        self.decoded = container.decode(stream)

    def get(self, index):
        if not self.index <= index < self.length:
            raise ValueError(f"Invalid video index {index}")
        while self.index < index:
            frame = next(self.decoded, None)
            if frame is None or frame.pts is None:
                raise ValueError(f"Missing video frame {index}")
            self.index = round(frame.pts * frame.time_base * self.fps) - self.start
            if self.index == index:
                self.rgb = frame.to_ndarray(format="rgb24")
        if self.index != index:
            raise ValueError(f"Unexpected video timestamp at {index}: found {self.index}")
        return self.rgb


def comparison(robot, source, info, real_ep, baseline, sim_info, sim_ep, row, replay, mode, out):
    delay = robot.camera_latency_frames
    close, release = hold_bounds(100 - replay.state[:, -1])
    start, stop = max(0, close - 25), min(len(replay.state), release + 35)
    representative = {
        start: "approach",
        close: "close",
        (close + release) // 2: "carry",
        release: "release",
        stop - 1: "settled",
    }
    idx = int(real_ep.episode_index)
    stem = f"{row['move']}_{idx}_{row['variant']}"
    record._seed_robot_cameras(robot, seed=42, episode_index=int(sim_ep.episode_index))
    record._apply_initial_episode_state(robot, idx, replay.state[0])
    with ExitStack() as stack:
        real = {
            cam: Frames(stack, source, info, real_ep, cam, int(replay.source_frames[start]))
            for cam in CAMERAS
        }
        old = {cam: Frames(stack, baseline, sim_info, sim_ep, cam, start) for cam in CAMERAS}
        path = out / (stem + ".mp4")
        output = stack.enter_context(av.open(str(path), mode="w"))
        stream = output.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 1920, 960, "yuv420p"
        stream.thread_count = 2
        stream.options = {"crf": "21", "preset": "veryfast"}
        for i, command in enumerate(replay.commands[:stop]):
            images = {cam: robot.render_delayed(cam) for cam in CAMERAS} if i >= start - delay else {}
            if i >= start:
                source_frame = int(round(replay.source_frames[i]))
                mosaic = np.vstack(
                    [
                        np.hstack(
                            [
                                label(real[cam].get(source_frame), f"Real {cam} | {source_frame}"),
                                label(old[cam].get(i), f"State {cam} | {i}"),
                                label(images[cam], f"{mode} {cam} | {i}"),
                            ]
                        )
                        for cam in CAMERAS
                    ]
                )
                for packet in stream.encode(av.VideoFrame.from_ndarray(mosaic, format="rgb24")):
                    output.mux(packet)
                if i in representative:
                    image = out / f"{stem}_{representative[i]}.jpg"
                    if not cv2.imwrite(str(image), cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Could not write {image}")
            robot.send_action(dict(zip(KEYS, command, strict=True)))
        for packet in stream.encode():
            output.mux(packet)
    with av.open(str(path)) as output:
        stream = output.streams.video[0]
        stream.thread_count = 2
        if (stream.width, stream.height, stream.average_rate) != (1920, 960, 30):
            raise RuntimeError(f"Unexpected comparison format: {path}")
        if sum(1 for _ in output.decode(stream)) != stop - start:
            raise RuntimeError(f"Incomplete comparison: {path}")
    print(f"{path}: {stop - start} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drive", choices=MODES[1:], required=True)
    args = parser.parse_args()
    source = record.GDRIVE_OUT_DIR / "nexarm_chess_v2_so101"
    baseline = args.baseline_run / "sim_variants"
    if args.out.drive.upper() != "H:":
        parser.error("The comparison output must be on H:")
    with (args.baseline_run / "screen.csv").open(encoding="utf-8", newline="") as file:
        selected = [
            (i, row)
            for i, row in enumerate(r for r in csv.DictReader(file) if r["passed"] == "True")
            if int(row["episode"]) in REPRESENTATIVES
        ]
    if len(selected) != len(REPRESENTATIVES):
        raise ValueError("Missing representative moves in baseline screen plan")
    info, episodes, _ = record.load_reference_metadata(source)
    sim_info, sim_episodes, _ = record.load_reference_metadata(baseline)
    real = episodes.set_index("episode_index", drop=False)
    saved = sim_episodes.set_index("episode_index", drop=False)
    mapping = record.replay_mapping(source, info)
    args.out.mkdir(parents=True, exist_ok=False)
    robot = MujocoRobot(
        record.DEFAULT_SCENE,
        camera_config=camera_config(source, args.drive),
        camera_latency_frames=DEFAULT_CAMERA_LATENCY_FRAMES,
    )
    robot.connect()
    try:
        for synthetic_index, row in selected:
            real_ep = real.loc[int(row["episode"])]
            frame = record.load_episode_dataframe(source, real_ep, info)
            replay = prepare_replay(frame, mapping, args.drive, SPEEDS[row["variant"]])
            comparison(
                robot,
                source,
                info,
                real_ep,
                baseline,
                sim_info,
                saved.loc[synthetic_index],
                row,
                replay,
                args.drive,
                args.out,
            )
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
