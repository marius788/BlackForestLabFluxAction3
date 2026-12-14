"""Write the joint ranges of a training dataset to config/joint_limits.json for the client's range guard.

    python cloud/make_joint_limits.py "H:\\...\\lerobot\\local\\V1SchachBauer_clean"
    python cloud/make_joint_limits.py "H:\\...\\lerobot\\local\\nexarm_chess_v2_so101" --quantiles
    python cloud/make_joint_limits.py path/to/meta/stats.json --out config/joint_limits.json

The range per joint is the union of the recorded `action` and `observation.state` min/max, so it
covers every pose the model saw in training. With --quantiles it is the union of q01..q99 instead:
the 1 % most extreme frames (for example episodes that start from the folded park pose) no longer
widen the range. Given a dataset directory, these quantiles are computed from the frames themselves;
given only a stats.json, its q01/q99 are used (LeRobot aggregates those per episode, which puts them
close to min/max). cloud/client.py adds a margin (--range-margin, default 5 degrees) and stops a run
when a plan leaves this range. Regenerate the file whenever the model is trained on other data.

Given a dataset directory, it also writes start_pose: per joint the median of the first
observation.state of every episode. cloud/client.py --home drives the arm there before a run, so the
model starts where its demonstrations started. With several tasks the pose is moved, joint by joint,
into the q01..q99 state range of every task: all instructions can then be tested from the same pose
without one of them starting outside its own demonstrations.

Everything is written in the robot frame, the arm's own degrees, because the client works in it.
A dataset converted to SO-101 conventions (meta/so101_mapping.json, see cloud/joint_map.py) is
converted back; cloud/server.py does the same conversion for the model.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_map import JOINTS, JointMap, dataset_mapping  # noqa: E402


def start_pose(first_states: list[list[float]]) -> list[float]:
    """Per joint median of the episodes' first states (robust against one odd episode)."""
    if not first_states:
        raise ValueError("no episodes")
    return [statistics.median(values) for values in zip(*first_states, strict=True)]


def read_frames(dataset: Path, columns: list[str]):
    """The given columns of all frames of a LeRobot v3 dataset, or None if it has no data files."""
    import pandas as pd

    files = sorted((dataset / "data").glob("*/*.parquet"))
    if not files:
        return None
    return pd.concat([pd.read_parquet(file, columns=columns) for file in files])


def first_states(dataset: Path, frames=None) -> list[list[float]]:
    """observation.state of frame 0 of every episode in a LeRobot v3 dataset."""
    if frames is None:
        frames = read_frames(dataset, ["episode_index", "frame_index", "observation.state"])
    if frames is None:
        return []
    first = frames.sort_values(["episode_index", "frame_index"]).groupby("episode_index").first()
    return [[float(value) for value in state] for state in first["observation.state"]]


def frame_ranges(frames, names: list[str], quantile: float = 0.01) -> dict[str, list[float]]:
    """Per joint [q, 1-q] quantiles of the frames, united over action and observation.state."""
    import numpy as np

    ranges: dict[str, list[float]] = {}
    for feature in ("action", "observation.state"):
        values = np.stack(frames[feature].to_numpy()).astype(float)
        low, high = np.quantile(values, [quantile, 1 - quantile], axis=0)
        for key, lo, hi in zip(names, low, high, strict=True):
            name = key.removesuffix(".pos")
            old = ranges.get(name, [float(lo), float(hi)])
            ranges[name] = [min(old[0], float(lo)), max(old[1], float(hi))]
    return ranges


def common_start_pose(pose: list[float], frames, quantile: float = 0.01) -> tuple[list[float], list[int]]:
    """Move each joint of the start pose into the q01..q99 state range of every task.

    Returns the pose and the indices of the joints that were moved. A joint whose task ranges do not
    overlap stays where it is.
    """
    import numpy as np

    states = np.stack(frames["observation.state"].to_numpy()).astype(float)
    tasks = frames["task_index"].to_numpy()
    bounds = [
        np.quantile(states[tasks == task], [quantile, 1 - quantile], axis=0) for task in np.unique(tasks)
    ]
    low = np.max([b[0] for b in bounds], axis=0)
    high = np.min([b[1] for b in bounds], axis=0)
    result, moved = list(pose), []
    for index, (value, lo, hi) in enumerate(zip(pose, low, high, strict=True)):
        if lo <= hi and not lo <= value <= hi:
            result[index] = float(min(max(value, lo), hi))
            moved.append(index)
    return result, moved


def joint_ranges(
    stats: dict, names: list[str] | None = None, low_key: str = "min", high_key: str = "max"
) -> dict[str, list[float]]:
    """Per joint [low, high] over the dataset's action and observation.state statistics."""
    ranges: dict[str, list[float]] = {}
    for feature in ("action", "observation.state"):
        if feature not in stats:
            continue
        if low_key not in stats[feature] or high_key not in stats[feature]:
            raise ValueError(f"stats of {feature} have no {low_key}/{high_key}")
        low, high = stats[feature][low_key], stats[feature][high_key]
        keys = names or [f"joint_{index}" for index in range(len(low))]
        for key, lo, hi in zip(keys, low, high, strict=True):
            name = key.removesuffix(".pos")
            old = ranges.get(name, [float(lo), float(hi)])
            ranges[name] = [min(old[0], float(lo)), max(old[1], float(hi))]
    if not ranges:
        raise ValueError("stats contain neither 'action' nor 'observation.state'")
    return ranges


def to_robot_frame(
    ranges: dict[str, list[float]], starts: list[list[float]], joint_map: JointMap
) -> tuple[dict[str, list[float]], list[list[float]]]:
    """Convert model-frame ranges and first states of a SO-101-converted dataset to the robot frame."""
    converted = {}
    for name, (lo, hi) in ranges.items():
        if name not in JOINTS:
            raise ValueError(f"joint '{name}' is not covered by the joint map")
        converted[name] = list(joint_map.robot_interval(JOINTS.index(name), lo, hi))
    return converted, [joint_map.to_robot(state) for state in starts]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("source", type=Path, help="LeRobot dataset directory or its meta/stats.json")
    parser.add_argument("--out", type=Path, default=Path("config/joint_limits.json"))
    parser.add_argument(
        "--quantiles", action="store_true", help="use q01..q99 of the statistics instead of min..max"
    )
    args = parser.parse_args()

    # Absolute, so the dataset directory is found from a relative meta/stats.json too (cwd = meta).
    stats_path = (args.source / "meta" / "stats.json" if args.source.is_dir() else args.source).absolute()
    dataset_dir = stats_path.parent.parent
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    info_path = stats_path.parent / "info.json"
    names, state_names, episodes = None, None, None
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        names = info.get("features", {}).get("action", {}).get("names")
        state_names = info.get("features", {}).get("observation.state", {}).get("names")
        episodes = info.get("total_episodes")
    columns = ["episode_index", "frame_index", "task_index", "observation.state", "action"]
    frames = read_frames(args.source, columns) if args.source.is_dir() else None
    if args.quantiles and frames is not None and names:
        ranges = frame_ranges(frames, names)
        range_note = "q01/q99 of all frames"
    else:
        low_key, high_key = ("q01", "q99") if args.quantiles else ("min", "max")
        ranges = joint_ranges(stats, names, low_key, high_key)
        range_note = f"{low_key}/{high_key} from meta/stats.json"
    state_names = [name.removesuffix(".pos") for name in state_names or names or ranges]
    starts = first_states(args.source, frames) if frames is not None else []
    pose, moved = (start_pose(starts), []) if starts else (None, [])
    if pose is not None and frames is not None and frames["task_index"].nunique() > 1:
        pose, moved = common_start_pose(pose, frames)  # in the dataset's frame, before any conversion

    mapping_path = dataset_mapping(dataset_dir)
    if mapping_path is not None:
        poses = [pose] if pose is not None else []
        ranges, poses = to_robot_frame(ranges, poses, JointMap.load(mapping_path))
        pose = poses[0] if poses else None
        if state_names != list(JOINTS):
            raise ValueError(f"state names {state_names} differ from the joint map's {list(JOINTS)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": str(args.source),
        "episodes": episodes,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": f"{range_note} (action and observation.state); cloud/client.py adds --range-margin",
        "frame": "robot",
    }
    if mapping_path is not None:
        payload["converted_from"] = f"SO-101 frame of the dataset via {mapping_path}"
    # + 0.0 turns -0.0 (from a sign flip) into 0.0
    payload["joints"] = {name: [round(lo, 2) + 0.0, round(hi, 2) + 0.0] for name, (lo, hi) in ranges.items()}
    if pose is not None:
        payload["start_pose"] = {name: round(value, 2) for name, value in zip(state_names, pose, strict=True)}
        note = f"median first observation.state of {len(starts)} episodes"
        if moved:
            joints = ", ".join(state_names[i] for i in moved)
            note += f"; moved into every task's q01..q99 state range: {joints}"
        payload["start_pose_note"] = f"{note}; cloud/client.py --home drives there"
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    start = payload.get("start_pose", {})
    if mapping_path is not None:
        print(f"converted from the SO-101 frame with {mapping_path}")
    for name, (lo, hi) in payload["joints"].items():
        home = f"   start {start[name]:7.1f}" if name in start else ""
        print(f"{name:14s} {lo:8.1f} .. {hi:8.1f}{home}")
    if not start:
        print("no start_pose: give the dataset directory (not stats.json) to enable client.py --home")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
