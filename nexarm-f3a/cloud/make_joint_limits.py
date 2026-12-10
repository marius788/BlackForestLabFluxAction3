"""Write the joint ranges of a training dataset to config/joint_limits.json for the client's range guard.

    python cloud/make_joint_limits.py "H:\\...\\lerobot\\local\\V1SchachBauer_clean"
    python cloud/make_joint_limits.py path/to/meta/stats.json --out config/joint_limits.json

The range per joint is the union of the recorded `action` and `observation.state` min/max, so it
covers every pose the model saw in training. cloud/client.py adds a margin (--range-margin, default
5 degrees) and stops a run when a plan leaves this range. Regenerate the file whenever the model is
trained on other data.
"""

import argparse
import json
import time
from pathlib import Path


def joint_ranges(stats: dict, names: list[str] | None = None) -> dict[str, list[float]]:
    """Per joint [min, max] over the dataset's action and observation.state statistics."""
    ranges: dict[str, list[float]] = {}
    for feature in ("action", "observation.state"):
        if feature not in stats:
            continue
        low, high = stats[feature]["min"], stats[feature]["max"]
        keys = names or [f"joint_{index}" for index in range(len(low))]
        for key, lo, hi in zip(keys, low, high, strict=True):
            name = key.removesuffix(".pos")
            old = ranges.get(name, [float(lo), float(hi)])
            ranges[name] = [min(old[0], float(lo)), max(old[1], float(hi))]
    if not ranges:
        raise ValueError("stats contain neither 'action' nor 'observation.state'")
    return ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("source", type=Path, help="LeRobot dataset directory or its meta/stats.json")
    parser.add_argument("--out", type=Path, default=Path("config/joint_limits.json"))
    args = parser.parse_args()

    stats_path = args.source / "meta" / "stats.json" if args.source.is_dir() else args.source
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    info_path = stats_path.parent / "info.json"
    names, episodes = None, None
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        names = info.get("features", {}).get("action", {}).get("names")
        episodes = info.get("total_episodes")
    ranges = joint_ranges(stats, names)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": str(args.source),
        "episodes": episodes,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "min/max of action and observation.state; cloud/client.py adds --range-margin",
        "joints": {name: [round(lo, 2), round(hi, 2)] for name, (lo, hi) in ranges.items()},
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, (lo, hi) in payload["joints"].items():
        print(f"{name:14s} {lo:8.1f} .. {hi:8.1f}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
