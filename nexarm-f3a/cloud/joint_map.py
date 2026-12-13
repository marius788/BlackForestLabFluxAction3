"""Joint frames: the arm's own degrees versus the frame a policy was trained in.

A dataset converted for the SO-101 checkpoint (for example Mario12355/nexarm_chess_v2_so101)
ships meta/so101_mapping.json with, per joint,

    q_model = s * k * q_robot + o

An adapter trained on such a dataset expects states and returns commands in that model frame.
The arm, the client's guards, config/joint_limits.json, --home and every log stay in the robot
frame; cloud/server.py converts at its boundary. Pure Python, so the server can use it on the GPU
instance and the local tools can use it without extra packages.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

# Order of state and action values, the same as lerobot_robot_nexarm.bus.JOINT_NAMES.
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MAPPING_FILE = "so101_mapping.json"


@dataclass(frozen=True)
class JointMap:
    """Per joint q_model = scale * q_robot + offset; robot-frame limits for the way back."""

    scale: tuple[float, ...]
    offset: tuple[float, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    source: str = ""

    @classmethod
    def load(cls, path: str | Path) -> JointMap:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("joints"), dict):
            raise ValueError(f"{path}: no 'joints' section (is this a so101_mapping.json?)")
        formula = data.get("formula")
        if formula is not None and not re.fullmatch(r"q_\w+=s\*k\*q_\w+\+o", re.sub(r"\s+", "", formula)):
            expected = "q_model = s * k * q_robot + o"
            raise ValueError(f"{path}: unsupported formula {formula!r}, expected '{expected}'")
        joints = data["joints"]
        scale, offset, low, high = [], [], [], []
        for name in JOINTS:
            if name not in joints:
                raise ValueError(f"{path}: joint '{name}' is missing")
            joint = joints[name]
            try:
                value = float(joint["s"]) * float(joint.get("k", 1.0))
                shift = float(joint["o"])
                limits = joint.get("nexarm_limits", joint.get("robot_limits"))
                lo, hi = float(limits[0]), float(limits[1])
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                message = f"{path}: joint '{name}' needs s, o and robot limits [low, high] ({exc!r})"
                raise ValueError(message) from exc
            if value == 0 or not all(math.isfinite(v) for v in (value, shift, lo, hi)) or lo >= hi:
                message = f"{path}: joint '{name}' has invalid values (s * k = {value}, limits {lo}..{hi})"
                raise ValueError(message)
            scale.append(value)
            offset.append(shift)
            low.append(lo)
            high.append(hi)
        return cls(tuple(scale), tuple(offset), tuple(low), tuple(high), str(path))

    @staticmethod
    def _finite(values) -> list[float]:
        numbers = [float(v) for v in values]
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError(f"non-finite joint value in {numbers}")
        return numbers

    def to_model(self, values) -> list[float]:
        """Robot frame (what the arm reports and accepts) -> the frame the policy was trained in."""
        return [s * v + o for s, v, o in zip(self.scale, self._finite(values), self.offset, strict=True)]

    def to_robot(self, values) -> list[float]:
        """Model frame -> robot frame, clamped to the calibrated robot limits; NaN/inf raise ValueError."""
        rows = zip(self.scale, self._finite(values), self.offset, self.low, self.high, strict=True)
        return [min(max((v - o) / s, lo), hi) for s, v, o, lo, hi in rows]

    def robot_interval(self, index: int, low: float, high: float) -> tuple[float, float]:
        """A model-frame range of one joint as a robot-frame range.

        No clamping; a sign flip swaps the ends.
        """
        a = (float(low) - self.offset[index]) / self.scale[index]
        b = (float(high) - self.offset[index]) / self.scale[index]
        return (min(a, b), max(a, b))

    def describe(self) -> str:
        flips = [name for name, s in zip(JOINTS, self.scale, strict=True) if s < 0]
        return f"{Path(self.source).name or 'joint map'} (sign flipped: {', '.join(flips) or 'none'})"


def dataset_mapping(dataset: str | Path) -> Path | None:
    """meta/so101_mapping.json of a LeRobot dataset directory, if it has one."""
    path = Path(dataset) / "meta" / MAPPING_FILE
    return path if path.is_file() else None


def find_for_adapter(adapter: str | Path) -> tuple[Path | None, str]:
    """Which joint frame a LoRA adapter was trained in.

    Returns (mapping file, reason). The file is None when the adapter was trained in the robot
    frame. Raises LookupError when that cannot be told: the adapter carries no so101_mapping.json
    and its training dataset is not (completely) on this machine.
    """
    adapter = Path(adapter)
    own = adapter / MAPPING_FILE
    if own.is_file():
        return own, f"{MAPPING_FILE} in the adapter directory"
    config = adapter / "train_config.json"
    if config.is_file():
        root = (json.loads(config.read_text(encoding="utf-8")).get("dataset") or {}).get("root")
        if root and Path(root).is_dir():
            found = dataset_mapping(root)
            if found is not None:
                return found, f"training dataset {root}"
            # Robot frame only for an intact dataset: an interrupted upload (data/ arrives before meta/)
            # must not pass for a dataset without a mapping.
            if (Path(root) / "meta" / "info.json").is_file():
                return None, f"training dataset {root} has no {MAPPING_FILE}: robot frame"
    raise LookupError(
        f"cannot tell the joint frame of adapter {adapter}: it has no {MAPPING_FILE} and its training "
        "dataset is not on this machine. Fetch it with cloud/galaxy.py fetch (copies the mapping), or "
        "pass --joint-map FILE (model trained on SO-101-converted data) or --no-joint-map (robot frame)."
    )
