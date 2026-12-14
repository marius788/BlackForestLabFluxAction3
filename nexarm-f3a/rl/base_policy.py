"""Base controller for residual RL: follow the closest real demonstration of the requested move.

A non-parametric behaviour-cloning policy (trajectory retrieval, cf. VINN, Pari et al. 2021): at
the start of an episode it picks the training demonstration of the requested move whose start
pose is closest to the robot's current pose, then tracks that demonstration's 10 Hz commands.
Its action is the same normalised step PawnMoveEnv takes, so a residual can be added on top.

The demonstrations are stored once in rl/demo_tracks.npz (robot frame, 30 Hz, only the demos
that pass the physics check, never evaluation episodes), so neither training nor the robot
server needs the dataset afterwards.

Export (in nexarm-f3a/, needs the dataset):
    uv run --project plugin --with mujoco python rl/base_policy.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common
import numpy as np

TRACKS_FILE = common.RL_DIR / "demo_tracks.npz"
FRAME_STRIDE = 3   # 30 Hz recording frames per 10 Hz control step
RES_SCALE = 0.5    # maximum residual and command deviation, in max_delta units


class DemoTracker:
    def __init__(self, path: Path = TRACKS_FILE):
        z = np.load(path)
        commands, offsets, lengths = z["commands"], z["offset"], z["length"]
        self.episodes = z["episode"].tolist()
        self.moves = [str(m) for m in z["move"]]
        self.tracks = [commands[o:o + n].astype(float) for o, n in zip(offsets, lengths)]
        self.track: np.ndarray | None = None
        self.episode: int | None = None
        self.reference: np.ndarray | None = None

    def select(self, move: str, pose: np.ndarray, scale: np.ndarray) -> int:
        """Pick the demo of `move` whose first command is closest to `pose` (normalised joints)."""
        candidates = [i for i, m in enumerate(self.moves) if m == move]
        if not candidates:
            raise ValueError(f"no demonstration for {move}")
        dist = [np.linalg.norm((self.tracks[i][0] - pose) / scale) for i in candidates]
        best = candidates[int(np.argmin(dist))]
        episode = self.episodes[best]
        self.track, self.episode = self.tracks[best], episode
        self.reference = np.array(pose, dtype=float, copy=True)
        return episode

    def action(self, t: int, cmd: np.ndarray, max_delta: np.ndarray) -> np.ndarray:
        """Normalised step towards the selected demo's command for control step t + 1."""
        assert self.track is not None, "call select() first"
        k = min(FRAME_STRIDE * (t + 1), len(self.track) - 1)
        return np.clip((self.track[k] - cmd) / max_delta, -1.0, 1.0)

    def bounded_step(self, t, cmd, max_delta, low, high, base, residual):
        """Advance the zero-residual reference once and bound the next normalized command.

        Both commands start at the same pose and advance by at most one step. Thus the
        half-step band around the new reference always intersects the reachable interval.
        """
        ref = self.reference
        if ref is None:
            raise RuntimeError("call select() first")
        residual = np.asarray(residual, dtype=float)
        if residual.shape != cmd.shape or not np.isfinite(residual).all():
            raise ValueError("Expected six finite residual actions")
        self.reference = np.clip(ref + self.action(t, ref, max_delta) * max_delta, low, high)
        center = (self.reference - cmd) / max_delta
        desired = base + RES_SCALE * np.clip(residual, -1.0, 1.0)
        bounded = np.clip(desired, center - RES_SCALE, center + RES_SCALE)
        return np.clip(bounded, -1.0, 1.0)


def export(source: Path, out: Path, task_file: Path) -> None:
    from make_demos import load_recordings

    task = json.loads(task_file.read_text(encoding="utf-8"))
    ids = task["demo_episodes_passed"]
    assert not set(ids) & set(common.EVAL_IDS)
    _, demos = load_recordings(source, ids)
    commands = [d[task["dynamics"]].astype(np.float32) for d in demos]
    lengths = np.array([len(c) for c in commands])
    np.savez_compressed(
        out, commands=np.concatenate(commands), length=lengths,
        offset=np.r_[0, np.cumsum(lengths)[:-1]], episode=np.array([d["episode"] for d in demos]),
        move=np.array([d["move"] for d in demos]), drive=task["dynamics"],
    )
    print(f"{len(demos)} demonstrations ({task['dynamics']} commands) -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=common.DEFAULT_SOURCE)
    parser.add_argument("--task", type=Path, default=common.TASK_FILE)
    parser.add_argument("--out", type=Path, default=TRACKS_FILE)
    args = parser.parse_args()
    export(args.source, args.out, args.task)


if __name__ == "__main__":
    main()
