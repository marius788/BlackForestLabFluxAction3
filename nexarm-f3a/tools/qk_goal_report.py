"""Numbers of recorded runs on free squares (tools/run_qk_goal.ps1), and what a network would have changed in them.

For every run folder:
  push     mean speed of the Queen's foot over the last 20 mm before the King's axis, from the measured joints
           (60 demos: median 640 mm/s; the runs of 2026-12-24: 405 mm/s)
  landed   foot of the Queen beside the centre of the King's square, from the board camera 1 to 6 s after the release
           (+-3 mm); --sheet shows the measured foot in the pictures
  network  (--policy) the recorded pictures go through the network while the arm keeps the recorded commands. Its
           correction moves the gripper by "grasp", "push" and "place"; landed + place is where she would have stood.

Check a network like this on runs of the computed track before it drives the arm: it has only seen rendered pictures.
"with network" should be smaller than "landed", and the push should stay within a few mm of the track.

    uv run --project plugin --with mujoco --with opencv-python-headless python tools/qk_goal_report.py ^
        outputs/runs/qk_goal_d4c5_01 outputs/runs/qk_goal_d3e4_01 --policy outputs/rl/qk_goal/seed0/best.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "rl"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common  # noqa: E402,F401  (puts cloud/ on sys.path)
from qk_goal_data import DEMOS_FILE, GRIP_TO_FOOT, _tile, fit_camera, queen_offset  # noqa: E402
from qk_goal_env import goal_board_mm  # noqa: E402
from qk_goal_runtime import QKGoalPolicyRunner, pair_from_task  # noqa: E402
from qk_goal_tracks import Arm, GoalPlanner  # noqa: E402
from qk_runtime import FRAME_STRIDE  # noqa: E402

CAMERAS = ("scene_20261224_live2.json", "scene_20261223_1848_empty.json")      # vision/configs, starts of the camera fit
CORNERS = 44                                                      # of 49 inner corners; a fit one square off reaches 42
CLOSED = 55.0                                                     # gripper reading with the Queen in the jaws
OFF_TRACK_DEG = 5.0                                               # a network moves a joint less than this off the track
SEEN = 35.0                                                       # edge score of a visible Queen: 50 to 60, without her 15


class Run:
    """A folder of cloud/client.py --record-dir."""

    def __init__(self, folder: Path):
        def lines(name):
            return [json.loads(x) for x in (self.folder / name).read_text(encoding="utf-8").splitlines() if x.strip()]

        self.folder = Path(folder)
        self.ticks = {t["tick"]: t for t in lines("ticks.jsonl")}
        self.plans = [p for p in lines("plans.jsonl") if p.get("commands") and p.get("executed")]
        if not self.plans:
            raise ValueError(f"{self.folder}: no executed plan (dry run?)")
        task = self.plans[0]["task"]
        self.pair = pair_from_task(task) if any(c.isdigit() for c in task) else "d5e5"      # runs before 2026-12-25

    def image(self, tick: int, camera: str) -> np.ndarray:
        return cv2.cvtColor(cv2.imread(str(self.folder / self.ticks[tick][camera])), cv2.COLOR_BGR2RGB)


def push(run: Run, arm: Arm, planner: GoalPlanner, board_mm) -> tuple[float | None, float]:
    """Speed (mm/s) over the last 20 mm before the King's axis, None if the Queen never got there; time of the release."""
    rows = list(run.ticks.values())
    t, q = np.array([r["time"] for r in rows]), np.array([r["state"] for r in rows], dtype=float)
    keep = np.r_[True, np.diff(t) > 0.004]
    t, q = t[keep], q[keep]
    king = arm.square(run.pair[2:]) + board_mm
    pinch, up, _ = arm.fk(q)
    foot = pinch - GRIP_TO_FOOT * up
    along = (foot[:, :2] - king) @ planner.push_direction(king)
    speed = np.r_[0.0, np.diff(along) / np.diff(t)]
    fastest = int(np.argmax(np.where(q[:, 5] > CLOSED, speed, 0.0)))
    opened = np.flatnonzero(q[fastest:, 5] < CLOSED - 10.0)
    release = t[fastest + opened[0]] if len(opened) else t[-1]

    def crossing(d):
        for i in range(min(fastest + 6, len(along) - 1), 0, -1):
            if along[i - 1] < d <= along[i]:
                return t[i - 1] + (d - along[i - 1]) / (along[i] - along[i - 1]) * (t[i] - t[i - 1])
        return None

    a, b = crossing(-20.0), crossing(0.0)
    return (None if a is None or b is None or b <= a else 20.0 / (b - a)), release


def board_camera(images: list[np.ndarray]):
    """Pose of the board camera. It moves between the sessions: the fit starts from every known pose, then from turned ones."""
    from vision.geometry import SceneCamera

    known = [json.loads((ROOT / "vision/configs" / f).read_text(encoding="utf-8"))["camera"] for f in CAMERAS]
    known += [c["camera"] for c in json.loads(DEMOS_FILE.read_text(encoding="utf-8"))["cameras"].values()]

    def turned(camera, *degrees):
        rot = SceneCamera(camera).R @ cv2.Rodrigues(np.radians([*degrees, 0.0]))[0]
        return {**camera, "xyaxes": np.r_[rot[:, 0], rot[:, 1]].tolist()}

    best = (0, None)
    for starts in (known, (turned(c, a, b) for c in known[::-3] for a in (-6, -3, 0, 3, 6) for b in (-6, -3, 0, 3, 6))):
        for start in starts:
            try:
                camera, quality = fit_camera(images, start)
            except (ValueError, np.linalg.LinAlgError):            # hardly any corner near this pose
                continue
            if quality["corners"] > best[0]:
                best = quality["corners"], camera
        if best[0] >= CORNERS:
            return SceneCamera(best[1])
    raise ValueError(f"board not found, only {best[0]} of 49 corners")


def landed(run: Run, arm: Arm, release: float) -> tuple[np.ndarray | None, np.ndarray]:
    """Queen beside the centre of the King's square (mm), None if she is not to be seen; picture with the measured foot."""
    ticks = list(run.ticks.values())
    after = [min(ticks, key=lambda r: abs(r["time"] - release - s)) for s in range(1, 7)]
    pictures = [run.image(r["tick"], "scene") for r in after]
    camera = board_camera([run.image(ticks[0]["tick"], "scene"), *pictures[::2]])
    square = arm.square(run.pair[2:])
    found = [queen_offset(im, camera, square) for im in pictures]
    best = int(np.argmax([score for _, score in found]))
    good = [offset for offset, score in found if score >= SEEN]
    at = np.median(good, axis=0) if good else None
    text = f"{run.folder.name[-14:]} {found[best][1]:.0f}"
    return at, _tile(pictures[best], camera, square, found[best][0] if at is None else at, text, half=40, size=260)


def corrections(run: Run, runner: QKGoalPolicyRunner, arm: Arm) -> dict:
    """How far the network would have moved the gripper from the track (mm: x, y, z) at grasp, push and placement."""
    if not runner.policy.meta.get("track", True):
        raise ValueError("a network without base track cannot be compared with the track")
    runner.reset(run.plans[0]["state"], run.pair)
    plan, alone, moved = runner.ctrl.tracks.plans[0], copy.deepcopy(runner.ctrl), {}
    for row in run.plans:
        if runner.done:
            break
        tick = row["history_ticks"][-1]
        o = runner.observation(row["state"], run.image(tick, "scene"), run.image(tick, "wrist"))
        residual = np.clip(runner.policy.act(o, runner.device), -1.0, 1.0)
        for k in range(FRAME_STRIDE, len(row["commands"]) + 1, FRAME_STRIDE):
            with_net, without = (arm.fk(runner.cmd + c.step(runner.t, runner.cmd, r) * runner.max_delta)[0]
                                 for c, r in ((runner.ctrl, residual), (alone, np.zeros(6))))
            moved[runner.t] = with_net - without
            runner.cmd = np.asarray(row["commands"][k - 1], dtype=float)         # the arm goes on as recorded
            runner.t += 1
            if np.abs(runner.cmd - plan.rows[min(runner.t, len(plan.rows) - 1)])[:5].max() > OFF_TRACK_DEG:
                raise ValueError(f"{run.folder}: step {runner.t} is not on the computed track, no network check possible")
    grip = plan.rows[1:, 5]
    close = int(np.flatnonzero(grip > CLOSED)[0])
    steps = {"grasp": range(close - 2, close + 1), "push": range(*plan.push), "place": range(plan.release - 2, plan.release + 1)}
    return {k: np.mean([moved[t] for t in s if t in moved], axis=0) if any(t in moved for t in s) else None
            for k, s in steps.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--sheet", type=Path, help="picture with the measured foot of the Queen for every run")
    args = parser.parse_args()
    arm, planner = Arm(), GoalPlanner()
    runner = QKGoalPolicyRunner(args.policy) if args.policy else None
    board = np.asarray(runner.board_mm if runner else goal_board_mm("real_sharp"))
    errors, tiles = [], []
    for folder in args.runs:
        run = Run(folder)
        speed, release = push(run, arm, planner, board)
        at, tile = landed(run, arm, release)
        tiles.append(tile)
        line = f"{run.folder.name:24s} {run.pair[:2]}->{run.pair[2:]}  push {'  -' if speed is None else f'{speed:3.0f}'} mm/s"
        line += "  Queen not found" if at is None else f"  landed x {at[0]:+5.1f} y {at[1]:+5.1f} = {np.hypot(*at):4.1f} mm"
        if runner:
            c = corrections(run, runner, arm)
            text = "  ".join(f"{k} " + ("not reached" if v is None else f"{v[0]:+.1f} {v[1]:+.1f} {v[2]:+.1f}") for k, v in c.items())
            line += f"  | network moves {text}"
            if at is not None and c["place"] is not None:
                then = at + c["place"][:2]
                errors.append((np.hypot(*at), np.hypot(*then)))
                line += f"  -> with network {errors[-1][1]:4.1f} mm"
        print(line, flush=True)
    if errors:
        before, after = np.median(errors, axis=0)
        print(f"median of {len(errors)} runs: landed {before:.1f} mm, with network {after:.1f} mm")
    if args.sheet:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6 if len(tiles) > 6 else 0)
        rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
        cv2.imwrite(str(args.sheet), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
