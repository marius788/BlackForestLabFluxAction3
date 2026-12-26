"""Computed Queens Kiss tracks (phase 1) for any pair of squares, also pairs that were never demonstrated.

A recorded track only fits the squares it was recorded on. Here the same motion is computed: reach above the
Queen, grasp, lift, carry her in front of the King, swing her through him with the wrist, put her down upright on
his square, open, rise. The numbers in Params come from the 46 demos on the four repeated pairs (rl/qk_goal_demos.json,
use = tune); the single runs of session 191539 are only used to check the result.

Everything here is plain numpy. The geometry of the V3 arm (joint axes, board) is stored in rl/qk_goal_arm.json, so
training and the real arm compute exactly the same track. Units: mm (z above the board surface), robot degrees,
gripper 0 open .. 100 closed, one track row per 10 Hz control step.

    python rl/qk_goal_tracks.py export            # rl/qk_goal_arm.json + rl/qk_goal_task.json (needs MuJoCo)
    python rl/qk_goal_tracks.py show d4 c5        # one track
    python rl/qk_goal_tracks.py reachable         # rl/qk_goal_reachable.json: all pairs of squares
    python rl/qk_goal_tracks.py free              # rl/qk_goal_free_pairs.json: pairs for the network without a track
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import common
import numpy as np

ARM_FILE = common.RL_DIR / "qk_goal_arm.json"
GOAL_TASK_FILE = common.RL_DIR / "qk_goal_task.json"
REACHABLE_FILE = common.RL_DIR / "qk_goal_reachable.json"
FREE_PAIRS_FILE = common.RL_DIR / "qk_goal_free_pairs.json"
FRAME_STRIDE = 3                                    # 30 Hz track rows per 10 Hz control step
SQUARES = [f + r for f in "abcdefgh" for r in "12345678"]
WRIST_LIMIT_DEG = 91.5                              # the real wrist_flex stops there (rl/qk_pipeline.py)
# start_poses of qk_task.json in which the simulated gripper is wedged against the base: a straight way to a square
# in the middle never leaves them (all 93 tried on 2026-12-25). Real runs start at home.
STUCK_STARTS = (44, 60, 78, 87)

# Pieces that stay where they are: square, height (mm). KING_HEIGHT also holds for the King that is knocked over.
BYSTANDERS = {"d2": 36.0, "g1": 76.0, "g3": 31.0}
KING_HEIGHT = 76.0

# Chosen so that start and goal squares of the test pairs lie between those of the training pairs. All 13 have demos.
TRAIN_PAIRS = ("d5e5", "c5e5", "d4e5", "c5f5", "c3c5", "d6f4", "d6b4", "a4c6")
TEST_PAIRS = ("d4c5", "b4d4", "c6c4", "d3e4", "c2c4")

# Common clock for the network that drives without a base track: every move takes the same number of steps for all
# pairs ("ready" is taken out of "carry"). It then has to learn where the arm is at step t, not when to do what.
# Cloned from commands alone, with the own timing of each pair it carried over to 0 of 200 pairs it had never seen,
# with this clock to 94 %. Six pairs in seven fit; the others need more time for a move.
CLOCK = {"reach": 28, "down": 9, "lift": 9, "carry": 40, "ready": 8, "back": 5, "lower": 7, "rise": 6}


@dataclass(frozen=True)
class Params:
    above: float = 110.0            # pinch height for moving over the pieces
    over_king: float = 150.0        # the same with the Queen in the jaws when the way crosses a King
    grasp: float = 52.0             # pinch height on the Queen's neck
    place: float = 53.0
    lean: float = -5.0              # preferred gripper lean, 0 = vertical, negative = tips away from the arm
    jaw_turned: float = 80.0        # jaw direction when a tall piece stands beside the Queen
    # Swing through the King at 10 Hz: way along the push (0 = King), height, lean. The median commands of the demos,
    # (-29, 94, 8), (11, 104, -12), (55, 139, -35), hit the King 9 mm too high and 30 % too slow when they are sent at
    # 10 instead of 30 Hz. With these values the foot of the Queen reaches him (20 mm before his axis) in the
    # simulation like in the demos: 570 mm/s at 41 mm height, 760 mm/s at most (demos 573, 38, 786).
    swing: tuple = ((-44.0, 85.5, 8.5), (10.7, 94.6, -12.0), (69.9, 138.9, -39.7))
    short_run_up: float = -29.0     # start of the swing where the pan joint is too slow for the long one
    back_steps: int = 5             # back over the square; faster or slower she slips in the jaws of the simulation
    place_lean: float = 3.0         # lean change against the grasp, she tilts in the jaws during the swing (demos 7)
    place_off: float = -2.0         # gripper against the square, positive = towards the arm (demos -5)
    speed: float = 0.60             # peak joint speed of the free moves in max_delta per step
    back_speed: float = 0.90        # the same for the way back after the swing
    grip_steps: int = 6
    open_to: float = 35.0           # as in the recorded tracks: opening wide would touch the fallen King
    settle_steps: int = 2           # wait for the servos before opening
    hold_steps: int = 2             # after opening, before the arm rises


@dataclass
class Track:
    queen: str
    king: str
    rows: np.ndarray                                # (steps + 1, 6) robot degrees, row 0 = start pose
    release: int                                    # control step whose command opens the jaws
    push: tuple[int, int]                           # control steps of the swing
    hold: int                                       # steps from the release to the end (arm above the pieces)
    lean: float = 0.0
    problems: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def split_pair(pair) -> tuple[str, str]:
    """'d4c5', 'd4-c5', 'd4,c5' or ('d4', 'c5') -> ('d4', 'c5')."""
    text = "".join(pair).lower() if not isinstance(pair, str) else pair.lower()
    text = text.replace("->", "").replace("-", "").replace(",", "").replace(" ", "")
    queen, king = text[:2], text[2:]
    if queen not in SQUARES or king not in SQUARES or queen == king:
        raise ValueError(f"{pair!r}: expected two different squares, for example d4c5")
    if queen in BYSTANDERS or king in BYSTANDERS:
        raise ValueError(f"{pair!r}: {', '.join(BYSTANDERS)} are taken by the other pieces")
    return queen, king


class Arm:
    """Forward and inverse kinematics of the V3 arm as a product of five rotations."""

    def __init__(self, path: Path = ARM_FILE):
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        self.anchor, self.axis = np.array(c["anchor_mm"]), np.array(c["axis"])
        self.rows0 = np.array([c["pinch_mm"], c["up"], c["jaw"]], dtype=float)
        self.skew = np.array([[[0, -z, y], [z, 0, -x], [-y, x, 0]] for x, y, z in self.axis])
        self.skew2 = self.skew @ self.skew
        self.sign, self.offset = np.array(c["sign"], dtype=float), np.array(c["offset_deg"])
        self.board = c["board"]
        self.pan_xy = self.anchor[0, :2]
        # Shoulder and the three links in the arm plane at zero angles, as complex numbers r + i z (r = -y).
        plane = [-(p[1] - self.anchor[0, 1]) + 1j * p[2] for p in (*self.anchor[1:4], self.rows0[0])]
        self.shoulder, self.links = plane[0], np.diff(plane)

    def square(self, name: str) -> np.ndarray:
        """Centre of a square, x and y in mm."""
        b, a = self.board, np.radians(self.board["yaw_deg"])
        x, y = ("abcdefgh".index(name[0]) - 3.5) * b["pitch_mm"], (int(name[1]) - 4.5) * b["pitch_mm"]
        return np.array([b["center_mm"][0] + x * np.cos(a) - y * np.sin(a),
                         b["center_mm"][1] + x * np.sin(a) + y * np.cos(a)])

    def fk(self, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Robot degrees (..., 5 or more) -> pinch point (mm), gripper up axis, jaw opening axis."""
        angle = np.radians(self.sign * np.asarray(q, dtype=float)[..., :5] + self.offset)
        shape, angle = angle.shape[:-1], angle.reshape(-1, 5)
        s, c = np.repeat(np.sin(angle), 3, axis=0), np.repeat(1.0 - np.cos(angle), 3, axis=0)
        rows = np.tile(self.rows0, (len(angle), 1))                  # point, up, jaw of every pose below each other
        for k in range(4, -1, -1):
            rows[::3] -= self.anchor[k]
            rows = rows + s[:, k, None] * (rows @ self.skew[k].T) + c[:, k, None] * (rows @ self.skew2[k].T)
            rows[::3] += self.anchor[k]
        return tuple(rows[i::3].reshape(*shape, 3) for i in range(3))

    def lean(self, point, up) -> np.ndarray:
        """Gripper lean in the arm plane (deg), 0 = vertical, negative = tips point away from the arm."""
        ray = point[..., :2] - self.pan_xy
        ray = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
        return np.degrees(np.arctan2((up[..., :2] * ray).sum(-1), up[..., 2]))

    def ik(self, xyz, lean) -> np.ndarray:
        """Pan, lift, elbow and wrist_flex (n, 5; roll 0) for pinch points (n, 3) at the given lean; nan = out of reach.

        Closed form: lift, elbow and wrist_flex turn in one vertical plane through the pan axis and the pinch point
        lies in that plane, so it is a triangle of upper arm and forearm. Of its two solutions the raised elbow is
        used, as in all demos. The roll axis runs through the pinch point, so the roll is free (roll_for).
        """
        xyz, lean = np.atleast_2d(np.asarray(xyz, dtype=float)), np.radians(np.asarray(lean, dtype=float))
        away = xyz[:, :2] - self.pan_xy
        # Hand direction in the plane (r outwards, z up) for this lean, then the wrist joint behind the pinch point.
        hand_angle = -np.pi / 2 - lean
        wrist = np.hypot(*away.T) + 1j * xyz[:, 2] - self.links[2] * np.exp(1j * hand_angle) - self.shoulder
        upper, fore = np.abs(self.links[0]), np.abs(self.links[1])
        reach = np.abs(wrist)
        cos = (upper**2 + reach**2 - fore**2) / (2 * upper * reach)
        with np.errstate(invalid="ignore"):
            upper_angle = np.angle(wrist) + np.arccos(np.where(np.abs(cos) <= 1.0, cos, np.nan))
        turn_a = upper_angle - np.angle(self.links[0])
        turn_b = np.angle(wrist - upper * np.exp(1j * upper_angle)) - np.angle(self.links[1])
        turned = np.stack([np.arctan2(-away[:, 0], -away[:, 1]), turn_a, turn_a - turn_b, turn_b - hand_angle,
                           np.zeros(len(xyz))], axis=1)                                 # about the joint axes
        turned = np.degrees((turned + np.pi) % (2 * np.pi) - np.pi)
        q = (turned - self.offset) * self.sign
        q[:, 4] = 0.0
        return q

    def roll_for(self, q, jaw_deg) -> np.ndarray:
        """wrist_roll (n,) that turns the jaw opening to jaw_deg (against world x, seen from above) along a path.

        Continuous along the path. The jaws are symmetric, so the whole result may be moved by 180 deg.
        """
        q = np.atleast_2d(np.asarray(q, dtype=float)).copy()
        q[:, 4] = 0.0
        _, up, jaw = self.fk(q)
        t = np.radians(np.broadcast_to(jaw_deg, len(q)))
        normal = np.c_[-np.sin(t), np.cos(t), np.zeros(len(q))]
        turn = np.arctan2(-(jaw * normal).sum(1), (np.cross(up, jaw) * normal).sum(1))       # about the up axis
        # The roll axis points along -up (down) and the servo counts with sign[4].
        return np.unwrap(-self.sign[4] * np.degrees(turn), period=180.0)


def smooth(n: int) -> np.ndarray:
    """n steps from 0 (excluded) to 1 with zero speed at both ends (minimum jerk)."""
    u = np.arange(1, n + 1) / n
    return u**3 * (10 - 15 * u + 6 * u * u)


class GoalPlanner:
    LEANS = np.arange(-65.0, 30.1, 1.0)
    SAMPLES = 24                                                   # inverse kinematics points per move
    # Shortest number of control steps per move (back: Params.back_steps); longer when a joint would exceed Params.speed.
    MIN_STEPS = {"down": 7, "lift": 5, "carry": 6, "ready": 4, "lower": 7, "rise": 6}

    def __init__(self, params: Params | None = None, arm: Arm | None = None, task_file: Path = GOAL_TASK_FILE,
                 clock: dict | None = None):
        self.p, self.arm, self.clock = params or Params(), arm or Arm(), clock
        task = json.loads(Path(task_file).read_text(encoding="utf-8"))
        self.low, self.high = np.array(task["cmd_low"], dtype=float), np.array(task["cmd_high"], dtype=float)
        self.max_delta = np.array(task["max_delta"], dtype=float)
        self.home = np.array(task["home_pose"], dtype=float)
        self.high[3] = min(self.high[3], WRIST_LIMIT_DEG)
        self._reach: dict[tuple, np.ndarray] = {}

    # -------------------------------------------------------------------------------------- geometry
    def _leans_at(self, xyz) -> np.ndarray:
        """Which of LEANS reach this point inside the joint limits (kept per point, squares repeat a lot)."""
        key = tuple(np.round(xyz, 2).tolist())
        if key not in self._reach:
            q = self.arm.ik(np.tile(xyz, (len(self.LEANS), 1)), self.LEANS)[:, :4]      # nan compares as False
            self._reach[key] = (q >= self.low[:4] + 1).all(1) & (q <= self.high[:4] - 1).all(1)
        return self._reach[key]

    def _lean_near(self, wish: float, *points) -> float:
        """Lean closest to the wish that reaches all points, nan if there is none."""
        good = self.LEANS[np.logical_and.reduce([self._leans_at(xyz) for xyz in points])]
        if not len(good):
            return np.nan
        return float(wish) if good.min() <= wish <= good.max() else float(good[np.abs(good - wish).argmin()])

    def push_direction(self, king_xy) -> np.ndarray:
        """Straight away from the arm (-y); on the g/h side along the arm, as the demos do."""
        ray = np.degrees(np.arctan2(*(np.asarray(king_xy) - self.arm.pan_xy)[::-1]))
        angle = np.radians(np.clip(ray, -100.0, -90.0))
        return np.array([np.cos(angle), np.sin(angle)])

    def _way(self, a, b, n: int) -> np.ndarray:
        """Way from a to b around the pan axis (n points x, y), so that it never cuts across the arm's base."""
        va, vb = np.asarray(a) - self.arm.pan_xy, np.asarray(b) - self.arm.pan_xy
        u = np.linspace(0.0, 1.0, n)
        angle = np.arctan2(va[1], va[0]) + u * (np.arctan2(vb[1], vb[0]) - np.arctan2(va[1], va[0]))
        r = np.hypot(*va) + u * (np.hypot(*vb) - np.hypot(*va))
        return self.arm.pan_xy + np.c_[r * np.cos(angle), r * np.sin(angle)]

    # -------------------------------------------------------------------------------------- decisions
    def _swing(self, run_up: float) -> tuple:
        return (run_up, *self.p.swing[0][1:]), *self.p.swing[1:]

    def _choose(self, q_xy, g_xy, run_up: float, away, tall: dict, king: str) -> dict:
        """Leans, heights and jaw direction for one pair. Raises ValueError with the reason if the arm cannot do it."""
        p, begin = self.p, tall[king] + run_up * away
        # One lean for grasp and placement keeps the Queen upright on the board.
        g_xy = g_xy - p.place_off * away
        lean = self._lean_near(p.lean, (*q_xy, p.grasp), (*q_xy, p.above), (*g_xy, p.place), (*g_xy, p.above))
        if np.isnan(lean):
            raise ValueError("out of reach: no common gripper lean for both squares")
        place_lean = self._lean_near(lean + p.place_lean, (*g_xy, p.place), (*g_xy, p.above))
        way = self._way(q_xy, begin, 30)
        gap = {name: np.linalg.norm(way - xy, axis=1).min() for name, xy in tall.items()}
        gap[king] += 36.0 - np.linalg.norm(begin - tall[king])         # the way always ends in front of the King
        over = min(gap.values()) < 34.0
        high = p.over_king if over else p.above
        # Straight up to the full height only beside a King; elsewhere she climbs on the way.
        lift_z = high if any(np.linalg.norm(xy - q_xy) < 60 for xy in tall.values()) else p.above
        lift = (lift_z, self._lean_near(lean, (*q_xy, lift_z)))
        if np.isnan(lift[1]):
            raise ValueError("out of reach: cannot lift the Queen over the piece beside her")
        front = (high, self._lean_near(lean, (*begin, high)))
        if np.isnan(front[1]):
            raise ValueError("out of reach: carry height in front of the King")
        swing = []
        for along, z, x in self._swing(run_up):
            x = self._lean_near(x, (*(tall[king] + along * away), z))
            if np.isnan(x):
                raise ValueError(f"out of reach: swing {along:.0f} mm behind the King at {z:.0f} mm height")
            swing.append(x)
        beside = any(abs(xy[0] - q_xy[0]) < 45 and abs(xy[1] - q_xy[1]) < 24 for xy in tall.values())
        return {"lean": lean, "place_lean": place_lean, "over": bool(over), "lift": lift, "front": front, "swing": swing,
                "run_up": run_up, "jaws": (p.jaw_turned, -p.jaw_turned) if beside else (0.0,)}

    # -------------------------------------------------------------------------------------- track
    def plan(self, pair, start=None, board=(0.0, 0.0), queen_off=(0.0, 0.0), king_off=(0.0, 0.0),
             like: Track | None = None) -> Track:
        """Track for one pair of squares from the start pose (default: home).

        board, queen_off, king_off (mm): shift of the whole board and of the two pieces on it. The scripted expert
        passes the true values because it may read the simulator. `like` copies the decisions and the timing of
        another track, so that both can be compared step by step.
        """
        p, arm = self.p, self.arm
        queen, king = split_pair(pair)
        start = self.home if start is None else np.clip(np.asarray(start, dtype=float), self.low, self.high)
        q_xy, g_xy = arm.square(queen) + board + queen_off, arm.square(king) + board
        k_xy = g_xy + king_off
        away = self.push_direction(arm.square(king))
        if like is None:
            tall = {king: g_xy, **{s: arm.square(s) + board for s, h in BYSTANDERS.items() if h > 60}}
            for run_up in (p.swing[0][0], p.short_run_up):
                try:
                    choice = self._choose(q_xy, g_xy, run_up, away, tall, king)
                except ValueError as reason:
                    track = Track(queen, king, start[None], 0, (0, 0), 0, problems=[str(reason)])
                    continue
                options = [self._track(queen, king, start, q_xy, g_xy, k_xy, away, {**choice, "jaw": jaw}, None)
                           for jaw in choice.pop("jaws")]
                track = min(options, key=lambda t: (len(t.problems), t.info.get("speed", 9.0)))
                if track.ok:
                    break
            if self.clock and track.ok:
                own, common_counts = track.info["counts"], dict(self.clock)
                common_counts["carry"] -= common_counts["ready"] if "ready" in own else 0
                late = [name for name, n in own.items() if n > common_counts[name]]
                if late:
                    track.problems.append(f"needs more steps than the common clock: {', '.join(late)}")
                else:
                    track = self._track(queen, king, start, q_xy, g_xy, k_xy, away, track.info["choice"], common_counts)
        else:
            track = self._track(queen, king, start, q_xy, g_xy, k_xy, away, like.info["choice"], like.info["counts"])
        for s in BYSTANDERS:                   # the King falls away from the arm, up to his own length
            a, b = arm.square(king), arm.square(s)
            along = np.clip((b - a) @ away, 0.0, KING_HEIGHT)
            if np.linalg.norm(a + along * away - b) < 16.0:
                track.problems.append(f"the King would fall onto {s}")
        return track

    def _track(self, queen, king, start, q_xy, g_xy, k_xy, away, choice: dict, counts: dict | None) -> Track:
        p, arm, n, begin = self.p, self.arm, self.SAMPLES, k_xy + choice["run_up"] * away
        lean, jaw, (lift_z, lift_lean), (front_z, front_lean) = (choice[k] for k in ("lean", "jaw", "lift", "front"))

        def line(a, b):                        # (x, y, z, lean, jaw)
            return np.linspace(np.asarray(a, dtype=float), np.asarray(b, dtype=float), n)

        g_xy = g_xy - p.place_off * away
        on_q, on_g = (*q_xy, p.grasp, lean, jaw), (*g_xy, p.place, choice["place_lean"], 0.0)
        over_g = (*g_xy, p.above, choice["place_lean"], 0.0)
        swing = np.array([(*(k_xy + along * away), z, x, 0.0)
                          for (along, z, _), x in zip(self._swing(choice["run_up"]), choice["swing"])])
        climb = np.minimum(np.linspace(0.0, 2.5, n), 1.0)       # reach the carry height early on the way
        carry = np.c_[self._way(q_xy, begin, n), lift_z + climb * (front_z - lift_z),
                      np.linspace(lift_lean, front_lean, n), np.linspace(jaw, 0.0, n)]
        if not choice["over"]:                 # no King in the way: end the carry directly in the start of the swing
            carry[:, 2:4] += np.linspace(0.0, 1.0, n)[:, None] ** 2 * (swing[0, 2:4] - carry[-1, 2:4])
        moves = {"down": line((*q_xy, p.above, lean, jaw), on_q), "lift": line(on_q, (*q_xy, lift_z, lift_lean, jaw)),
                 "carry": carry, "ready": line(carry[-1], swing[0]), "swing": swing, "back": line(swing[-1], over_g),
                 "lower": line(over_g, on_g), "rise": line(on_g, over_g)}
        if not choice["over"]:
            del moves["ready"]
        path = np.concatenate(list(moves.values()))
        q = arm.ik(path[:, :3], path[:, 3])
        if np.isnan(q).any():
            return Track(queen, king, start[None], 0, (0, 0), 0, problems=["out of reach: on the way between the squares"])
        q[:, 4] = arm.roll_for(q, path[:, 4])
        first = sum(len(m) for k, m in moves.items() if k in ("down", "lift", "carry", "ready"))
        q[first:, 4] = q[first - 1, 4]         # the roll rests during swing and placement
        q[:, 4] += min((-180.0, 0.0, 180.0), key=lambda k: (np.maximum(self.low[4] - q[:, 4] - k,
                                                                       q[:, 4] + k - self.high[4]).max().clip(0.0),
                                                            np.abs(q[:, 4] + k).max()))
        joints, at = {}, 0
        for name, m in moves.items():
            joints[name], at = q[at:at + len(m)], at + len(m)

        # Time: minimum jerk along every move, at least MIN_STEPS, no joint faster than Params.speed.
        limit = self.max_delta[:5]
        if counts is None:
            counts = {"reach": max(12, int(np.ceil((1.875 * np.abs(joints["down"][0] - start[:5]) / limit).max()
                                                   / p.speed)))}
            for name, shortest in {**self.MIN_STEPS, "back": p.back_steps}.items():
                if name in joints:
                    rate = np.abs(np.diff(joints[name], axis=0)).max(0) * (n - 1)
                    speed = p.back_speed if name == "back" else p.speed
                    counts[name] = max(shortest, int(np.ceil((1.875 * rate / limit).max() / speed)))
        rows, names = [start[None]], []

        def add(name, arm_rows, grip):
            rows.append(np.c_[arm_rows, np.broadcast_to(grip, len(arm_rows))])
            names.extend([name] * len(arm_rows))

        def move(name, grip):
            x = smooth(counts[name]) * (n - 1)
            add(name, np.stack([np.interp(x, np.arange(n), joints[name][:, j]) for j in range(5)], axis=1), grip)

        u = smooth(counts["reach"])[:, None]
        add("reach", start[:5] + u * (joints["down"][0] - start[:5]),
            start[5] * np.maximum(0.0, 1.0 - np.arange(1, len(u) + 1) / 5))
        move("down", 0.0)
        add("grip", np.tile(joints["down"][-1], (p.grip_steps, 1)), 100.0)
        for name in ("lift", "carry", "ready"):
            if name in joints:
                move(name, 100.0)
        add("swing", joints["swing"][1:], 100.0)
        move("back", 100.0)
        move("lower", 100.0)
        still = joints["lower"][-1]
        add("settle", np.tile(still, (p.settle_steps, 1)), 100.0)
        add("open", np.tile(still, (2 + p.hold_steps, 1)),
            np.r_[0.5 * (100.0 + p.open_to), np.full(1 + p.hold_steps, p.open_to)])
        move("rise", p.open_to)
        rows, names = np.concatenate(rows), np.array(names)

        # What the real arm could not follow is reported, never silently clipped.
        problems = []
        worst = np.maximum(self.low[:5] - rows[1:, :5], rows[1:, :5] - self.high[:5])
        if worst.max() > 1e-6:
            i, j = np.unravel_index(worst.argmax(), worst.shape)
            problems.append(f"joint {('pan', 'lift', 'elbow', 'wrist_flex', 'wrist_roll')[j]} {worst.max():.0f} deg "
                            f"beyond its limit in {names[i]}")
        ratio = np.abs(np.diff(rows[:, :5], axis=0)) / self.max_delta[:5]
        if ratio.max() > 1.0 + 1e-6:
            i, j = np.unravel_index(ratio.argmax(), ratio.shape)
            problems.append(f"too fast: {names[i]} needs {ratio.max():.2f} x max_delta on joint {j}")
        steps = {str(name): int(np.flatnonzero(names == name)[0]) for name in dict.fromkeys(names)}
        release = steps["open"] + 1
        return Track(queen, king, rows, release, (steps["swing"], steps["swing"] + 2), len(names) - release - 1, lean,
                     problems, {"choice": choice, "counts": counts, "steps": steps, "length": len(names),
                                "speed": round(float(ratio.max()), 2),
                                "wrist_max": round(float(rows[counts["reach"]:, 3].max()), 1),
                                "margin_deg": round(float(-worst.max()), 1)})


class GoalTracks:
    """Computed tracks behind the interface of qk_expert.QKTracks: a track per (pair, start pose), made on demand."""

    def __init__(self, planner: GoalPlanner | None = None):
        self.planner = planner or GoalPlanner()
        self.plans: list[Track] = []
        self.tracks: list[np.ndarray] = []             # 30 Hz rows like the recorded tracks
        self.release: list[int] = []

    def __len__(self) -> int:
        return len(self.plans)

    def add(self, plan: Track) -> int:
        n = len(plan.rows)
        at = np.arange(FRAME_STRIDE * (n - 1) + 1) / FRAME_STRIDE
        self.plans.append(plan)
        self.tracks.append(np.stack([np.interp(at, np.arange(n), plan.rows[:, j]) for j in range(6)], axis=1))
        self.release.append(plan.release)
        return len(self.plans) - 1

    def set(self, plan: Track) -> int:
        """Keep only this track (one per episode)."""
        self.plans, self.tracks, self.release = [], [], []
        return self.add(plan)

    def command(self, i: int, t: int) -> np.ndarray:
        rows = self.plans[i].rows
        return rows[min(t + 1, len(rows) - 1)]


# ------------------------------------------------------------------------------------------ files and command line
def export() -> None:
    """Read the arm geometry from the V3 model and write the task file with the wider pan range."""
    import mujoco
    from qk_env import QK_TASK_FILE, QueensKissEnv

    env = QueensKissEnv(randomize=False, render_images=False, seed=0)
    m, d, b = env.robot.model, mujoco.MjData(env.robot.model), env.board
    d.qpos[:] = env.robot.data.qpos
    d.qpos[env._arm_qadr] = 0.0
    mujoco.mj_kinematics(m, d)
    joints = [int(j) for j in np.flatnonzero(np.isin(m.jnt_qposadr, env._arm_qadr))]
    rot, base = d.xmat[env._link6].reshape(3, 3), np.array([0.0, 0.0, b["surface_z"] * 1000])
    test = np.array([-20.0, 20.0])                         # far apart: the calibration rounds to encoder ticks
    sim = np.degrees([env.robot.to_sim([v] * 5 + [0.0])[:5] for v in test])
    sign = np.sign(sim[1] - sim[0])
    arm = {"source": "sim_v3 model, all arm joints at zero; z above the board surface",
           "anchor_mm": np.round(d.xanchor[joints] * 1000 - base, 5).tolist(),
           "axis": np.round(d.xaxis[joints], 9).tolist(),
           "pinch_mm": np.round(d.site_xpos[env._pinch] * 1000 - base, 5).tolist(),
           "up": np.round(rot[:, 1], 9).tolist(), "jaw": np.round(rot[:, 0], 9).tolist(),
           "sign": sign.tolist(), "offset_deg": np.round((sim - sign * test[:, None]).mean(0), 3).tolist(),
           "board": {"center_mm": (np.array(b["center_xy"]) * 1000).tolist(), "pitch_mm": b["pitch_xy"][0] * 1000,
                     "yaw_deg": b["yaw_deg"]}}
    ARM_FILE.write_text(json.dumps(arm, indent=1) + "\n", encoding="utf-8", newline="\n")
    task = json.loads(QK_TASK_FILE.read_text(encoding="utf-8"))
    task["note"] = ("qk_task.json with a wider command range for free squares: pan down to -55 deg (the demos on the "
                    f"a file reach -58), wrist_flex up to {WRIST_LIMIT_DEG} deg (stop of the real arm); without the "
                    f"start poses {STUCK_STARTS}")
    task["cmd_low"][0], task["cmd_high"][3] = -55.0, WRIST_LIMIT_DEG
    task["start_poses"] = [pose for i, pose in enumerate(task["start_poses"]) if i not in STUCK_STARTS]
    keep = ("task_name", "instruction", "note", "dynamics", "control_hz", "joints", "max_delta", "cmd_low", "cmd_high",
            "home_pose", "start_poses", "horizon")
    GOAL_TASK_FILE.write_text(json.dumps({k: task[k] for k in keep}) + "\n", encoding="utf-8", newline="\n")
    env.close()
    print(f"-> {ARM_FILE}\n-> {GOAL_TASK_FILE}")


def _problems(queen: str) -> dict[str, str]:
    planner = GoalPlanner()
    pairs = [(queen, king) for king in SQUARES if king != queen and king not in BYSTANDERS]
    return {q + k: next(iter(planner.plan((q, k)).problems), "") for q, k in pairs}


def reachable(workers: int = 3) -> dict:
    """Every pair of free squares: possible, or the first reason why not."""
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(workers) as pool:
        found = {k: v for part in pool.map(_problems, [s for s in SQUARES if s not in BYSTANDERS], chunksize=4)
                 for k, v in part.items()}
    return {"ok": [k for k, v in found.items() if not v], "not": {k: v for k, v in found.items() if v}}


def free_pairs(n_demo: int = 200, n_new: int = 200, seed: int = 0) -> dict:
    """Split of all pairs that fit the common clock, also with the board shifted as in the scene real_sharp.

    demo: pairs with demos; practice: only driven during the reinforcement learning; new: never seen before the final
    test. The five test pairs are in none of them.
    """
    planner = GoalPlanner(clock=CLOCK)
    boards = [(0.0, 8.0), *((x, y) for x in (-8.0, 8.0) for y in (-1.0, 17.0))]
    names = ["".join(split_pair(p)) for p in json.loads(REACHABLE_FILE.read_text(encoding="utf-8"))["ok"]]
    names = [p for p in names if p not in TEST_PAIRS and all(planner.plan(p, board=b).ok for b in boards)]
    names = [names[i] for i in np.random.default_rng(seed).permutation(len(names))]
    new = [p for p in names if p not in TRAIN_PAIRS][:n_new]            # the eight training pairs stay known
    rest = [p for p in names if p not in new]
    return {"clock": CLOCK, "demo": rest[:n_demo], "practice": rest[n_demo:], "new": new}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("export", "show", "reachable", "free"))
    parser.add_argument("squares", nargs="*")
    args = parser.parse_args()
    if args.cmd == "export":
        export()
        return
    if args.cmd == "show":
        planner = GoalPlanner()
        track = planner.plan(args.squares)
        point, up, _ = planner.arm.fk(track.rows)
        lean, start = planner.arm.lean(point, up), {v: k for k, v in track.info["steps"].items()}
        for t, (row, xyz, tilt) in enumerate(zip(track.rows, point, lean)):
            print(f"{t:3d} {start.get(t - 1, ''):7s} pinch {np.round(xyz).astype(int).tolist()} lean {tilt:4.0f} | "
                  f"{np.round(row, 1).tolist()}")
        print(f"release {track.release}, swing {track.push}, {track.info}\nproblems: {track.problems or 'none'}")
        sys.exit(0 if track.ok else 1)
    if args.cmd == "free":
        result = free_pairs()
        FREE_PAIRS_FILE.write_text(json.dumps(result) + "\n", encoding="utf-8", newline="\n")
        print({k: len(result[k]) for k in ("demo", "practice", "new")}, f"-> {FREE_PAIRS_FILE}")
        return
    result = reachable()
    REACHABLE_FILE.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(result['ok'])} of {len(result['ok']) + len(result['not'])} pairs -> {REACHABLE_FILE}")


if __name__ == "__main__":
    main()
