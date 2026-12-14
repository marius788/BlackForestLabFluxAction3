"""Success criterion of a pawn move, checked at the physics solver frequency.

Same rules as ``cloud/check_pawn_replays.py::screen_move``, rewritten as a class so that an
environment can call ``observe()`` after every physics step and read the result at any time.
``tests/test_rl_move_checker.py`` replays recorded episodes through both and requires identical
results. Do not change a threshold here without changing it there as well.
"""

from __future__ import annotations

import re

import numpy as np

import common  # noqa: F401  (puts cloud/ on sys.path)
from sim import square_to_world_xyz

TASK_PATTERN = re.compile(r"move the white pawn from ([a-h]2) to ([a-h][34])")

LIFT_M = 0.010          # the pawn must rise at least 10 mm above the board
GRASP_S = 0.040         # both jaws hold it for at least 40 ms at that height
RELEASE_S = 0.100       # at the end it stands for at least 100 ms on the target, jaws off
HEIGHT_M = 0.003        # foot within 3 mm of the board surface
UPRIGHT_DEG = 15.0      # tilted at most 15 degrees
NEIGHBOR_M = 0.005      # no other piece moves 5 mm or more
PENETRATION_M = 0.001   # no piece sinks 1 mm or more into the board


def parse_task(task: str) -> tuple[str, str]:
    """'move the white pawn from e2 to e4' -> ('e2', 'e4')."""
    match = TASK_PATTERN.fullmatch(task.strip())
    if not match:
        raise ValueError(f"Unsupported task: {task!r}")
    return match.group(1), match.group(2)


def task_text(start: str, end: str) -> str:
    return f"move the white pawn from {start} to {end}"


class MoveChecker:
    """Tracks one pawn move. Create it after the scene is in its initial state."""

    def __init__(self, robot, start: str, end: str):
        self.start, self.end = start, end
        model, data = robot.model, robot.data
        self.model, self.data = model, data
        board = robot.camera_cfg["board"]
        self.pawn = data.body(f"w_pawn_{start}")
        pawn_id = self.pawn.id
        self.others = [i for i in range(model.nbody)
                       if i != pawn_id and model.body(i).name.startswith(("w_", "b_"))]
        self.initial = data.xpos[self.others].copy()
        self.start_xyz = np.asarray(square_to_world_xyz(start, board))
        self.goal = np.asarray(square_to_world_xyz(end, board))
        self.half = board["square_size"] / 2
        self.on_start = bool(np.max(np.abs(self.pawn.xpos[:2] - self.start_xyz[:2])) < self.half)
        self.peak = float(self.pawn.xpos[2])
        self.other_geom = np.isin(model.geom_bodyid, self.others)
        self.piece_geom = self.other_geom | (model.geom_bodyid == pawn_id)
        self.arm = np.array(["_collision_" in model.geom(i).name for i in range(model.ngeom)])
        self.target_geom = model.geom_bodyid == pawn_id
        self.left = model.geom("link_6_left_jaw_collision_0").id
        self.right = model.geom("link_6_right_jaw_collision_0").id
        self.slab = model.geom("chessboard_slab").id
        self.dt = model.opt.timestep
        self.upright_cos = np.cos(np.deg2rad(UPRIGHT_DEG))
        self.penetration = 0.0
        self.max_shift = 0.0
        self.touched: set[str] = set()
        self.contact_parts: set[str] = set()
        self.first_contact = None
        self.hold_steps = self.best_hold = self.settled_steps = 0
        self.frame = 0  # set by the caller: index of the 30 Hz control frame being executed
        # Live flags of the most recent physics step, for rewards.
        self.left_touch = self.right_touch = self.held = self.settled = False
        self.touched_now = False

    def observe(self) -> None:
        """Call after every mj_step (``MujocoRobot.send_action(..., on_substep=checker.observe)``)."""
        # Same arithmetic as screen_move, with fewer numpy calls (this runs ~50 times per RL step).
        data, pawn = self.data, self.pawn
        pos = pawn.xpos
        z = float(pos[2])
        if z > self.peak:
            self.peak = z
        shift = data.xpos[self.others] - self.initial
        moved = float(np.sqrt((shift * shift).sum(axis=1).max(initial=0)))
        if moved > self.max_shift:
            self.max_shift = moved
        contact = data.contact
        pairs = contact.geom
        a, b = pairs[:, 0], pairs[:, 1]
        slab_a, slab_b = a == self.slab, b == self.slab
        if slab_a.any() or slab_b.any():
            board_hit = (slab_a & self.piece_geom[b]) | (slab_b & self.piece_geom[a])
            depth = float(-contact.dist[board_hit].min(initial=0.0))
            if depth > self.penetration:
                self.penetration = depth
        contacts = np.concatenate((a[self.target_geom[b]], b[self.target_geom[a]]))
        self.left_touch = bool((contacts == self.left).any())
        self.right_touch = bool((contacts == self.right).any())
        dz = z - self.goal[2]
        self.held = bool(dz >= LIFT_M and self.left_touch and self.right_touch)
        self.hold_steps = self.hold_steps + 1 if self.held else 0
        if self.hold_steps > self.best_hold:
            self.best_hold = self.hold_steps
        self.settled = bool(
            (contacts == self.slab).any() and not self.arm[contacts].any()
            and pawn.xmat[8] >= self.upright_cos and abs(dz) < HEIGHT_M
            and abs(pos[0] - self.goal[0]) < self.half and abs(pos[1] - self.goal[1]) < self.half
        )
        self.settled_steps = self.settled_steps + 1 if self.settled else 0
        self.touched_now = False
        arm_a, arm_b = self.arm[a], self.arm[b]
        if not ((arm_a & self.other_geom[b]).any() or (arm_b & self.other_geom[a]).any()):
            return
        for part, obj in ((a, b), (b, a)):
            for j in np.flatnonzero(self.arm[part] & self.other_geom[obj]):
                if self.first_contact is None:
                    self.first_contact = self.frame
                self.touched.add(self.model.body(self.model.geom_bodyid[obj[j]]).name)
                self.contact_parts.add(self.model.geom(part[j]).name)
                self.touched_now = True

    def checks(self) -> dict[str, bool]:
        """The ten checks if the episode ended now."""
        pawn = self.pawn
        delta = pawn.xpos - self.goal
        return {
            "start": self.on_start,
            "lift": self.peak - self.goal[2] >= LIFT_M,
            "grasp": self.best_hold * self.dt >= GRASP_S,
            "release": self.settled_steps * self.dt >= RELEASE_S,
            "square": bool(np.max(np.abs(delta[:2])) < self.half),
            "height": bool(abs(delta[2]) < HEIGHT_M),
            "upright": bool(pawn.xmat[8] >= self.upright_cos),
            "neighbors": self.max_shift < NEIGHBOR_M,
            "board_penetration": self.penetration < PENETRATION_M,
            "unintended_contact": not self.touched,
        }

    def success(self) -> bool:
        return all(self.checks().values())

    def result(self) -> dict:
        """Same keys and rounding as ``screen_move``."""
        checks = self.checks()
        delta = self.pawn.xpos - self.goal
        shift = np.linalg.norm(self.data.xpos[self.others] - self.initial, axis=1).max(initial=0)
        return {
            "move": f"{self.start}-{self.end}",
            "passed": all(checks.values()),
            "failed_checks": " ".join(k for k, ok in checks.items() if not ok),
            "lift_mm": round((self.peak - self.goal[2]) * 1000, 2),
            "max_grasp_ms": round(self.best_hold * self.dt * 1000, 2),
            "final_support_ms": round(self.settled_steps * self.dt * 1000, 2),
            "target_error_mm": round(np.linalg.norm(delta[:2]) * 1000, 2),
            "other_shift_mm": round(shift * 1000, 2),
            "max_other_shift_mm": round(self.max_shift * 1000, 3),
            "max_penetration_mm": round(self.penetration * 1000, 3),
            "touched_others": " ".join(sorted(self.touched)),
            "contact_parts": " ".join(sorted(self.contact_parts)),
            "first_contact_frame": self.first_contact,
        }
