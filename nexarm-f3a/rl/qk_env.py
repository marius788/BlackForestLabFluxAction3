"""Queens Kiss V3 MuJoCo environment (state + 84x84 dual-camera Vision-RL, Lab 12 compatible).

Board setup (5 pieces on the calibrated V3 workcell + red collection box):
  * w_queen_d1 on d5  -> pick up, knock over Black King on e5, place upright on e5
  * b_king_e8  on e5  -> knocked over, then picked up and tossed into collection_box
  * bystanders: w_rook_a1 (d2), w_king_e1 (g1), b_pawn_g7 (g3) -> must stay undisturbed
  reset(queen_square=..., king_square=...) puts Queen and King on other squares; the Queen then has to end on the
  King's square. The names queen_on_e5 / queen_e5_error_mm are kept for the existing reports and mean that square.

Observation (when render_images=True, matching lab12_vision.NexArmVisionEnv):
  * obs["img"] : uint8 (6, 84, 84)  -- stacked RGB [scene (3,84,84), wrist (3,84,84)]
  * obs["prop"]: float32 (13,)      -- normalised measured joints (6), commanded joints (6), t/T (1)
    (for ResidualQueensKissEnv: prop has +6 base_action = 19D)

No privileged object coordinates are included in obs["prop"]: where the fallen Black King rolled
must be seen in the two 84x84 camera images, so the exact same policy deploys on the real robot.
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

import common  # puts cloud/ and rl/ on sys.path
from sim import DEFAULT_CONFIG, KEYS, MujocoRobot, square_to_world_xyz
from sim_v3.build_scene import QUEENS_KISS_LAYOUT, build as build_v3

DETAIL_CAMERA_CONFIG = common.REPO / "config" / "sim_camera_detail.json"
QK_TASK_FILE = common.RL_DIR / "qk_task.json"
QK_TRACKS_FILE = common.RL_DIR / "qk_tracks.npz"

FRAMES_PER_STEP = 3
IMG_SIZE = 84

QUEEN_BODY = "w_queen_d1"
KING_BODY = "b_king_e8"
BYSTANDER_BODIES = ("w_rook_a1", "w_king_e1", "b_pawn_g7")
QUEEN_SQUARE, KING_SQUARE = QUEENS_KISS_LAYOUT[QUEEN_BODY], QUEENS_KISS_LAYOUT[KING_BODY]      # d5, e5

# Box geometry from sim_v3/measurements.toml: center [-294, -365] mm, outer [90, 140, 75] mm, wall 3 mm, floor 4 mm.
BOX_CENTER_XY = np.array([-0.294, -0.365], dtype=float)
BOX_DROP_XYZ = np.array([-0.285, -0.355, 0.175], dtype=float)
BOX_INNER_LO = np.array([-0.336, -0.432, 0.002], dtype=float)
BOX_INNER_HI = np.array([-0.252, -0.298, 0.085], dtype=float)

DEFAULT_QK_DR = {
    "queen_offset_m": 0.0025,
    "king_offset_m": 0.0025,
    "board_offset_m": 0.0020,
    "friction": (0.7, 1.2),
    "mass": (0.95, 1.05),
    "obs_latency_frames": (0, 2),
    "joint_noise_deg": 0.3,
    "start_noise_deg": 1.5,
    "brightness_jitter": 0.06,
    "king_roll_damping": (2.5e-6, 8.0e-6),   # log-uniform, see KING_ROLL_DAMPING
    # Conservative light board magnetism (N at foot contact; real board holds pieces at 90 deg).
    "magnet_force_n": (0.10, 0.30),
    # Folding-board d|e center-hinge tent slope (deg); real board ~0.3-0.5 deg toward h-file.
    "hinge_tent_deg": (0.0, 0.55),
}

# Stage 1 as measured on the real arm on 2026-12-23 (scene 'real' of the training scripts). The old wrist
# colours (grey instead of black) alone made seed 4 lift the push and misplace the Queen.
REAL_QK_DR = {
    "real_config": "qk_real_20261223.json",      # in config/: colour tables and scene camera pose
    "brightness_jitter": 0.0,                    # replaced by photo
    "photo": {"gain": 0.15, "gamma": (0.8, 1.25), "black": 25.0, "channel": 0.05},  # per camera
    "board_center_m": (0.0, 0.008),              # the real board sits about 8 mm further in +y
    "board_offset_m": (0.008, 0.009),            # +- in x and y around it
    "camera_jitter": {"scene": (0.015, 3.0), "wrist": (0.003, 2.0)},   # +- metres, +- degrees per axis
    "queen_target_radius_m": 0.015,
    "p_home": 0.7,                               # real runs always start at home
    "phase1_only": True,                         # model 1 drives the real arm only up to the hand-over
}
# As 'real', with a sharper render and the wrist camera pose fitted on 8 real runs (docs/qk_sim2real.md).
REAL_SHARP_QK_DR = {**REAL_QK_DR, "real_config": "qk_real_sharp_20261223.json", "supersample": 3}
DR_SCENES = {"default": None, "real": REAL_QK_DR, "real_sharp": REAL_SHARP_QK_DR}


# Rolling damping on the rotational DOFs of chess piece freejoints (N*m*s/rad).
# Measured 2026-12-16 on Queens Kiss V3 with smooth board friction (0.4), properly compiled
# tall-royal inertia, solid workcell walls, and pan_xy_mm=[-6, 0]: toppled King rolls realistically
# on the board (max 139 mm vs real 143 mm, 17/20 toward -X, 0 off-board).
KING_ROLL_DAMPING = 5.0e-6


def _king_rot_dofs(model: mujoco.MjModel) -> np.ndarray:
    dof = int(model.jnt_dofadr[model.body_jntadr[model.body(KING_BODY).id]])
    return np.arange(dof + 3, dof + 6)


def resize_real_frame_84(rgb: np.ndarray) -> np.ndarray:
    """Convert a real 640x480 HWC uint8 RGB camera image to 84x84 HWC uint8."""
    if rgb.shape[:2] == (IMG_SIZE, IMG_SIZE):
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    return cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


class FastFisheye84:
    """Fast MuJoCo -> 84x84 fisheye + tone-curve renderer matching sim_camera.py's geometry & colour.

    Precomputes the 84x84 remap grids from a compact 160x120 pinhole render and applies the
    camera's 3x3 CCM + per-channel LUT on 84x84 (7 056 pixels instead of 1 228 800), running >100x
    faster while matching resize_real_frame_84() on real 640x480 USB camera frames.
    """

    RAW_W = 160
    RAW_H = 120

    def __init__(self, model: mujoco.MjModel, camera_cfg: dict, supersample: int = 1):
        self.model = model
        # supersample > 1: render and colour finer, then average down like the resized real images
        size = IMG_SIZE * supersample
        self.raw_w, self.raw_h = self.RAW_W * supersample, self.RAW_H * supersample
        self.cams = ("scene", "wrist")
        self.cam_ids: dict[str, int] = {}
        self.fovy_backup: dict[int, float] = {}
        self.maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.ccm: dict[str, np.ndarray] = {}
        self.bias: dict[str, np.ndarray] = {}
        self.luts: dict[str, list[np.ndarray] | None] = {}

        for name in self.cams:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            self.cam_ids[name] = cid
            p = camera_cfg[name]
            hfov = math.radians(float(p.get("fisheye_hfov_deg", 96.0)))
            k1 = float(p.get("distortion_k1", 0.0))
            cx640, cy480 = p.get("principal_point", [320.0, 240.0])

            # Map each 84x84 pixel center back to its corresponding 640x480 coordinate.
            u84, v84 = np.meshgrid(
                (np.arange(size, dtype=np.float32) + 0.5) * (640.0 / size) - 0.5,
                (np.arange(size, dtype=np.float32) + 0.5) * (480.0 / size) - 0.5,
            )
            dx = u84 + 0.5 - float(cx640)
            dy = v84 + 0.5 - float(cy480)
            r_px = np.hypot(dx, dy)

            th_half = hfov / 2.0
            f_fish = 320.0 / (th_half * (1.0 + k1 * th_half**2))
            # Invert r_px = f_fish * theta * (1 + k1 * theta^2) via 4 Newton iterations.
            theta = np.clip(r_px / f_fish, 0.0, 1.30)
            for _ in range(4):
                f_val = f_fish * theta * (1.0 + k1 * theta**2) - r_px
                df_val = f_fish * (1.0 + 3.0 * k1 * theta**2)
                theta = np.clip(theta - f_val / np.maximum(df_val, 1e-5), 0.0, 1.32)

            # Wide pinhole camera fovy wide enough to cover all 84x84 corners without border clipping.
            max_tan = float(np.tan(np.max(theta))) * 1.06
            f_pin_h = (self.raw_h / 2.0) / max(max_tan * (480.0 / 640.0), 0.5)
            f_pin = min(f_pin_h, (self.raw_w / 2.0) / max(max_tan, 0.5))
            fovy_deg = math.degrees(2.0 * math.atan((self.raw_h / 2.0) / f_pin))
            model.cam_fovy[cid] = fovy_deg

            r_pin = f_pin * np.tan(theta)
            scale = np.where(r_px > 1e-6, r_pin / np.maximum(r_px, 1e-6), 0.0)
            map_x = (self.raw_w / 2.0 + dx * scale - 0.5).astype(np.float32)
            map_y = (self.raw_h / 2.0 + dy * scale - 0.5).astype(np.float32)
            self.maps[name] = (map_x, map_y)

            self.ccm[name] = np.asarray(p.get("ccm", np.eye(3)), dtype=np.float32)
            self.bias[name] = np.asarray(p.get("ccm_bias", [0.0, 0.0, 0.0]), dtype=np.float32)
            if p.get("tone_curve"):
                tc = np.asarray(p["tone_curve"], dtype=np.float32)
                xs = np.arange(256, dtype=np.float32)
                self.luts[name] = [
                    np.clip(np.interp(xs, tc[:, 0], tc[:, ch + 1]), 0, 255).astype(np.uint8)
                    for ch in range(3)
                ]
            elif p.get("lut"):
                self.luts[name] = [
                    np.clip(np.asarray(p["lut"][ch]), 0, 255).astype(np.uint8) for ch in range(3)
                ]
            else:
                self.luts[name] = None

        self.photo: dict[str, list[np.ndarray]] = {}   # per-episode tables applied after the colour tables
        self._renderer: mujoco.Renderer | None = None

    def set_photo(self, name: str, gain: float, gamma: float, black: float, channel: np.ndarray) -> None:
        """Exposure change of one camera: gamma, gain per channel, lifted black level."""
        x = np.arange(256) / 255.0
        self.photo[name] = [np.clip(255.0 * x**gamma * gain * channel[c] + black * (1.0 - x), 0, 255).astype(np.uint8)
                            for c in range(3)]

    def render_stacked(self, data: mujoco.MjData, gain: float = 1.0) -> np.ndarray:
        """Render both cameras and return stacked CHW uint8 array of shape (6, 84, 84)."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.raw_h, self.raw_w)
        out = []
        for name in self.cams:
            self._renderer.update_scene(data, camera=name)
            raw = self._renderer.render()
            mx, my = self.maps[name]
            warped = cv2.remap(raw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            xf = warped.astype(np.float32) @ self.ccm[name].T + self.bias[name]
            if gain != 1.0:
                xf *= gain
            u8 = np.clip(xf, 0, 255).astype(np.uint8)
            luts = self.luts[name]
            if luts is not None:
                u8 = np.stack([cv2.LUT(u8[:, :, c], luts[c]) for c in range(3)], axis=2)
            if name in self.photo:
                u8 = np.stack([cv2.LUT(u8[:, :, c], self.photo[name][c]) for c in range(3)], axis=2)
            if u8.shape[0] != IMG_SIZE:
                u8 = cv2.resize(u8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            out.append(u8)
        return np.ascontiguousarray(np.concatenate(out, axis=2).transpose(2, 0, 1))

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class QueensKissChecker:
    """Physics-frequency task checker for Queens Kiss in V3."""

    LIFT_M = 0.010
    GRASP_S = 0.030
    RELEASE_S = 0.080
    QUEEN_TARGET_RADIUS_M = 0.027   # within 0.75 square of the centre of the King's square
    QUEEN_HEIGHT_TOL_M = 0.005
    QUEEN_UPRIGHT_DEG = 20.0
    KING_TOPPLE_DEG = 42.0
    KING_DISPLACE_M = 0.022
    BYSTANDER_SHIFT_M = 0.018
    BYSTANDER_TILT_DEG = 25.0
    # 2 mm flagged most episodes for an artefact: the King's crown rim hits the slab when it is knocked
    # over (1.8..4.2 mm at only 2..4 N, 22 tracks with DR, 2026-12-16). With solref 0.004 (the minimum
    # at dt = 1.96 ms) the soft contact of a 12 g piece is only ~750 N/m stiff. A piece really sinking
    # into the board goes far deeper.
    PENETRATION_M = 0.005

    def __init__(self, robot: MujocoRobot, queen_square: str = QUEEN_SQUARE, king_square: str = KING_SQUARE):
        model, data = robot.model, robot.data
        self.model, self.data = model, data
        board = robot.camera_cfg["board"]
        self.surface_z = float(board["surface_z"])
        self.queen_square, self.king_square = queen_square, king_square
        self.start_xyz = np.asarray(square_to_world_xyz(queen_square, board), dtype=float)
        self.goal_xyz = np.asarray(square_to_world_xyz(king_square, board), dtype=float)
        self.d5_xyz, self.e5_xyz = self.start_xyz, self.goal_xyz      # old names, used by tools/qk_offset_sweep.py

        self.queen = data.body(QUEEN_BODY)
        self.king = data.body(KING_BODY)
        self.queen_id = self.queen.id
        self.king_id = self.king.id
        self.bystander_ids = [model.body(n).id for n in BYSTANDER_BODIES]
        self.bystander_init = data.xpos[self.bystander_ids].copy()

        self.queen_geom = model.geom_bodyid == self.queen_id
        self.king_geom = model.geom_bodyid == self.king_id
        self.bystander_geom = np.isin(model.geom_bodyid, self.bystander_ids)
        self.piece_geom = self.queen_geom | self.king_geom | self.bystander_geom
        self.arm_geom = np.array(["_collision_" in (model.geom(i).name or "") for i in range(model.ngeom)])

        self.left_jaw = model.geom("link_6_left_jaw_collision_0").id
        self.right_jaw = model.geom("link_6_right_jaw_collision_0").id
        self.slab = model.geom("chessboard_slab").id
        self.dt = float(model.opt.timestep)

        self.queen_upright_cos = math.cos(math.radians(self.QUEEN_UPRIGHT_DEG))
        self.king_topple_cos = math.cos(math.radians(self.KING_TOPPLE_DEG))
        self.bystander_upright_cos = math.cos(math.radians(self.BYSTANDER_TILT_DEG))

        self.queen_peak_z = float(self.queen.xpos[2])
        self.king_peak_z = float(self.king.xpos[2])
        self.queen_hold_steps = self.queen_best_hold = 0
        self.king_hold_steps = self.king_best_hold = 0
        self.queen_settled_steps = 0
        self.king_box_steps = 0
        self.king_was_toppled = False
        self.max_bystander_shift = 0.0
        self.bystander_toppled = False
        self.penetration = 0.0
        self.frame = 0

        # Live step flags for dense reward
        self.queen_left = self.queen_right = self.queen_held = self.queen_settled = False
        self.king_left = self.king_right = self.king_held = self.king_in_box_now = False
        self.bystander_hit_now = False

    def observe(self) -> None:
        data = self.data
        q_pos = self.queen.xpos
        k_pos = self.king.xpos
        if float(q_pos[2]) > self.queen_peak_z:
            self.queen_peak_z = float(q_pos[2])
        if float(k_pos[2]) > self.king_peak_z:
            self.king_peak_z = float(k_pos[2])

        if self.king.xmat[8] < self.king_topple_cos or float(np.linalg.norm(k_pos[:2] - self.goal_xyz[:2])) >= self.KING_DISPLACE_M:
            self.king_was_toppled = True

        shift = np.linalg.norm(data.xpos[self.bystander_ids] - self.bystander_init, axis=1).max(initial=0.0)
        if float(shift) > self.max_bystander_shift:
            self.max_bystander_shift = float(shift)
        for bid in self.bystander_ids:
            if data.xmat[bid, 8] < self.bystander_upright_cos:
                self.bystander_toppled = True

        contact = data.contact
        ncon = int(data.ncon)
        if ncon > 0:
            pairs = contact.geom[:ncon]
            a, b = pairs[:, 0], pairs[:, 1]
            dist = contact.dist[:ncon]
        else:
            a = b = np.empty(0, dtype=np.int32)
            dist = np.empty(0, dtype=float)

        slab_a, slab_b = a == self.slab, b == self.slab
        if slab_a.any() or slab_b.any():
            hit = (slab_a & self.piece_geom[b]) | (slab_b & self.piece_geom[a])
            depth = float(-dist[hit].min(initial=0.0))
            if depth > self.penetration:
                self.penetration = depth

        q_contacts = np.concatenate((a[self.queen_geom[b]], b[self.queen_geom[a]])) if ncon else a
        self.queen_left = bool((q_contacts == self.left_jaw).any())
        self.queen_right = bool((q_contacts == self.right_jaw).any())
        self.queen_held = bool((q_pos[2] - self.surface_z) >= self.LIFT_M and self.queen_left and self.queen_right)
        self.queen_hold_steps = self.queen_hold_steps + 1 if self.queen_held else 0
        if self.queen_hold_steps > self.queen_best_hold:
            self.queen_best_hold = self.queen_hold_steps

        q_dist_goal = float(np.linalg.norm(q_pos[:2] - self.goal_xyz[:2]))
        self.queen_settled = bool(
            not self.arm_geom[q_contacts].any()
            and self.queen.xmat[8] >= self.queen_upright_cos
            and abs(float(q_pos[2]) - self.surface_z) < self.QUEEN_HEIGHT_TOL_M
            and q_dist_goal <= self.QUEEN_TARGET_RADIUS_M
        )
        self.queen_settled_steps = self.queen_settled_steps + 1 if self.queen_settled else 0

        k_contacts = np.concatenate((a[self.king_geom[b]], b[self.king_geom[a]])) if ncon else a
        self.king_left = bool((k_contacts == self.left_jaw).any())
        self.king_right = bool((k_contacts == self.right_jaw).any())
        self.king_held = bool(self.king_left and self.king_right and float(k_pos[2]) > self.surface_z + 0.008)
        self.king_hold_steps = self.king_hold_steps + 1 if self.king_held else 0
        if self.king_hold_steps > self.king_best_hold:
            self.king_best_hold = self.king_hold_steps

        in_box_bounds = bool(np.all(k_pos >= BOX_INNER_LO) and np.all(k_pos <= BOX_INNER_HI))
        self.king_in_box_now = bool(in_box_bounds and not self.arm_geom[k_contacts].any())
        self.king_box_steps = self.king_box_steps + 1 if self.king_in_box_now else 0

        self.bystander_hit_now = bool(
            ncon and ((self.arm_geom[a] & self.bystander_geom[b]).any() or (self.arm_geom[b] & self.bystander_geom[a]).any())
        )

    def checks(self) -> dict[str, bool]:
        q_pos = self.queen.xpos
        q_dist_goal = float(np.linalg.norm(q_pos[:2] - self.goal_xyz[:2]))
        return {
            "queen_grasp": self.queen_best_hold * self.dt >= self.GRASP_S,
            "queen_lift": (self.queen_peak_z - self.surface_z) >= self.LIFT_M,
            "king_toppled": self.king_was_toppled,
            "queen_on_e5": (
                self.queen_settled_steps * self.dt >= self.RELEASE_S
                and q_dist_goal <= self.QUEEN_TARGET_RADIUS_M
                and self.queen.xmat[8] >= self.queen_upright_cos
            ),
            "king_in_box": self.king_box_steps * self.dt >= 0.050,
            "bystanders": (self.max_bystander_shift < self.BYSTANDER_SHIFT_M) and (not self.bystander_toppled),
            "board_penetration": self.penetration < self.PENETRATION_M,
        }

    def phase1_done(self) -> bool:
        c = self.checks()
        return c["queen_grasp"] and c["king_toppled"] and c["queen_on_e5"]

    def success(self) -> bool:
        return all(self.checks().values())

    def result(self) -> dict:
        c = self.checks()
        q_err = float(np.linalg.norm(self.queen.xpos[:2] - self.goal_xyz[:2])) * 1000.0
        k_box = float(np.linalg.norm(self.king.xpos[:2] - BOX_CENTER_XY)) * 1000.0
        return {
            "passed": all(c.values()),
            "phase1_passed": self.phase1_done(),
            "failed_checks": " ".join(k for k, ok in c.items() if not ok),
            "queen_lift_mm": round((self.queen_peak_z - self.surface_z) * 1000.0, 1),
            "king_lift_mm": round((self.king_peak_z - self.surface_z) * 1000.0, 1),
            "queen_e5_error_mm": round(q_err, 1),
            "king_box_xy_mm": round(k_box, 1),
            "king_final_mm": np.round(self.king.xpos * 1000.0, 1).tolist(),
            "bystander_shift_mm": round(self.max_bystander_shift * 1000.0, 1),
            "penetration_mm": round(self.penetration * 1000.0, 2),
        }


class QueensKissEnv:
    """10 Hz MuJoCo V3 environment for Queens Kiss (supports both Vision dict obs and fast screening)."""

    REWARD_SCALE = 0.1
    PROP_DIM = 13   # measured joints (6) + commanded joints (6) + time (1)
    IMG_SHAPE = (6, IMG_SIZE, IMG_SIZE)

    def __init__(
        self,
        task_file: Path = QK_TASK_FILE,
        camera_config: Path = DETAIL_CAMERA_CONFIG,
        randomize: bool = True,
        render_images: bool = True,
        seed: int | None = None,
        p_home: float = 0.30,
        dr: dict | None = None,
    ):
        task = json.loads(Path(task_file).read_text(encoding="utf-8"))
        self.task = task
        self.randomize = randomize
        self.pause_frames = 0             # 30 Hz frames the arm waits for the new command at the start of a step
        self.render_images = render_images
        self.dr = {**DEFAULT_QK_DR, **(dr or {})}
        self.p_home = float(self.dr.get("p_home", p_home))
        self.phase1_only = bool(self.dr.get("phase1_only", False))
        self.stop_step: int | None = None   # end of a phase-1-only episode, set by the caller after reset
        self.rng = np.random.default_rng(seed)

        self.horizon = int(task["horizon"])
        self.max_delta = np.asarray(task["max_delta"], dtype=float)
        self.low = np.asarray(task["cmd_low"], dtype=float)
        self.high = np.asarray(task["cmd_high"], dtype=float)
        self.center = (self.low + self.high) / 2.0
        self.scale = np.maximum((self.high - self.low) / 2.0, 1e-3)

        model, cfg = build_v3(camera_config=camera_config, piece_layout=QUEENS_KISS_LAYOUT)
        self._king_rot = _king_rot_dofs(model)
        model.dof_damping[self._king_rot] = KING_ROLL_DAMPING
        if task.get("dynamics", "action") == "action" and "action_dynamics" in cfg:
            cfg.setdefault("physics", {}).update(cfg["action_dynamics"])
        self.robot = MujocoRobot(model, fps=30, config_path=DEFAULT_CONFIG, camera_config=cfg)
        m, d = self.robot.model, self.robot.data
        mujoco.mj_setConst(m, d)
        self.board = self.robot.camera_cfg["board"]
        self.robot.reset()

        self._snapshot = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.ctrl.copy())
        self._mount = m.body("nexarm_mount").id
        self._mount_pos = m.body_pos[self._mount].copy()
        self._cam_pos0, self._cam_quat0 = m.cam_pos.copy(), m.cam_quat.copy()
        pieces = [i for i in range(m.nbody) if (m.body(i).name or "").startswith(("w_", "b_"))]
        self._pieces = np.array(pieces, dtype=np.int32)
        self._piece_geoms = np.flatnonzero(np.isin(m.geom_bodyid, pieces))
        self._slab = m.geom("chessboard_slab").id
        self._friction0 = m.geom_friction[:, 0].copy()
        self._mass0 = m.body_mass.copy()
        self._inertia0 = m.body_inertia.copy()
        self._pinch = m.site("pinch_site").id
        self._link6 = m.body("link_6_gripper_base").id

        # Arm joint indices for DLS IK in the scripted demo expert
        self._arm_qadr = np.array(self.robot.qpos[:5], dtype=np.int32)
        self._arm_dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in (
            "joint_1_base_to_link_1", "joint_2_link_1_to_link_2", "joint_3_link_2_to_link_3",
            "joint_4_link_3_to_link_4", "joint_5_link_4_to_link_5",
        )], dtype=np.int32)
        self._arm_range = self.robot.limits[:5].copy()

        self.prop_dim = self.PROP_DIM
        self.img_shape = self.IMG_SHAPE
        self.act_dim = 6
        self.max_action = 1.0
        self._fisheye: FastFisheye84 | None = FastFisheye84(
            m, self.robot.camera_cfg, int(self.dr.get("supersample", 1))) if render_images else None
        self.checker: QueensKissChecker = None  # type: ignore[assignment]
        self._gain = 1.0
        if self.dr.get("real_config"):
            self._load_real_config(DEFAULT_CONFIG.parent / self.dr["real_config"])
        self._fk_data = mujoco.MjData(m)
        self.reset()

    def _load_real_config(self, path: Path) -> None:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        x, y = np.asarray(cfg["scene_camera"]["xyaxes"], dtype=float).reshape(2, 3)
        x = x / np.linalg.norm(x)
        y = y - x * (x @ y)
        y = y / np.linalg.norm(y)
        cid = self.robot.model.camera("scene").id
        self._cam_pos0[cid] = cfg["scene_camera"]["pos"]
        mujoco.mju_mat2Quat(self._cam_quat0[cid], np.column_stack([x, y, np.cross(x, y)]).ravel())
        if "wrist_camera" in cfg:
            cid = self.robot.model.camera("wrist").id
            rot, delta, quat = np.zeros(9), np.zeros(4), np.zeros(4)
            mujoco.mju_quat2Mat(rot, self._cam_quat0[cid])
            self._cam_pos0[cid] += rot.reshape(3, 3) @ (np.asarray(cfg["wrist_camera"]["shift_mm"]) / 1000)
            turn = np.radians(cfg["wrist_camera"]["rotation_deg"])
            angle = float(np.linalg.norm(turn))
            mujoco.mju_axisAngle2Quat(delta, turn / angle, angle)
            mujoco.mju_mulQuat(quat, self._cam_quat0[cid], delta)
            self._cam_quat0[cid] = quat
        if self._fisheye is not None:
            self._fisheye.luts = {n: [np.asarray(t, dtype=np.uint8) for t in v] for n, v in cfg["luts"].items()}

    def joint_shift(self, q5, shift_xy) -> np.ndarray:
        """Joint change (deg) that moves the pinch point by shift_xy (m) at the same height and tilt."""
        m, d = self.robot.model, self._fk_data
        d.qpos[:] = self.robot.data.qpos

        def fk(q):
            d.qpos[self._arm_qadr] = self.robot.to_sim([*q.tolist(), 0.0])[:5]
            mujoco.mj_kinematics(m, d)
            return np.r_[d.site_xpos[self._pinch], 0.1 * d.xmat[self._link6].reshape(3, 3)[2]]

        q5 = np.asarray(q5, dtype=float)
        goal, q = fk(q5) + np.r_[shift_xy, 0.0, 0.0, 0.0, 0.0], q5.copy()
        for _ in range(4):
            now = fk(q)
            jac = np.stack([(fk(q + 0.5 * np.eye(5)[i]) - now) / 0.5 for i in range(4)], axis=1)
            q[:4] += np.linalg.lstsq(jac, goal - now, rcond=None)[0]
        return q - q5

    def _joint_degrees(self) -> np.ndarray:
        return np.asarray(self.robot.from_sim(self.robot.data.qpos[self.robot.qpos]), dtype=float)

    def _set_arm(self, degrees: np.ndarray) -> None:
        d = self.robot.data
        sim_q = self.robot.to_sim(degrees.tolist())
        for qadr, val in zip(self.robot.qpos, sim_q):
            d.qpos[qadr] = val
        d.qpos[self.robot.model.joint("left_jaw_slide_joint").qposadr[0]] = sim_q[5]
        d.ctrl[:] = sim_q
        if len(d.act):
            d.act[:] = 0.0

    def _shift_piece_xy(self, body_name: str, dx: float, dy: float) -> None:
        m, d = self.robot.model, self.robot.data
        jid = m.body(body_name).jntadr[0]
        qadr = m.jnt_qposadr[jid]
        d.qpos[qadr] += dx
        d.qpos[qadr + 1] += dy

    def physics_stable(self, expected_time: float | None = None) -> bool:
        d = self.robot.data
        if expected_time is not None and not math.isclose(d.time, expected_time, rel_tol=0.0, abs_tol=1e-4):
            return False
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.xpos).all()):
            return False
        if np.any(np.abs(d.qvel) > 250.0):
            return False
        return True

    def _potential(self) -> float:
        """Smooth staged potential function in [0, ~8.5] tracking progress through Queens Kiss."""
        c = self.checker
        pinch = self.robot.data.site_xpos[self._pinch]
        q_pos = c.queen.xpos
        k_pos = c.king.xpos
        sz = c.surface_z

        # Stage 1 & 2: Queen from her square -> knock over King -> upright on his square
        if not c.phase1_done():
            q_grasp_pt = q_pos + np.array([0.0, 0.0, 0.038])
            d_grip_q = float(np.linalg.norm(pinch - q_grasp_pt))
            reach_q = 0.8 * (1.0 - math.tanh(8.0 * d_grip_q))
            touch_q = 0.25 * (int(c.queen_left) + int(c.queen_right))
            q_lift = min(max(float(q_pos[2] - sz) / 0.025, 0.0), 1.0)
            lift_score = 1.0 * q_lift if (c.queen_left and c.queen_right) else 0.2 * q_lift
            d_q_goal = float(np.linalg.norm(q_pos[:2] - c.goal_xyz[:2]))
            carry_q = 1.2 * (1.0 - math.tanh(12.0 * d_q_goal))
            topple_bonus = 1.2 if c.king_was_toppled else 0.0
            settle_bonus = 0.8 if c.queen_settled else 0.0
            return reach_q + touch_q + lift_score + carry_q + topple_bonus + settle_bonus

        # Stage 3 & 4: Phase 1 locked in (4.5 base) -> pick up fallen Black King & toss into red box
        base = 4.5
        if c.king_in_box_now:
            return base + 4.0
        k_grasp_pt = k_pos + np.array([0.0, 0.0, 0.012])
        d_grip_k = float(np.linalg.norm(pinch - k_grasp_pt))
        reach_k = 0.9 * (1.0 - math.tanh(7.0 * d_grip_k))
        touch_k = 0.3 * (int(c.king_left) + int(c.king_right))
        k_lift = min(max(float(k_pos[2] - sz) / 0.080, 0.0), 1.0)
        lift_k = 1.2 * k_lift if (c.king_left and c.king_right) else 0.3 * k_lift
        d_k_box = float(np.linalg.norm(k_pos[:2] - BOX_CENTER_XY))
        carry_k = 1.4 * (1.0 - math.tanh(5.0 * d_k_box)) * max(k_lift, 0.2)
        return base + reach_k + touch_k + lift_k + carry_k

    def _build_obs(self):
        delayed = self._history[0]
        noise = self.rng.normal(0.0, self.dr["joint_noise_deg"], 6) if self.randomize else 0.0
        measured = delayed + noise
        prop = np.concatenate([
            (measured - self.center) / self.scale,
            (self.cmd - self.center) / self.scale,
            [self.t / self.horizon],
        ]).astype(np.float32)
        if not self.render_images:
            return prop
        assert self._fisheye is not None
        img = self._fisheye.render_stacked(self.robot.data, gain=self._gain)
        return {"img": img, "prop": prop}

    def _square_shift(self, queen_square: str, king_square: str) -> tuple[np.ndarray, np.ndarray]:
        """Displacement (m) of Queen and King from the squares of the scene file (d5, e5)."""
        taken = {QUEENS_KISS_LAYOUT[b]: b for b in BYSTANDER_BODIES}
        if queen_square == king_square or queen_square in taken or king_square in taken:
            raise ValueError(f"Queen on {queen_square}, King on {king_square}: two different squares, "
                             f"none of {', '.join(taken)} (bystanders)")
        xy = {s: np.asarray(square_to_world_xyz(s, self.board)[:2]) for s in
              (queen_square, king_square, QUEEN_SQUARE, KING_SQUARE)}
        return xy[queen_square] - xy[QUEEN_SQUARE], xy[king_square] - xy[KING_SQUARE]

    def reset(self, start_state=None, queen_offset=None, king_offset=None,
              queen_square: str = QUEEN_SQUARE, king_square: str = KING_SQUARE):
        queen_shift, king_shift = self._square_shift(queen_square, king_square)
        m, d = self.robot.model, self.robot.data
        m.body_pos[self._mount] = self._mount_pos
        m.cam_pos[:], m.cam_quat[:] = self._cam_pos0, self._cam_quat0
        m.geom_friction[:, 0] = self._friction0
        m.body_mass[:] = self._mass0
        m.body_inertia[:] = self._inertia0
        m.dof_damping[self._king_rot] = KING_ROLL_DAMPING
        if self.robot.magnet is not None:
            self.robot.magnet.force_n = self.robot.magnet.nominal_force_n
            self.robot.magnet.hinge_tent_deg = self.robot.magnet.nominal_hinge_tent_deg
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = (a.copy() for a in self._snapshot)
        d.time = 0.0

        if start_state is not None:
            pose = np.asarray(start_state, dtype=float)
        elif self.rng.random() < self.p_home:
            pose = np.asarray(self.task["home_pose"], dtype=float)
        else:
            starts = self.task["start_poses"]
            pose = np.asarray(starts[int(self.rng.integers(len(starts)))], dtype=float)
            if self.randomize:
                pose = pose + np.r_[self.rng.normal(0.0, self.dr["start_noise_deg"], 5), 0.0]

        q_off = np.zeros(2)
        k_off = np.zeros(2)
        b_off = np.zeros(2)
        friction = mass = 1.0
        latency = 0
        king_damping = KING_ROLL_DAMPING
        magnet_force_n = self.robot.magnet.nominal_force_n if self.robot.magnet is not None else 0.0
        hinge_tent_deg = self.robot.magnet.nominal_hinge_tent_deg if self.robot.magnet is not None else 0.0
        self._gain = 1.0

        if self.randomize:
            lim_q = self.dr["queen_offset_m"]
            lim_k = self.dr["king_offset_m"]
            q_off = self.rng.uniform(-lim_q, lim_q, 2)
            k_off = self.rng.uniform(-lim_k, lim_k, 2)
            lim_b = self.dr["board_offset_m"]
            b_off = self.rng.uniform(-np.asarray(lim_b), lim_b, 2) + np.asarray(self.dr.get("board_center_m", (0.0, 0.0)))
            m.body_pos[self._mount, :2] = self._mount_pos[:2] - b_off
            friction = float(self.rng.uniform(*self.dr["friction"]))
            m.geom_friction[self._slab, 0] = self._friction0[self._slab] * friction
            m.geom_friction[self._piece_geoms, 0] = self._friction0[self._piece_geoms] * friction
            mass = float(self.rng.uniform(*self.dr["mass"]))
            m.body_mass[self._pieces] = self._mass0[self._pieces] * mass
            m.body_inertia[self._pieces] = self._inertia0[self._pieces] * mass
            mujoco.mj_setConst(m, d)
            lo_lat, hi_lat = self.dr["obs_latency_frames"]
            latency = int(self.rng.integers(lo_lat, hi_lat + 1))
            jit = float(self.dr.get("brightness_jitter", 0.0))
            if jit > 0:
                self._gain = float(self.rng.uniform(1.0 - jit, 1.0 + jit))
            lo_kd, hi_kd = self.dr["king_roll_damping"]
            king_damping = float(np.exp(self.rng.uniform(np.log(lo_kd), np.log(hi_kd))))
            m.dof_damping[self._king_rot] = king_damping
            if self.robot.magnet is not None and "magnet_force_n" in self.dr:
                lo_mag, hi_mag = self.dr["magnet_force_n"]
                magnet_force_n = float(self.rng.uniform(lo_mag, hi_mag))
                self.robot.magnet.force_n = magnet_force_n
            if self.robot.magnet is not None and "hinge_tent_deg" in self.dr:
                lo_tent, hi_tent = self.dr["hinge_tent_deg"]
                hinge_tent_deg = float(self.rng.uniform(lo_tent, hi_tent))
                self.robot.magnet.hinge_tent_deg = hinge_tent_deg

        if self.randomize:
            self._jitter_cameras()
            self._jitter_photo()

        if queen_offset is not None:
            q_off = np.asarray(queen_offset, dtype=float)
        if king_offset is not None:
            k_off = np.asarray(king_offset, dtype=float)

        self.cmd = np.clip(pose, self.low, self.high)
        self._set_arm(self.cmd)
        self._shift_piece_xy(QUEEN_BODY, *(queen_shift + q_off).tolist())
        self._shift_piece_xy(KING_BODY, *(king_shift + k_off).tolist())
        self.robot.step_physics(40)
        d.time = 0.0

        self.t = 0
        self.stop_step = None
        self.ret = 0.0
        self._success_awarded = False
        self._bystander_penalized = False
        self._pen_penalized = False
        self._history = collections.deque([self._joint_degrees()] * (latency + 1), maxlen=latency + 1)
        self.checker = QueensKissChecker(self.robot, queen_square, king_square)
        self.checker.QUEEN_TARGET_RADIUS_M = float(
            self.dr.get("queen_target_radius_m", QueensKissChecker.QUEEN_TARGET_RADIUS_M))
        self.checker.observe()
        self._prev_pot = self._potential()
        self.episode_params = {
            "queen_square": queen_square,
            "king_square": king_square,
            "queen_offset_m": q_off.tolist(),
            "king_offset_m": k_off.tolist(),
            "board_offset_m": b_off.tolist(),
            "friction": friction,
            "mass": mass,
            "latency_frames": latency,
            "king_roll_damping": king_damping,
            "magnet_force_n": magnet_force_n,
            "hinge_tent_deg": hinge_tent_deg,
        }
        return self._build_obs()

    def _jitter_cameras(self) -> None:
        """Random mounting error of the cameras named in the DR (none by default)."""
        m = self.robot.model
        for name, (pos, rot_deg) in self.dr.get("camera_jitter", {}).items():
            rot = math.radians(rot_deg)
            cid = m.camera(name).id
            m.cam_pos[cid] = self._cam_pos0[cid] + self.rng.uniform(-pos, pos, 3)
            turn = self.rng.uniform(-rot, rot, 3)
            angle = float(np.linalg.norm(turn))
            if angle > 0:
                delta, quat = np.zeros(4), np.zeros(4)
                mujoco.mju_axisAngle2Quat(delta, turn / angle, angle)
                mujoco.mju_mulQuat(quat, self._cam_quat0[cid], delta)
                m.cam_quat[cid] = quat

    def _jitter_photo(self) -> None:
        p = self.dr.get("photo")
        if not p or self._fisheye is None:
            return
        for name in self._fisheye.cams:
            gain = self.rng.uniform(1.0 - p["gain"], 1.0 + p["gain"])
            gamma = float(np.exp(self.rng.uniform(*np.log(p["gamma"]))))
            black = self.rng.uniform(0.0, p["black"])
            channel = self.rng.uniform(1.0 - p["channel"], 1.0 + p["channel"], 3)
            self._fisheye.set_photo(name, gain, gamma, black, channel)

    def step(self, action):
        a = np.asarray(action, dtype=float)
        if a.shape != (self.act_dim,) or not np.isfinite(a).all():
            raise ValueError("Expected six finite joint actions")
        a = np.clip(a, -self.max_action, self.max_action)
        prev_cmd = self.cmd
        self.cmd = np.clip(self.cmd + a * self.max_delta, self.low, self.high)

        hit_bystander = False
        stable = True
        for k in range(1 - self.pause_frames, FRAMES_PER_STEP + 1):
            self.checker.frame = self.t * FRAMES_PER_STEP + max(k, 1) - 1
            sub = prev_cmd + (self.cmd - prev_cmd) * (max(k, 0) / FRAMES_PER_STEP)
            expected_time = self.robot.data.time + 1.0 / self.robot.fps
            self.robot.send_action(dict(zip(KEYS, sub.tolist(), strict=True)), on_substep=self.checker.observe)
            hit_bystander = hit_bystander or self.checker.bystander_hit_now
            if not self.physics_stable(expected_time):
                stable = False
                break
            self._history.append(self._joint_degrees())
        self.t += 1

        c = self.checker
        if not stable:
            done = True
            pot = 0.0
        else:
            done = self.t >= (self.horizon if self.stop_step is None else self.stop_step)
            pot = self._potential()

        reward = 3.0 * (pot - self._prev_pot)
        self._prev_pot = pot

        if self.phase1_only:
            checks = c.checks()
            ok_now = stable and c.phase1_done() and checks["bystanders"] and checks["board_penetration"]
        else:
            ok_now = stable and c.success()
        if ok_now and not self._success_awarded:
            reward += 10.0
            self._success_awarded = True
        if ok_now:
            # Sustained hold reward (Lab 12 style): encourages keeping Queen upright & King in box.
            reward += 1.5

        if hit_bystander:
            reward -= 2.0
        if not self._bystander_penalized and (c.max_bystander_shift >= c.BYSTANDER_SHIFT_M or c.bystander_toppled):
            reward -= 5.0
            self._bystander_penalized = True
        if not self._pen_penalized and c.penetration >= c.PENETRATION_M:
            reward -= 5.0
            self._pen_penalized = True
        if not stable:
            reward -= 5.0
        if done and self._success_awarded and not ok_now:
            reward -= 10.0

        reward = float(reward * self.REWARD_SCALE)
        self.ret += reward
        info = {
            "success": ok_now,
            "phase1_success": stable and c.phase1_done(),
            "physics_stable": stable,
            "failed_checks": c.result()["failed_checks"] if stable else "physics_stable",
            "max_lift": max(c.queen_peak_z, c.king_peak_z) - c.surface_z,
            "frame": c.frame,
            "params": self.episode_params,
        }
        return self._build_obs(), reward, done, info

    # ------------------------------------------------------------------ DLS IK for Phase-2 Sim Demo Expert
    def solve_arm_ik(self, target_xyz: np.ndarray, q_seed: np.ndarray | None = None,
                     jaw_axis_xy: np.ndarray | None = None, iters: int = 200,
                     down_weight: float = 0.35, jaw_weight: float = 0.30, tol: float = 1.5e-3) -> np.ndarray:
        """DLS IK: 5 arm joints (robot degrees) placing pinch_site at target_xyz.

        Orientation terms (measured on the V3 model at the queen grasp of the recorded demos): link_6
        local +Y points up (world z 0.97) while the jaws hang below the pinch, and local X is the jaw
        opening axis (left/right jaw geoms differ along it). So "gripper pointing down" means
        R[:, 1] -> +Z world (down_weight), and jaw_axis_xy aligns R[:, 0] with a horizontal direction
        (sign-free, the jaws are symmetric). The result is clipped to the task command range.
        self.ik_error holds the final pinch position error in metres.
        """
        m, d = self.robot.model, self.robot.data
        qpos_bak = d.qpos.copy()
        if q_seed is None:
            q = d.qpos[self._arm_qadr].copy()
        else:
            q = np.asarray(self.robot.to_sim([*np.asarray(q_seed, dtype=float)[:5].tolist(), 0.0])[:5], dtype=float)
        s_lo = np.asarray(self.robot.to_sim(self.low.tolist())[:5], dtype=float)
        s_hi = np.asarray(self.robot.to_sim(self.high.tolist())[:5], dtype=float)
        lo = np.maximum(np.minimum(s_lo, s_hi), self._arm_range[:, 0])
        hi = np.minimum(np.maximum(s_lo, s_hi), self._arm_range[:, 1])
        q = np.clip(q, lo, hi)
        tgt3 = None
        if jaw_axis_xy is not None:
            tgt3 = np.array([float(jaw_axis_xy[0]), float(jaw_axis_xy[1]), 0.0])
            tgt3 /= max(float(np.linalg.norm(tgt3)), 1e-9)
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        up = np.array([0.0, 0.0, 1.0])
        ep = np.zeros(3)
        for _ in range(iters):
            d.qpos[self._arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = np.asarray(target_xyz, dtype=float) - d.site_xpos[self._pinch]
            R = d.xmat[self._link6].reshape(3, 3)
            mujoco.mj_jacSite(m, d, Jp, Jr, self._pinch)
            Jr_arm = Jr[:, self._arm_dadr]
            err_list, J_list = [ep], [Jp[:, self._arm_dadr]]
            e_down = np.cross(R[:, 1], up) if down_weight > 0 else np.zeros(3)
            if down_weight > 0:
                err_list.append(down_weight * e_down)
                J_list.append(down_weight * Jr_arm)
            e_jaw = np.zeros(3)
            if tgt3 is not None:
                t3 = tgt3 if np.dot(R[:, 0], tgt3) >= 0 else -tgt3
                e_jaw = np.cross(R[:, 0], t3)
                err_list.append(jaw_weight * e_jaw)
                J_list.append(jaw_weight * Jr_arm)
            if np.linalg.norm(ep) < tol and np.linalg.norm(e_jaw) < 0.03 and np.linalg.norm(e_down) < 0.05:
                break
            err = np.concatenate(err_list)
            J = np.vstack(J_list)
            dq = J.T @ np.linalg.solve(J @ J.T + 2e-3 * np.eye(len(err)), err)
            step = float(np.abs(dq).max())
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, lo, hi)

        self.ik_error = float(np.linalg.norm(ep))
        deg = np.asarray(self.robot.from_sim([*q.tolist(), 0.0])[:5], dtype=float)
        d.qpos[:] = qpos_bak
        mujoco.mj_forward(m, d)
        return np.clip(deg, self.low[:5], self.high[:5])

    def close(self) -> None:
        if self._fisheye is not None:
            self._fisheye.close()
            self._fisheye = None
