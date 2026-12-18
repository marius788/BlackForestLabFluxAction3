"""A simulated NexArm follower in MuJoCo, as a stand-in robot for cloud/client.py.

Adopted from mariorch22/lerobot-nexarm (cloud/sim.py, Apache-2.0).

It tests the control loop with moving images and real physics. It does not show whether
a model solves the task on the real arm: the images are rendered.

The arm model is not part of this repo. Clone https://github.com/khanhthanhdev/lerobot-nexarm
into nexarm-f3a/third_party/khanhthanhdev-lerobot-nexarm (with
`git lfs pull --include "sim/assets/**"`) and pass its sim/description/mjcf/scene.xml.

Units follow the calibration used for the recordings of 13.11.2026: 0 degrees is Hiwonder's
home pose (upper arm vertical, forearm horizontal), gripper 0 is open and 100 is closed.
All five arm joint signs and zero-pose offsets (SIGN, OFFSET) and gripper jaw travel (JAW_OPEN)
were audited and verified on Episodes 0-5 of V1SchachBauer_clean (including shoulder_pan via 3D
pinch_site alignment on e2/e4 and wrist_roll via wrist horizon rotation). The SO-101 checkpoint
expects other values.
"""

import collections
import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

from lerobot_robot_nexarm.bus import JOINT_NAMES
from lerobot_robot_nexarm.calibration import DEGREES_PER_TICK, JointNormalizer, load_calibration

_CLOUD_DIR = str(Path(__file__).resolve().parent)
if _CLOUD_DIR not in sys.path:
    sys.path.insert(0, _CLOUD_DIR)

KEYS = [f"{name}.pos" for name in JOINT_NAMES]
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "inference.yaml"
DEFAULT_CALIBRATION = Path(__file__).resolve().parent.parent / "calibration" / "follower" / "follower.json"
DEFAULT_CAMERA_CONFIG = Path(__file__).resolve().parent.parent / "config" / "sim_camera.json"
SCHACH_DIR = Path(__file__).resolve().parents[2] / "Schach"
MJCF_DIR = (
    Path(__file__).resolve().parent.parent
    / "third_party"
    / "khanhthanhdev-lerobot-nexarm"
    / "sim"
    / "description"
    / "mjcf"
)
JOINTS = [
    "joint_1_base_to_link_1",
    "joint_2_link_1_to_link_2",
    "joint_3_link_2_to_link_3",
    "joint_4_link_3_to_link_4",
    "joint_5_link_4_to_link_5",
    "right_jaw_slide_joint",
]
JAW_OPEN = 0.0255  # metres of jaw travel when fully open
SIGN = [1, 1, -1, 1, -1]  # our degrees -> direction of the MuJoCo joint (all 5 verified on Ep 0-5)
OFFSET = [-1.1, 0.0, 0.0, 0.0, 3.0]  # our degrees in the CAD home pose (calibrated on Ep 0-5)
START = [0.0, -15.0, -15.0, 45.0, 0.0, 0.0]  # ready pose looking down at the workspace, gripper open
DEFAULT_CAMERA_LATENCY_FRAMES = 2  # USB camera lag behind observation.state (~68-71 ms @ 30 fps)
FILES = "abcdefgh"
HEIGHT, WIDTH = 480, 640


def look_at(position, target) -> list[float]:
    """Camera x and y axes for a camera at `position` looking at `target`, z up."""
    forward = np.subtract(target, position)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right = right / np.linalg.norm(right)
    return [*right, *np.cross(right, forward)]


def resolve_scene_path(scene: Path) -> Path:
    """Sync Schach/ XMLs and asset subdirectories (meshes/, textures/, etc.) into MJCF_DIR."""
    scene = Path(scene)
    if scene.name == "chess_scene.xml" and SCHACH_DIR.is_dir() and MJCF_DIR.is_dir():
        import shutil

        chess_sub = MJCF_DIR / "chess"
        chess_sub.mkdir(parents=True, exist_ok=True)
        for src in sorted(SCHACH_DIR.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(SCHACH_DIR)
            dst = (MJCF_DIR / "chess_scene.xml") if rel == Path("chess_scene.xml") else (chess_sub / rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file() or src.read_bytes() != dst.read_bytes():
                try:
                    shutil.copy2(src, dst)
                except PermissionError:
                    if not dst.is_file():
                        raise
        return MJCF_DIR / "chess_scene.xml"
    return scene


def square_to_world_xyz(square: str, board_cfg: dict | None = None) -> tuple[float, float, float]:
    """Convert algebraic chess square (e.g. 'e4') to world (x, y, z) on the board surface."""
    sq_str = square.strip().lower()
    if len(sq_str) != 2 or sq_str[0] not in FILES or sq_str[1] not in "12345678":
        raise ValueError(f"Invalid chess square: {square!r}")
    f_idx = FILES.index(sq_str[0])
    r_idx = int(sq_str[1]) - 1
    if board_cfg is not None:
        cx, cy = float(board_cfg["center_xy"][0]), float(board_cfg["center_xy"][1])
        sq = float(board_cfg["square_size"])
        z_surf = float(board_cfg["surface_z"])
        if "pitch_xy" in board_cfg:
            pitch_x, pitch_y = board_cfg["pitch_xy"]
            angle = math.radians(board_cfg["yaw_deg"])
            x = (f_idx - 3.5) * pitch_x
            y = (r_idx - 3.5) * pitch_y
            cosine, sine = math.cos(angle), math.sin(angle)
            return cx + x * cosine - y * sine, cy + x * sine + y * cosine, z_surf
        # Real board layout is rotated 180 deg around +Z (White near arm +y_rel, file 'a' at +x_rel)
        return cx + (3.5 - f_idx) * sq, cy + (3.5 - r_idx) * sq, z_surf
    # Default unaligned board.xml pose: center (0, -0.25), sq=0.025, z=0.01
    return (f_idx - 3.5) * 0.025, -0.25 + (r_idx - 3.5) * 0.025, 0.01


def _find_board_quad(scene_rgb: np.ndarray) -> np.ndarray | None:
    """Locate the 4 corners [TL, TR, BR, BL] of the achromatic chessboard region in a scene frame."""
    h, w = scene_rgb.shape[:2]
    hsv = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2HSV)
    # Right of the white lab table (x >= 48% width), board squares & black frame have low saturation (S < 72)
    mask = (hsv[..., 1] < 72).astype(np.uint8) * 255
    mask[:, : int(w * 0.48)] = 0
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 0.08 * h * w:
        return None
    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float32)
    s = hull[:, 0] + hull[:, 1]
    d = hull[:, 0] - hull[:, 1]
    return np.array(
        [hull[np.argmin(s)], hull[np.argmax(d)], hull[np.argmax(s)], hull[np.argmin(d)]],
        dtype=np.float32,
    )


def detect_initial_piece_layout(scene_rgb: np.ndarray) -> dict[str, str]:
    """Automatically detect moved pawns from Frame 0 of a real scene image (no hardcoded episodes).

    Returns a mapping ``{piece_body_name: target_square}`` for any white pawn detected on rank 4
    (e.g. ``{"w_pawn_e2": "e4"}``), or ``{}`` when the board is in standard starting position.
    """
    if scene_rgb is None or scene_rgb.ndim != 3 or scene_rgb.shape[2] != 3:
        return {}
    quad = _find_board_quad(scene_rgb)
    if quad is None:
        return {}
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_left = float(np.linalg.norm(quad[3] - quad[0]))
    h_right = float(np.linalg.norm(quad[2] - quad[1]))
    aspect = (0.5 * (w_top + w_bot)) / max(1.0, 0.5 * (h_left + h_right))
    n_cols = 8 if aspect > 0.88 else 6
    rank_offset = 1 if n_cols == 8 else 3  # 1-based rank at col 0

    sq_px = 40
    w_warp, h_warp = n_cols * sq_px, 8 * sq_px
    dst = np.array([[0.0, 0.0], [w_warp, 0.0], [w_warp, h_warp], [0.0, h_warp]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(scene_rgb, H, (w_warp, h_warp))

    rgb = warped.astype(np.float32)
    gray_w = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
    warm = rgb[..., 0] - rgb[..., 2]
    ivory = (warm > 20.0) & (rgb[..., 0] > 155.0) & (rgb[..., 1] > 135.0)

    def sq_stats(f_idx: int, rank_1based: int) -> tuple[float, float]:
        col = rank_1based - rank_offset
        if col < 0 or col >= n_cols:
            return 0.0, 0.0
        x0 = col * sq_px + 6
        y0 = f_idx * sq_px + 6
        return float(ivory[y0 : y0 + 28, x0 : x0 + 28].mean()), float(gray_w[y0 : y0 + 28, x0 : x0 + 28].std())

    ref_iv = float(np.median([sq_stats(f, r)[0] for f in range(7) for r in (4, 5)]))
    moved: dict[str, str] = {}
    for f_idx, f_ch in enumerate(FILES):
        r3, _ = sq_stats(f_idx, 3)
        r4, r4_std = sq_stats(f_idx, 4)
        r5, _ = sq_stats(f_idx, 5)
        # Isolated 3D ivory pawn on rank 4 with clean empty neighbors on rank 3 and rank 5
        if (r4 - ref_iv > 0.22) and (r4_std > 24.0) and (r5 < 0.12) and (r3 < 0.20):
            moved[f"w_pawn_{f_ch}2"] = f"{f_ch}4"
    return moved


def build_model(scene: Path, appearance: dict | None = None) -> mujoco.MjModel:
    """Load either the chess scene (chessboard + 32 pieces) or the box-stacking scene."""
    return build_spec(scene, appearance).compile()


def build_spec(scene: Path, appearance: dict | None = None) -> mujoco.MjSpec:
    """Prepare the shared simulator scene before compiling its geometry."""
    resolved = resolve_scene_path(scene)
    spec = mujoco.MjSpec.from_file(str(resolved))
    is_chess = spec.body("chessboard") is not None
    if appearance is not None:
        from sim_camera import apply_appearance

        apply_appearance(spec, appearance)
        spec.visual.global_.offwidth = 1600  # room for the supersampled fisheye source render
        spec.visual.global_.offheight = 1200

    if is_chess:
        # Upgrade chess piece geoms with torsional friction & firm contact stiffness for grasping
        for geom in spec.geoms:
            if geom.name and (geom.name.startswith("w_") or geom.name.startswith("b_")) and geom.contype != 0:
                geom.condim = 4
                geom.solref = [0.004, 1.0]
                geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        s_cfg = (appearance or {}).get("scene", {})
        position = s_cfg.get("pos", [0.42, -0.68, 0.52])
        xyaxes = s_cfg.get("xyaxes", look_at(position, [0.0, -0.25, 0.04]))
        spec.worldbody.add_camera(name="scene", pos=position, xyaxes=xyaxes, fovy=46)
        return spec

    for key in list(spec.keys):  # they list the old objects' positions
        spec.delete(key)
    for name in ("cube", "target_zone"):
        body = spec.body(name)
        if body is not None:
            spec.delete(body)
    boxes = {
        "big_box": ([-0.07, -0.25, 0.02], [0.03, 0.03, 0.02], [0.92, 0.9, 0.85, 1]),
        "small_box": ([0.06, -0.25, 0.0125], [0.0125, 0.0125, 0.0125], [0.95, 0.75, 0.1, 1]),
    }
    for name, (position, half_size, colour) in boxes.items():
        body = spec.worldbody.add_body(name=name, pos=position)
        body.add_freejoint(name=f"{name}_joint")
        body.add_geom(
            name=f"{name}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half_size,
            rgba=colour,
            mass=0.02,
            friction=[1.4, 0.01, 0.001],
            condim=4,
            solref=[0.004, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            contype=2,
            conaffinity=3,
        )
    position = [0.45, -0.7, 0.55]  # fixed camera, roughly where the lab's scene camera stands
    spec.worldbody.add_camera(
        name="scene", pos=position, xyaxes=look_at(position, [0.0, -0.15, 0.1]), fovy=50
    )
    return spec


def load_normalizer(
    config_path: Path | None = None,
    calibration_path: Path | None = None,
) -> tuple[JointNormalizer | None, Path | None]:
    """Load the follower's JointNormalizer from config/inference.yaml or follower.json."""
    use_degrees = True
    cal_file = calibration_path
    cfg_file = config_path if config_path is not None else (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)

    if cfg_file is not None and cfg_file.is_file():
        from draccus.cfgparsing import load_config

        with cfg_file.open(encoding="utf-8") as stream:
            raw_cfg = load_config(stream, file=cfg_file)
        robot_cfg = raw_cfg.get("robot", raw_cfg) if isinstance(raw_cfg, dict) else {}
        use_degrees = bool(robot_cfg.get("use_degrees", True))
        if cal_file is None:
            cal_dir = Path(robot_cfg.get("calibration_dir", "calibration/follower"))
            robot_id = str(robot_cfg.get("id", "follower"))
            if not cal_dir.is_absolute():
                for base in (cfg_file.resolve().parent.parent, cfg_file.resolve().parent, Path.cwd()):
                    candidate = base / cal_dir / f"{robot_id}.json"
                    if candidate.is_file():
                        cal_file = candidate
                        break

    if cal_file is None and DEFAULT_CALIBRATION.is_file():
        cal_file = DEFAULT_CALIBRATION

    if cal_file is not None and cal_file.is_file():
        calibration = load_calibration(cal_file, follower=True)
        return JointNormalizer(calibration, use_degrees=use_degrees), cal_file
    return None, None


class MujocoRobot:
    """Same interface as the follower: degrees and gripper value in, images and state out."""

    def __init__(
        self,
        scene: Path | mujoco.MjModel,
        video: Path | None = None,
        fps: float = 30.0,
        config_path: Path | None = None,
        calibration_path: Path | None = None,
        camera_config: dict | Path | None = None,
        raw_render: bool = False,
        camera_latency_frames: int = 0,
    ):
        """camera_config: dict or path of config/sim_camera.json (default: that file if it
        exists). It switches on the real-camera look (cloud/sim_camera.py). Pass
        camera_config=False for the plain MuJoCo render.
        camera_latency_frames: integer USB camera lag behind joint state (0 = no delay;
        DEFAULT_CAMERA_LATENCY_FRAMES = 2 matches measured ~68-71 ms lag @ 30 fps)."""
        if camera_latency_frames < 0:
            raise ValueError(f"camera_latency_frames must be >= 0, got {camera_latency_frames}")
        if camera_config is None and Path(DEFAULT_CAMERA_CONFIG).is_file():
            camera_config = DEFAULT_CAMERA_CONFIG
        if camera_config is not None and camera_config is not False and not isinstance(camera_config, dict):
            from sim_camera import load_config

            camera_config = load_config(Path(camera_config))
        self.camera_cfg = camera_config if isinstance(camera_config, dict) else None
        self.raw_render = raw_render
        self.camera_latency_frames = int(camera_latency_frames)
        self._frame_buffers: dict[str, collections.deque[np.ndarray]] = {}
        self.model = scene if isinstance(scene, mujoco.MjModel) else build_model(scene, self.camera_cfg)
        self.data = mujoco.MjData(self.model)
        self.video, self.fps = video, fps
        # Preserve the 30 Hz observation clock when refining the contact solver.
        # Keep the same settling duration across resolutions.
        base_step = self.model.opt.timestep
        base_steps = max(1, round(1 / fps / base_step))
        self.steps = base_steps
        physics = (self.camera_cfg or {}).get("physics", {})
        if "servo_kv_scale" in physics:
            scale = np.asarray(physics["servo_kv_scale"], dtype=float)
            if scale.shape != (self.model.nu,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("servo_kv_scale needs one finite positive value per actuator")
            # Position actuator bias = -kp * position - kv * velocity.
            self.model.actuator_biasprm[:, 2] *= scale
        max_ms = physics.get("max_step_ms")
        if max_ms is not None:
            if not math.isfinite(max_ms) or max_ms <= 0:
                raise ValueError("max_step_ms must be finite and positive")
            self.steps = max(self.steps, math.ceil(1000 / (fps * max_ms)))
        self.settle_steps = round(500 * self.steps / base_steps)
        self.model.opt.timestep = (1.0 / fps) / self.steps
        self.qpos = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self.limits = self.model.actuator_ctrlrange.copy()  # actuators are in joint order
        self.normalizer, self.calibration_path = load_normalizer(config_path, calibration_path)
        from sim_physics import BoardMagnetism

        self.magnet = BoardMagnetism.from_config(self.model, self.camera_cfg)
        self.renderer = None
        self.frames = []

    def step_physics(self, nstep: int = 1) -> None:
        """Advance MuJoCo by ``nstep`` substeps, applying board magnetism / hinge tent when active."""
        if self.magnet is None or not self.magnet.active:
            if self.magnet is not None:
                self.magnet.clear(self.data)
            mujoco.mj_step(self.model, self.data, nstep)
            return
        for _ in range(nstep):
            mujoco.mj_step1(self.model, self.data)
            self.magnet.apply(self.model, self.data)
            mujoco.mj_step2(self.model, self.data)

    def to_sim(self, values: list[float]) -> np.ndarray:
        """Model units -> radians and jaw travel, clipped to both follower calibration and MuJoCo limits."""
        if self.normalizer is not None:
            targets = []
            for name, v, s, o in zip(JOINT_NAMES[:5], values[:5], SIGN, OFFSET, strict=True):
                c = self.normalizer.calibration[name]
                raw = self.normalizer.unnormalize(name, float(v))
                physical_deg = (raw - c.homing_offset) * DEGREES_PER_TICK
                targets.append(math.radians(s * (physical_deg - o)))
            cg = self.normalizer.calibration["gripper"]
            raw_g = self.normalizer.unnormalize("gripper", float(values[5]))
            closed_ratio = (raw_g - cg.range_min) / (cg.range_max - cg.range_min)
            targets.append((1.0 - closed_ratio) * JAW_OPEN)
            return np.clip(targets, self.limits[:, 0], self.limits[:, 1])

        targets = [math.radians(s * (v - o)) for v, s, o in zip(values[:5], SIGN, OFFSET, strict=True)]
        targets.append((1 - values[5] / 100) * JAW_OPEN)
        return np.clip(targets, self.limits[:, 0], self.limits[:, 1])

    def from_sim(self, positions) -> list[float]:
        """Radians and jaw travel -> model units (via follower JointNormalizer when available)."""
        if self.normalizer is not None:
            values = []
            for name, p, s, o in zip(JOINT_NAMES[:5], positions[:5], SIGN, OFFSET, strict=True):
                c = self.normalizer.calibration[name]
                physical_deg = s * math.degrees(float(p)) + o
                raw = c.homing_offset + physical_deg / DEGREES_PER_TICK
                values.append(self.normalizer.normalize(name, raw))
            cg = self.normalizer.calibration["gripper"]
            closed_ratio = 1.0 - float(positions[5]) / JAW_OPEN
            raw_g = cg.range_min + closed_ratio * (cg.range_max - cg.range_min)
            values.append(self.normalizer.normalize("gripper", raw_g))
            return values

        values = [s * math.degrees(p) + o for p, s, o in zip(positions[:5], SIGN, OFFSET, strict=True)]
        return [*values, (1 - float(positions[5]) / JAW_OPEN) * 100]

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self._frame_buffers.clear()
        start = self.to_sim(START)
        self.data.qpos[self.qpos] = start
        self.data.qpos[self.model.joint("left_jaw_slide_joint").qposadr[0]] = start[5]
        self.data.ctrl[:] = start
        self.step_physics(self.settle_steps)

    def set_initial_pose(self, state: list[float]) -> None:
        """Initialize arm joints and actuator setpoints to Frame 0 state without disturbing pieces."""
        self._frame_buffers.clear()
        target = self.to_sim([float(v) for v in state])
        self.data.qpos[self.qpos] = target
        self.data.qpos[self.model.joint("left_jaw_slide_joint").qposadr[0]] = target[5]
        self.data.ctrl[:] = target
        for jname in (*JOINTS, "left_jaw_slide_joint"):
            dof = self.model.joint(jname).dofadr[0]
            self.data.qvel[dof] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def apply_piece_layout(self, layout: dict[str, str]) -> int:
        """Move chess piece freejoints according to ``{piece_name: target_square}`` before Frame 0."""
        board_cfg = (self.camera_cfg or {}).get("board") if (self.camera_cfg or {}).get("real_board_layout", True) else None
        moved = 0
        for piece_name, square in layout.items():
            jname = f"{piece_name}_joint"
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                continue
            qadr = int(self.model.jnt_qposadr[jid])
            dadr = int(self.model.jnt_dofadr[jid])
            x, y, z = square_to_world_xyz(square, board_cfg)
            self.data.qpos[qadr : qadr + 3] = [x, y, z]
            self.data.qpos[qadr + 3 : qadr + 7] = self.model.qpos0[qadr + 3 : qadr + 7]
            self.data.qvel[dadr : dadr + 6] = 0.0
            moved += 1
        if moved:
            mujoco.mj_forward(self.model, self.data)
        return moved

    def initialize_pieces_from_frame(self, scene_rgb: np.ndarray) -> dict[str, str]:
        """Detect initial moved pawns from real Frame 0 and update piece freejoints before rendering."""
        # Single-move V2 recordings reset the board. The V1 ivory detector
        # misreads warm, unoccupied squares as advanced pawns in this setup.
        if (self.camera_cfg or {}).get("board", {}).get("initial_layout") == "standard":
            return {}
        layout = detect_initial_piece_layout(scene_rgb)
        if layout:
            self.apply_piece_layout(layout)
        return layout

    def connect(self):
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.cameras, self.source_renderer = {}, None
        self.camera_lighting = {}
        if self.camera_cfg is not None:
            from sim_camera import CameraModel
            from sim_lighting import CameraLighting

            for i, cam in enumerate(("scene", "wrist")):
                self.cameras[cam] = CameraModel(self.camera_cfg[cam], seed=i)
                if lighting := self.camera_cfg[cam].get("view_lighting"):
                    self.camera_lighting[cam] = CameraLighting(self.model, lighting)
            first = next(iter(self.cameras.values()))
            self.source_renderer = mujoco.Renderer(self.model, first.src_h, first.src_w)
        self.reset()

    def disconnect(self):
        if self.renderer is not None:
            self.renderer.close()
        if getattr(self, "source_renderer", None) is not None:
            self.source_renderer.close()
        if self.video is not None and self.frames:
            self.video.parent.mkdir(parents=True, exist_ok=True)
            height, width = self.frames[0].shape[:2]
            writer = cv2.VideoWriter(
                str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
            )
            for frame in self.frames:
                writer.write(frame[..., ::-1])  # OpenCV wants BGR
            writer.release()
            print(f"Video: {self.video} ({len(self.frames)} frames)")

    def render_source(self, camera: str) -> np.ndarray:
        """Wide high-resolution pinhole render that the camera model turns into a fisheye frame."""
        cam = self.cameras[camera]
        cam_id = self.model.camera(camera).id
        self.model.cam_fovy[cam_id] = cam.src_fovy
        self.source_renderer.update_scene(self.data, camera=camera)
        if camera in self.camera_lighting:
            self.camera_lighting[camera].apply(self.source_renderer.scene)
        return self.source_renderer.render().copy()

    def render(self, camera: str) -> np.ndarray:
        if camera in getattr(self, "cameras", {}):
            source = self.render_source(camera)
            return source if self.raw_render else self.cameras[camera](source)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def render_delayed(self, camera: str) -> np.ndarray:
        """Render camera frame with configured ``camera_latency_frames`` FIFO delay (exact frame count).

        When the ISP CameraModel is active (not ``raw_render``), the FIFO buffers the pre-ISP
        source render and applies ``self.cameras[camera](...)`` on pop so frames 0..delay at a
        stationary episode start each receive independent deterministic sensor noise.
        """
        delay = self.camera_latency_frames
        if delay <= 0:
            return self.render(camera)
        use_isp = (not self.raw_render) and (camera in getattr(self, "cameras", {}))
        raw = self.render_source(camera) if use_isp else self.render(camera)
        buf = self._frame_buffers.get(camera)
        if buf is None:
            # Pre-fill with Frame 0 copies so output[i] corresponds to sim state at max(0, i - delay)
            buf = collections.deque([raw] * delay, maxlen=delay + 1)
            self._frame_buffers[camera] = buf
        buf.append(raw)
        delayed = buf.popleft()
        return self.cameras[camera](delayed) if use_isp else delayed

    def get_observation(self) -> dict:
        state = self.from_sim(self.data.qpos[self.qpos])
        scene = self.render_delayed("scene")
        wrist = self.render_delayed("wrist")
        if self.video is not None:
            self.frames.append(np.hstack([scene, wrist]))
        return {**dict(zip(KEYS, state, strict=True)), "scene": scene, "wrist": wrist}

    def send_action(self, action: dict, *, on_substep=None) -> dict:
        targets = self.to_sim([float(action[key]) for key in KEYS])
        start_ctrl = self.data.ctrl.copy()
        for step in range(1, self.steps + 1):
            alpha = step / self.steps
            self.data.ctrl[:] = start_ctrl + (targets - start_ctrl) * alpha
            self.step_physics(1)
            if on_substep is not None:
                on_substep()
        return dict(zip(KEYS, self.from_sim(targets), strict=True))  # really commanded, after clipping


def replay_episode(
    robot: MujocoRobot,
    states: np.ndarray,
    actions: np.ndarray | None = None,
    *,
    real_scene_frame0: np.ndarray | None = None,
    drive_mode: str = "state",
    render_cameras: bool = True,
) -> dict:
    """Replay a recorded episode with active MuJoCo contact physics and exact frame-count parity.

    - ``drive_mode="state"`` (recommended default): drives MuJoCo position actuators with recorded
      ``observation.state`` while keeping full contact physics active (never qpos teleportation).
    - ``drive_mode="action"``: drives actuators with recorded ``action``.
    - Output ``action`` always preserves the real recorded action; ``observation.state`` is the
      sim-measured joint state; ``scene``/``wrist`` respect ``robot.camera_latency_frames``.
    """
    states_arr = np.asarray(states, dtype=np.float32)
    if drive_mode == "action":
        if actions is None:
            raise ValueError("actions must be provided when drive_mode='action'")
        commands = np.asarray(actions, dtype=np.float32)
    elif drive_mode == "state":
        commands = states_arr
    else:
        raise ValueError(f"Unknown drive_mode: {drive_mode!r} (expected 'state' or 'action')")

    n_frames = len(states_arr)
    robot.reset()
    detected_layout: dict[str, str] = {}
    if real_scene_frame0 is not None:
        detected_layout = robot.initialize_pieces_from_frame(real_scene_frame0)
    if n_frames > 0:
        robot.set_initial_pose(states_arr[0].tolist())

    sim_states = np.zeros((n_frames, len(KEYS)), dtype=np.float32)
    scene_frames: list[np.ndarray] = []
    wrist_frames: list[np.ndarray] = []

    for i in range(n_frames):
        sim_states[i] = robot.from_sim(robot.data.qpos[robot.qpos])
        if render_cameras:
            scene_frames.append(robot.render_delayed("scene"))
            wrist_frames.append(robot.render_delayed("wrist"))
        robot.send_action(dict(zip(KEYS, commands[i].tolist(), strict=True)))

    return {
        "observation.state": sim_states,
        "action": np.asarray(actions, dtype=np.float32) if actions is not None else commands.copy(),
        "scene": scene_frames,
        "wrist": wrist_frames,
        "detected_layout": detected_layout,
    }
