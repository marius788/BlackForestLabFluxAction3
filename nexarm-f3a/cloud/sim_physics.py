"""Contact geometry and optional light board magnetism for the folding board, in millimetres.

Dimensions follow the procedural Staunton surfaces and the NexArm visual STL
meshes. All masses are estimates until replaced with scale measurements.
"""

import math

import mujoco
import numpy as np

G = mujoco.mjtGeom

# Foot radius / height, lower and upper shaft radius / top, collar radius / top.
# Cylinders approximate the taper in two stages. Only the foot touches the board.
PROFILES = {
    "pawn":   (8.8, 3.6, 6.4, 3.9, 17.5, 5.2, 20.6),
    "rook":   (9.6, 4.4, 7.2, 5.6, 24.0, 7.5, 32.5),
    "bishop": (9.8, 4.5, 7.0, 4.6, 21.5, 6.2, 24.8),
    "queen":  (10.8, 5.0, 7.7, 5.3, 26.0, 7.2, 30.0),
    "king":   (11.4, 5.6, 8.2, 5.7, 29.5, 7.6, 33.8),
    "knight": (9.8, 4.5, 7.4, 6.3, 10.0, 6.8, 11.8),
}


def positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def piece_parts(kind, white):
    """Yield name, shape, center, half sizes and approximate solid volume (mm³)."""
    def cylinder(name, radius, lo, hi):
        return name, G.mjGEOM_CYLINDER, (0, 0, (lo + hi) / 2), (radius, (hi - lo) / 2, 0), math.pi * radius**2 * (hi - lo)

    def ellipsoid(name, xyz, radii):
        return name, G.mjGEOM_ELLIPSOID, xyz, radii, 4 * math.pi / 3 * math.prod(radii)

    def box(name, xyz, sizes):
        return name, G.mjGEOM_BOX, xyz, sizes, 8 * math.prod(sizes)

    foot, base, lower, neck, top, collar, rim = PROFILES[kind]
    transition = min(base + 4.5, (base + top) / 2)
    yield cylinder("foot", foot, 0, base)
    yield cylinder("lower", lower, base, transition)
    yield cylinder("body", neck, transition, top)
    yield cylinder("collar", collar, top, rim)
    if kind == "pawn":
        radius = 5.2
        yield "head", G.mjGEOM_SPHERE, (0, 0, 25.6), (radius, 0, 0), 4 * math.pi / 3 * radius**3
    elif kind == "rook":
        yield cylinder("crown", 7.3, rim, 36)
    elif kind == "bishop":
        yield ellipsoid("head", (0, 0, 32), (6.5, 6.5, 8.8))
        yield cylinder("tip", 2.1, 40.8, 44.8)
    elif kind == "queen":
        yield cylinder("neck", 5.5, rim, 35.5)
        yield cylinder("crown", 8.2, 35.5, 45)
        yield ellipsoid("tip", (0, 0, 47.5), (3.0, 3.0, 3.5))
    elif kind == "king":
        yield cylinder("neck", 6.1, rim, 40)
        yield cylinder("crown", 8.4, 40, 50.6)
        yield box("cross", (0, 0, 54.4), (1.1, 1.1, 3.8))
        yield box("bar", (0, 0, 55.6), (3.1, 1.0, 1.05))
    elif kind == "knight":
        direction = -1 if white else 1
        yield ellipsoid("neck", (0, -0.5 * direction, 22), (5.7, 6.6, 12))
        yield ellipsoid("head", (0, direction, 34.5), (4.1, 5.0, 6.7))
        yield ellipsoid("nose", (0, 6.4 * direction, 31), (3.1, 3.6, 3.3))


def configure_piece(body, geom, kind, white, scale, physics):
    parts = list(piece_parts(kind, white))
    # Split total mass by approximate volume, letting MuJoCo derive COM and inertia.
    masses = physics.get("mass_g", {})
    mass = positive(masses.get(body.name, masses.get(kind, 12)), kind + " mass") / 1000
    volume = sum(part[-1] for part in parts)
    for name, shape, center, size, weight in parts:
        part = geom if name == "body" else body.add_geom(
            name=f"{body.name}_{name}", contype=geom.contype, conaffinity=geom.conaffinity,
            friction=geom.friction.copy(),
        )
        part.type = shape
        part.pos = np.asarray(center) * (scale / 1000)
        part.size = np.asarray(size) * (scale / 1000)
        part.mass = mass * weight / volume
        part.group = 3


def configure_housing(spec):
    """Split the gripper housing at the motor boss and the two lower end lips."""
    orig = spec.geom("link_6_gripper_base_collision_0")
    body = spec.body("link_6_gripper_base")
    origin = np.asarray(spec.site("pinch_site").pos)
    # Local bounding boxes measured from link_6_gripper_base.stl relative to pinch_site.
    for i, (x0, x1, y0, y1, z0, z1) in enumerate((
        (-51.89, 51.92, 29.14, 41.25, -15.52, 15.38),
        (-14.82, 14.85, 29.14, 41.25, -26.02, -15.52),
        (-51.89, -40.30, 26.39, 29.14, -15.52, 15.38),
        (40.33, 51.92, 26.41, 29.14, -15.52, 15.38),
    )):
        g = orig if i == 0 else body.add_geom(
            name=f"link_6_gripper_base_collision_{i}", type=G.mjGEOM_BOX,
            group=orig.group, contype=orig.contype, conaffinity=orig.conaffinity,
            rgba=orig.rgba.copy(), friction=orig.friction.copy(), mass=0,
        )
        lo = np.array([x0, y0, z0])
        hi = np.array([x1, y1, z1])
        g.pos = origin + (lo + hi) / 2000
        g.size = (hi - lo) / 2000
        g.quat = [1, 0, 0, 0]


def pad_vertices(side):
    """Convex outline of the distal pad (STL vertices up to y = 10.1 mm)."""
    if side == "left":
        xy = [(-0.77, -7.83), (0.03, -6.51), (0, 10.07), (-16.88, 8.96),
              (-6.27, -7.58), (-4.90, -8.12), (-1.47, -8.12)]
    else:
        xy = [(0.81, -7.83), (0.02, -6.51), (0.03, 10.07), (16.92, 8.96),
              (6.31, -7.58), (4.95, -8.12), (1.52, -8.12)]
    return [[x, y, z] for x, y in xy for z in (-13.47, 13.33)]


class BoardMagnetism:
    """Short-range foot magnetism and optional folding-board hinge-tent slope for chess pieces.

    1. **Foot Magnetism**: Applies a downward normal force at each piece's foot bottom center
       (body origin ``xpos``, below COM) so standing pieces experience pull-down force plus a
       restoring torque against small tilts, decaying rapidly with air gap:

           F(d, theta) = force_n * max(0, cos(theta)) / (1 + max(0, d) / decay_m)^3

       Written directly into the freejoint translational ``data.qfrc_applied`` DOFs (machine-
       precision equivalent to ``mujoco.mj_applyFT`` at ``xpos``, ~3x faster).

    2. **Folding-Board Hinge Tent**: When ``hinge_tent_deg != 0``, applies the equivalent
       downhill gravity component ``m * g * sin(hinge_tent_deg)`` away from the ``d|e`` center
       hinge (board local ``x = 0``) at each resting piece's COM (``xipos``). Active only while
       the piece rests/rolls on the playing area.
    """

    EDGE_MARGIN_M = 0.005
    MIN_LOCAL_Z_M = -0.005
    TENT_MAX_LOCAL_Z_M = 0.022
    HINGE_RAMP_M = 0.004

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        force_n: float,
        decay_m: float = 0.0025,
        max_gap_m: float = 0.015,
        half_xy: tuple[float, float] = (0.149, 0.149),
        hinge_tent_deg: float = 0.0,
    ):
        force_n = float(force_n)
        if not math.isfinite(force_n) or force_n < 0.0:
            raise ValueError(f"magnet force_n must be finite and >= 0, got {force_n}")
        hinge_tent_deg = float(hinge_tent_deg)
        if not math.isfinite(hinge_tent_deg) or abs(hinge_tent_deg) > 10.0:
            raise ValueError(f"hinge_tent_deg must be finite and within +-10 deg, got {hinge_tent_deg}")
        self.force_n = force_n
        self.nominal_force_n = force_n
        self.decay_m = positive(decay_m, "magnet decay_m")
        self.max_gap_m = positive(max_gap_m, "magnet max_gap_m")
        self.half_xy = (positive(half_xy[0], "magnet half_x"), positive(half_xy[1], "magnet half_y"))
        self.hinge_tent_deg = hinge_tent_deg
        self.nominal_hinge_tent_deg = hinge_tent_deg
        self._board_id = int(model.body("chessboard").id)

        piece_ids: list[int] = []
        piece_dofs: list[int] = []
        for bid in range(model.nbody):
            bname = model.body(bid).name or ""
            if bname.startswith(("w_", "b_")) and model.body_jntnum[bid] > 0:
                jid = int(model.body_jntadr[bid])
                if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                    piece_ids.append(bid)
                    piece_dofs.append(int(model.jnt_dofadr[jid]))
        self._piece_ids = tuple(piece_ids)
        self._piece_dofs = tuple(piece_dofs)
        self._piece_pairs = tuple(zip(piece_ids, piece_dofs, strict=True))

    @property
    def active(self) -> bool:
        return self.force_n > 0.0 or abs(self.hinge_tent_deg) > 0.0

    @classmethod
    def from_config(cls, model: mujoco.MjModel, camera_cfg: dict | None) -> "BoardMagnetism | None":
        board_cfg = (camera_cfg or {}).get("board")
        if not isinstance(board_cfg, dict):
            return None
        mag_cfg = board_cfg.get("magnet")
        hinge_tent_deg = float(board_cfg.get("hinge_tent_deg", 0.0))
        if not isinstance(mag_cfg, dict) and hinge_tent_deg == 0.0:
            return None
        try:
            model.body("chessboard")
        except KeyError:
            return None
        mag_cfg = mag_cfg if isinstance(mag_cfg, dict) else {}
        force_n = float(mag_cfg.get("force_n", 0.0))
        decay_m = float(mag_cfg.get("decay_mm", 2.5)) / 1000.0
        max_gap_m = float(mag_cfg.get("max_gap_mm", 15.0)) / 1000.0
        pitch = board_cfg.get("pitch_xy")
        if pitch is not None and len(pitch) == 2:
            half_x = 4.0 * float(pitch[0]) + cls.EDGE_MARGIN_M
            half_y = 4.0 * float(pitch[1]) + cls.EDGE_MARGIN_M
        else:
            sq = float(board_cfg.get("square_size", 0.036))
            half_x = half_y = 4.0 * sq + cls.EDGE_MARGIN_M
        return cls(
            model,
            force_n=force_n,
            decay_m=decay_m,
            max_gap_m=max_gap_m,
            half_xy=(half_x, half_y),
            hinge_tent_deg=hinge_tent_deg,
        )

    def clear(self, data: mujoco.MjData) -> None:
        qfrc = data.qfrc_applied
        for dadr in self._piece_dofs:
            qfrc[dadr : dadr + 6] = 0.0

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Compute and write foot magnetism + hinge-tent slope forces into data.qfrc_applied."""
        qfrc = data.qfrc_applied
        for dadr in self._piece_dofs:
            qfrc[dadr] = 0.0
            qfrc[dadr + 1] = 0.0
            qfrc[dadr + 2] = 0.0
            qfrc[dadr + 3] = 0.0
            qfrc[dadr + 4] = 0.0
            qfrc[dadr + 5] = 0.0
        f0 = self.force_n
        tent_deg = self.hinge_tent_deg
        if f0 <= 0.0 and tent_deg == 0.0:
            return

        bpos = data.xpos[self._board_id]
        bpx, bpy, bpz = float(bpos[0]), float(bpos[1]), float(bpos[2])
        bmat = data.xmat[self._board_id]
        bxx, bxy, bxz = float(bmat[0]), float(bmat[3]), float(bmat[6])
        byx, byy, byz = float(bmat[1]), float(bmat[4]), float(bmat[7])
        bnx, bny, bnz = float(bmat[2]), float(bmat[5]), float(bmat[8])

        hx, hy = self.half_xy
        inv_decay = 1.0 / self.decay_m
        max_gap = self.max_gap_m
        min_z = self.MIN_LOCAL_Z_M
        tent_max_z = self.TENT_MAX_LOCAL_Z_M
        inv_ramp = 1.0 / self.HINGE_RAMP_M
        sin_tent = math.sin(math.radians(tent_deg)) if tent_deg != 0.0 else 0.0
        g_normal = -(float(model.opt.gravity[0]) * bnx + float(model.opt.gravity[1]) * bny + float(model.opt.gravity[2]) * bnz)
        tent_accel = g_normal * sin_tent if (sin_tent != 0.0 and g_normal > 0.0) else 0.0
        upper_z = max_gap if max_gap > tent_max_z else tent_max_z

        xpos = data.xpos
        xipos = data.xipos
        xmat = data.xmat
        body_mass = model.body_mass

        for bid, dadr in self._piece_pairs:
            ppos = xpos[bid]
            px, py, pz = float(ppos[0]), float(ppos[1]), float(ppos[2])
            dx = px - bpx
            dy = py - bpy
            dz = pz - bpz
            lx = bxx * dx + bxy * dy + bxz * dz
            if lx < -hx or lx > hx:
                continue
            ly = byx * dx + byy * dy + byz * dz
            if ly < -hy or ly > hy:
                continue
            lz = bnx * dx + bny * dy + bnz * dz
            if lz < min_z or lz > upper_z:
                continue

            pmat = xmat[bid]
            fx = fy = fz = 0.0
            if f0 > 0.0 and lz <= max_gap:
                cos_th = float(pmat[2]) * bnx + float(pmat[5]) * bny + float(pmat[8]) * bnz
                if cos_th > 0.0:
                    gap = lz if lz > 0.0 else 0.0
                    denom = 1.0 + gap * inv_decay
                    mag = f0 * cos_th / (denom * denom * denom)
                    fx -= mag * bnx
                    fy -= mag * bny
                    fz -= mag * bnz

            if tent_accel != 0.0 and lz <= tent_max_z:
                s = lx * inv_ramp
                if s > 1.0:
                    s = 1.0
                elif s < -1.0:
                    s = -1.0
                if s != 0.0:
                    ft = float(body_mass[bid]) * tent_accel * s
                    ftx = ft * bxx
                    fty = ft * bxy
                    ftz = ft * bxz
                    fx += ftx
                    fy += fty
                    fz += ftz
                    # Torque about body origin (xpos) from force applied at COM (xipos),
                    # projected into body frame (freejoint rotational DOFs).
                    cpos = xipos[bid]
                    rx = float(cpos[0]) - px
                    ry = float(cpos[1]) - py
                    rz = float(cpos[2]) - pz
                    tx = ry * ftz - rz * fty
                    ty = rz * ftx - rx * ftz
                    tz = rx * fty - ry * ftx
                    qfrc[dadr + 3] = float(pmat[0]) * tx + float(pmat[3]) * ty + float(pmat[6]) * tz
                    qfrc[dadr + 4] = float(pmat[1]) * tx + float(pmat[4]) * ty + float(pmat[7]) * tz
                    qfrc[dadr + 5] = float(pmat[2]) * tx + float(pmat[5]) * ty + float(pmat[8]) * tz

            qfrc[dadr] = fx
            qfrc[dadr + 1] = fy
            qfrc[dadr + 2] = fz
