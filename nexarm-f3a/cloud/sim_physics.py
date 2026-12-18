"""Non-magnetic contact geometry for the folding board, in millimetres.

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
