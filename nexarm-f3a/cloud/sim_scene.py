"""Scene geometry, Staunton chess pieces, chessboard layout, real-lab environment, and camera placement for MuJoCo.

Static background texture provenance (§5E, §9):
    `_LAB_BACKDROP_JPEG_B64` encodes a 384x288 static lab wall/shelves/surround texture computed
    exclusively from the temporal median of real `scene` frames in Episodes 0-5 of
    `V1SchachBauer_clean` (moving arm masked out via `segment_arm_scene` + Telea inpainting,
    chessboard region blanked to neutral lab off-white). It is mapped onto a static 3D backdrop
    plane (`lab_wall_backdrop`, `contype=0, conaffinity=0`) behind the open left side of the
    cardboard workcell so no per-frame real pixels are ever copied into simulation output.
"""

from __future__ import annotations

import base64
import math
from typing import Any

import cv2
import numpy as np

FILES = "abcdefgh"
PIECE_KINDS = ("pawn", "rook", "knight", "bishop", "queen", "king")
PAWN_HEAD_Z_MM, PAWN_HEAD_RADIUS_MM = 25.6, 5.2

# 256x192 static lab wall/shelves backdrop texture (JPEG, Episodes 0-5 temporal median, arm & board masked out)
_LAB_BACKDROP_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBAUEBAYFBQUGBgYHCQ4JCQgICRINDQoOFRIWFhUSFBQXGiEcFxgfGRQUHScdHyIjJSUlFhwpLCgkKyEkJST/"
    "2wBDAQYGBgkICREJCREkGBQYJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCT/wAARCADAAQADASIAAhEBAxEB/8QA"
    "HwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkK"
    "FhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC"
    "AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOE"
    "hYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDpJ9Nt7+H7"
    "XpbiRD1jHb8+n0rFmjZWK4IYcEHtUHhxNQkv/wDQJWjQH53IypHoR3rtr3S4NQAZ/lmA4dR/nNeJUpdj2qda3xHKx3M0CBFc7R/CeRViPVVIAlQqR3HIpt/p"
    "89lJtmX5T91h0NUXWsGjqUr7G0JI5lyjBh7VG4zH6lD+lYnzK2VJB9RU8WpzRE78SDGOeDUlE0y7XqtcryG9ae1/DKMNlG96HxJDlSDj0piOU1CLybpvTOa0"
    "on8yBX9qh1uH7sg78UmmPvtyvpVAWBxMPfio4z5eoxt/ep7nG1vQ1HdfJLG47GqAh1ZNmpE9mH9Mf0rDnGGP1rodcXFxDJ2YD/P61gXQxI31poRV9aqD/j4N"
    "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"
)

_LAB_BACKDROP_POS = [0.17862, 0.02315, -0.27553]
_LAB_BACKDROP_QUAT = [0.691306, 0.323135, 0.033785, -0.645398]
_LAB_BACKDROP_SIZE = [1.15, 0.90, 0.002]


# ---------------------------------------------------------------------------
# Procedural textures (cardboard, white lab tabletop, chessboard micro-grain)
# ---------------------------------------------------------------------------


def _make_cardboard_rgb(h: int = 512, w: int = 512) -> bytes:
    """Procedural corrugated cardboard texture with realistic kraft fibers, flutes, and creases."""
    rng = np.random.default_rng(42)
    base = np.array([158.0, 114.0, 78.0], np.float32)
    low = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 28.0)[..., None] * 55.0
    mid = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 4.5)[..., None] * 14.0
    rib = np.sin(np.linspace(0, 140 * math.pi, w, dtype=np.float32))[None, :, None] * 2.4
    # Fine kraft-paper fiber micro-grain for natural high-frequency sharpness
    fine = rng.standard_normal((h, w, 3)).astype(np.float32) * 9.5
    grain = cv2.GaussianBlur(rng.standard_normal((h, w, 3)).astype(np.float32), (0, 0), 1.0) * 6.5
    # Subtle dark fiber flecks
    flecks = (rng.random((h, w, 1)) < 0.022).astype(np.float32) * (-28.0)
    img = base + low + mid + rib + fine + grain + flecks
    # Crisp shipping-carton fold creases
    img[h // 2 - 2 : h // 2 + 2, :] *= 0.65
    img[:, w // 3 - 1 : w // 3 + 1] *= 0.76
    return np.clip(img, 18, 240).astype(np.uint8).tobytes()


def _make_table_rgb(h: int = 256, w: int = 256) -> bytes:
    """Procedural off-white lab tabletop texture with subtle matte laminate grain."""
    rng = np.random.default_rng(101)
    base = np.array([234.0, 229.0, 220.0], np.float32)
    low = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 20.0)[..., None] * 9.0
    fine = rng.standard_normal((h, w, 3)).astype(np.float32) * 2.8
    img = base + low + fine
    return np.clip(img, 180, 250).astype(np.uint8).tobytes()


def _make_board_micro_rgb(h: int = 256, w: int = 256, seed: int = 7) -> bytes:
    """Neutral white-centered fine matte-metal/vinyl micro-texture for chessboard squares.

    Centered near 246/255 so MuJoCo's `texture * material.rgba` preserves A4 material colors
    while adding realistic surface micro-texture.
    """
    rng = np.random.default_rng(seed)
    low = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 12.0)[..., None] * 6.5
    fine = rng.standard_normal((h, w, 1)).astype(np.float32) * 7.5
    img = 244.0 + low + fine
    img = np.repeat(img, 3, axis=2)
    return np.clip(img, 200, 255).astype(np.uint8).tobytes()


def _decode_lab_backdrop_rgb() -> tuple[int, int, bytes] | None:
    """Decode the embedded static Ep 0-5 median lab wall/shelves backdrop texture."""
    if not _LAB_BACKDROP_JPEG_B64 or _LAB_BACKDROP_JPEG_B64.startswith("__"):
        return None
    raw = base64.b64decode(_LAB_BACKDROP_JPEG_B64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return w, h, rgb.tobytes()


# ---------------------------------------------------------------------------
# Procedural Staunton chess piece meshes (MjSpec)
# ---------------------------------------------------------------------------


def _revolve_profile(profile: list[tuple[float, float]], n_seg: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Revolve a list of (radius, z) pairs around +Z into a closed watertight triangle mesh."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    verts: list[list[float]] = []
    rings: list[list[int]] = []
    for r, z in profile:
        if r <= 1e-7:
            rings.append([len(verts)])
            verts.append([0.0, 0.0, float(z)])
        else:
            ring = []
            for ca, sa in zip(cos_a, sin_a, strict=True):
                ring.append(len(verts))
                verts.append([float(r * ca), float(r * sa), float(z)])
            rings.append(ring)

    faces: list[list[int]] = []
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        if len(r0) == 1 and len(r1) == n_seg:
            p = r0[0]
            for i in range(n_seg):
                faces.append([p, r1[(i + 1) % n_seg], r1[i]])
        elif len(r0) == n_seg and len(r1) == 1:
            p = r1[0]
            for i in range(n_seg):
                faces.append([r0[i], r0[(i + 1) % n_seg], p])
        elif len(r0) == n_seg and len(r1) == n_seg:
            for i in range(n_seg):
                j = (i + 1) % n_seg
                faces.append([r0[i], r0[j], r1[j]])
                faces.append([r0[i], r1[j], r1[i]])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _append_box(vs: list[np.ndarray], fs: list[np.ndarray], center: tuple[float, float, float], half: tuple[float, float, float], yaw: float = 0.0) -> None:
    cx, cy, cz = center
    hx, hy, hz = half
    base = sum(len(v) for v in vs)
    local = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    if abs(yaw) > 1e-6:
        ca, sa = math.cos(yaw), math.sin(yaw)
        rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        local = local @ rot.T
    v = local + np.array([cx, cy, cz], dtype=np.float32)
    f = (
        np.array(
            [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
            ],
            dtype=np.int32,
        )
        + base
    )
    vs.append(v)
    fs.append(f)


def _append_sphere(vs: list[np.ndarray], fs: list[np.ndarray], center: tuple[float, float, float], radius: float, n_lat: int = 6, n_lon: int = 12) -> None:
    cx, cy, cz = center
    prof = [(0.0, cz - radius)]
    for i in range(1, n_lat):
        phi = -0.5 * math.pi + math.pi * i / n_lat
        prof.append((radius * math.cos(phi), cz + radius * math.sin(phi)))
    prof.append((0.0, cz + radius))
    v, f = _revolve_profile(prof, n_seg=n_lon)
    v[:, 0] += cx
    v[:, 1] += cy
    base = sum(len(vv) for vv in vs)
    vs.append(v)
    fs.append(f + base)


def _staunton_mesh_data(kind: str, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (verts [N,3] float32, faces [M,3] int32) in metres for a Staunton chess piece."""
    s = 1e-3 * float(scale)
    if kind == "pawn":
        p_mm = [
            (0.0, 0.0), (8.8, 0.0), (8.9, 1.4), (8.5, 2.4), (7.4, 3.6), (7.7, 4.5),
            (7.0, 5.4), (5.5, 7.2), (4.3, 10.5), (3.7, 14.5), (3.4, 17.5),
            (4.8, 18.4), (5.4, 19.2), (4.6, 20.0), (3.4, 20.8),
        ]
        z_c, r_h = PAWN_HEAD_Z_MM, PAWN_HEAD_RADIUS_MM
        for i in range(1, 11):
            phi = -0.38 * math.pi + (0.88 * math.pi) * i / 10.0
            p_mm.append((r_h * math.cos(phi), z_c + r_h * math.sin(phi)))
        p_mm.append((0.0, z_c + r_h))
        return _revolve_profile([(r * s, z * s) for r, z in p_mm], n_seg=28)

    if kind == "rook":
        p_mm = [
            (0.0, 0.0), (9.6, 0.0), (9.7, 1.8), (9.2, 3.0), (8.0, 4.4), (8.3, 5.4),
            (7.4, 6.5), (6.4, 9.0), (5.6, 15.0), (5.3, 22.0), (5.8, 24.0),
            (7.2, 25.5), (7.5, 27.0), (7.5, 32.5), (5.4, 32.5), (5.4, 30.5), (0.0, 30.5),
        ]
        v0, f0 = _revolve_profile([(r * s, z * s) for r, z in p_mm], n_seg=32)
        vs, fs = [v0], [f0]
        r_mid = 6.45 * s
        for k in range(6):
            ang = k * (2.0 * math.pi / 6.0)
            _append_box(vs, fs, (r_mid * math.cos(ang), r_mid * math.sin(ang), 34.2 * s), (1.05 * s, 1.9 * s, 1.8 * s), yaw=ang)
        return np.vstack(vs), np.vstack(fs)

    if kind == "bishop":
        p_mm = [
            (0.0, 0.0), (9.8, 0.0), (9.9, 1.8), (9.3, 3.0), (8.1, 4.5), (8.4, 5.6),
            (7.5, 6.8), (5.9, 9.5), (4.7, 15.0), (4.1, 21.5), (5.9, 22.8), (6.4, 23.8),
            (5.5, 24.8), (4.4, 26.0), (5.9, 28.5), (6.5, 31.5), (6.2, 34.5), (5.0, 37.5),
            (3.1, 39.8), (1.6, 41.2), (2.3, 42.3), (2.4, 43.3), (1.8, 44.3), (0.0, 44.8),
        ]
        return _revolve_profile([(r * s, z * s) for r, z in p_mm], n_seg=28)

    if kind == "queen":
        p_mm = [
            (0.0, 0.0), (10.8, 0.0), (10.9, 2.0), (10.2, 3.4), (8.9, 5.0), (9.2, 6.2),
            (8.2, 7.6), (6.6, 11.0), (5.2, 18.0), (4.6, 26.0), (6.8, 27.6), (7.4, 28.8),
            (6.4, 30.0), (5.2, 31.5), (6.2, 35.5), (7.6, 40.0), (8.2, 43.5), (7.2, 44.2),
            (5.5, 45.2), (3.5, 46.5), (2.2, 47.4), (2.9, 48.8), (2.6, 50.2), (0.0, 51.0),
        ]
        v0, f0 = _revolve_profile([(r * s, z * s) for r, z in p_mm], n_seg=32)
        vs, fs = [v0], [f0]
        for k in range(8):
            ang = k * (2.0 * math.pi / 8.0)
            _append_sphere(vs, fs, (7.7 * s * math.cos(ang), 7.7 * s * math.sin(ang), 44.3 * s), 1.35 * s, n_lat=5, n_lon=10)
        return np.vstack(vs), np.vstack(fs)

    if kind == "king":
        p_mm = [
            (0.0, 0.0), (11.4, 0.0), (11.5, 2.2), (10.8, 3.8), (9.4, 5.6), (9.8, 6.8),
            (8.6, 8.2), (6.9, 12.0), (5.5, 20.0), (4.9, 29.5), (7.2, 31.2), (7.8, 32.5),
            (6.7, 33.8), (5.6, 35.5), (6.8, 40.0), (8.4, 45.5), (8.8, 48.2), (7.6, 49.4),
            (5.2, 50.6), (2.4, 51.2), (0.0, 51.4),
        ]
        v0, f0 = _revolve_profile([(r * s, z * s) for r, z in p_mm], n_seg=32)
        vs, fs = [v0], [f0]
        _append_box(vs, fs, (0.0, 0.0, 54.7 * s), (1.1 * s, 1.1 * s, 3.5 * s))
        _append_box(vs, fs, (0.0, 0.0, 55.6 * s), (3.1 * s, 1.0 * s, 1.05 * s))
        return np.vstack(vs), np.vstack(fs)

    # Knight: revolved Staunton pedestal + sculpted lofted horse head/neck/ears/mane
    base_mm = [
        (0.0, 0.0), (9.8, 0.0), (9.9, 1.8), (9.3, 3.0), (8.1, 4.5), (8.4, 5.6),
        (7.5, 6.8), (6.2, 9.2), (6.8, 10.6), (5.8, 11.8), (0.0, 11.8),
    ]
    v0, f0 = _revolve_profile([(r * s, z * s) for r, z in base_mm], n_seg=28)
    sections_mm = [
        (0.0, 11.2, 5.5, 5.8, 0.0), (0.4, 15.0, 5.0, 6.2, -5.0), (0.8, 19.5, 4.5, 6.4, -10.0),
        (0.5, 24.5, 4.1, 6.0, -5.0), (-0.4, 29.5, 3.8, 5.4, 10.0), (-0.8, 34.0, 3.4, 4.6, 25.0),
        (1.0, 36.8, 3.0, 3.8, 45.0), (4.2, 34.2, 2.5, 3.2, 72.0), (7.2, 30.8, 2.0, 2.5, 85.0),
        (8.6, 29.0, 1.4, 1.7, 90.0),
    ]
    n_seg = 18
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    verts_h: list[list[float]] = [[0.0, 0.0, 11.2 * s]]
    rings: list[list[int]] = []
    for yc, zc, rx, ry, tilt in sections_mm:
        rad = math.radians(tilt)
        ct, st = math.cos(rad), math.sin(rad)
        ring = []
        for a in angles:
            lx = rx * math.cos(a)
            ly = ry * math.sin(a)
            ring.append(len(verts_h))
            verts_h.append([lx * s, (yc + ly * ct) * s, (zc + ly * st) * s])
        rings.append(ring)
    p_tip = len(verts_h)
    verts_h.append([0.0, 9.2 * s, 28.4 * s])
    faces_h: list[list[int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces_h.append([0, rings[0][j], rings[0][i]])
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            faces_h.append([r0[i], r0[j], r1[j]])
            faces_h.append([r0[i], r1[j], r1[i]])
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces_h.append([rings[-1][i], rings[-1][j], p_tip])

    base_idx = len(v0)
    vs = [v0, np.asarray(verts_h, dtype=np.float32)]
    fs = [f0, np.asarray(faces_h, dtype=np.int32) + base_idx]
    for sx in (-1.7 * s, 1.7 * s):
        _append_box(vs, fs, (sx, -0.5 * s, 39.0 * s), (0.85 * s, 1.1 * s, 2.2 * s))
    for my, mz in ((-5.4, 17.0), (-5.6, 22.5), (-5.2, 28.0), (-4.0, 33.5)):
        _append_box(vs, fs, (0.0, my * s, mz * s), (1.1 * s, 1.5 * s, 2.8 * s))
    return np.vstack(vs), np.vstack(fs)


def _register_staunton_meshes(spec, scale: float = 1.0) -> None:
    """Register procedural Staunton visual meshes on `spec` (no external .obj path dependency)."""
    for kind in PIECE_KINDS:
        mname = f"staunton_{kind}"
        if spec.mesh(mname) is not None:
            continue
        verts, faces = _staunton_mesh_data(kind, scale=scale)
        spec.add_mesh(
            name=mname,
            uservert=verts.ravel().astype(np.float32),
            userface=faces.ravel().astype(np.int32),
        )


def _piece_kind_from_body(bname: str) -> str:
    for kind in PIECE_KINDS:
        if f"_{kind}_" in bname:
            return kind
    return "pawn"


# ---------------------------------------------------------------------------
# Chessboard alignment & Staunton piece upgrade
# ---------------------------------------------------------------------------


def _chess_contacts(spec, physics):
    """Approximate the tapered NexArm pads in the jaw frame, with a firm support surface."""
    import mujoco

    slab = spec.geom("chessboard_slab")
    if "board_friction" in physics:
        from sim_physics import positive
        slab.friction[0] = positive(physics["board_friction"], "board_friction")
    if physics.get("cad_housing"):
        from sim_physics import configure_housing
        configure_housing(spec)
    slab.priority = 1
    slab.solref = [0.004, 1.0]
    slab.solimp = [0.995, 0.999, 0.0005, 0.5, 2.0]
    # Cross-section of the pad measured from the visual mesh relative to pinch_site (mm).
    for side, sign in (("left", -1), ("right", 1)):
        geom = spec.geom(f"link_6_{side}_jaw_collision_0")
        profile = [(0, -7.8), (5.4, -8.1), (17, 10), (0, 10)]
        verts = [[sign * x, y, z] for x, y in profile for z in (-13.4, 13.4)]
        if physics.get("cad_pads"):
            from sim_physics import pad_vertices
            verts = pad_vertices(side)
        name = f"chess_{side}_pad"
        spec.add_mesh(name=name, uservert=(np.array(verts, dtype=np.float32) * 0.001).ravel())
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = name
        geom.pos = spec.site("pinch_site").pos.copy()
        geom.quat = [1, 0, 0, 0]


def _align_real_chessboard(spec, board_cfg: dict, physics: dict) -> None:
    """Place, orient (White near arm, 180 deg rotated) and scale the chessboard & 32 Staunton pieces
    to match the physical folding chess set."""
    import mujoco

    board = spec.body("chessboard")
    if board is None:
        return
    cx, cy = board_cfg["center_xy"]
    z_surf = float(board_cfg["surface_z"])
    sq = float(board_cfg["square_size"])
    half = 4.0 * sq
    frame_w = 0.014
    slab_h = max(0.006, z_surf * 0.5)

    board.pos = [cx, cy, 0.0]
    board.quat = [0.0, 0.0, 0.0, 1.0]  # 180 deg about +Z: rank 1 near arm (+y_rel), file 'a' at +x_rel

    slab = spec.geom("chessboard_slab")
    if slab is not None:
        slab.pos = [0.0, 0.0, z_surf - slab_h]
        slab.size = [half + frame_w * 0.8, half + frame_w * 0.8, slab_h]

    frame_specs = {
        "chessboard_frame_north": ([0.0, half + frame_w * 0.5, z_surf - 0.003], [half + frame_w, frame_w * 0.5, 0.005]),
        "chessboard_frame_south": ([0.0, -(half + frame_w * 0.5), z_surf - 0.003], [half + frame_w, frame_w * 0.5, 0.005]),
        "chessboard_frame_west": ([-(half + frame_w * 0.5), 0.0, z_surf - 0.003], [frame_w * 0.5, half, 0.005]),
        "chessboard_frame_east": ([half + frame_w * 0.5, 0.0, z_surf - 0.003], [frame_w * 0.5, half, 0.005]),
    }
    for gname, (gpos, gsize) in frame_specs.items():
        g = spec.geom(gname)
        if g is not None:
            g.pos = gpos
            g.size = gsize

    # Center fold crease visible on the real folding board
    board.add_geom(
        name="chessboard_fold_crease",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, z_surf + 0.0005],
        size=[half + frame_w, 0.0008, 0.0002],
        rgba=[0.03, 0.03, 0.03, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )

    tile_half = sq * 0.492
    for f_i, f_ch in enumerate(FILES):
        for r_i in range(8):
            sq_name = f"chess_square_{f_ch}{r_i + 1}"
            g = spec.geom(sq_name)
            if g is not None:
                # In board local frame (before 180 deg Z rotation): a1 at (-3.5*sq, -3.5*sq)
                g.pos = [(f_i - 3.5) * sq, (r_i - 3.5) * sq, z_surf + 0.0003]
                g.size = [tile_half, tile_half, 0.0004]

    def square_world_xy(sq_str: str) -> tuple[float, float]:
        f_idx = FILES.index(sq_str[0])
        r_idx = int(sq_str[1]) - 1
        return cx + (3.5 - f_idx) * sq, cy + (3.5 - r_idx) * sq

    # Register authentic Staunton visual meshes scaled to the board square size (nominal sq=0.0355 m)
    mesh_scale = sq / 0.0355
    _register_staunton_meshes(spec, scale=mesh_scale)

    piece_scale = sq / 0.025
    piece_bodies = []
    for body in spec.bodies:
        bname = body.name or ""
        if (bname.startswith("w_") or bname.startswith("b_")) and "_" in bname[2:]:
            sq_str = bname.rsplit("_", 1)[-1]
            if len(sq_str) == 2 and sq_str[0] in FILES and sq_str[1] in "12345678":
                px, py = square_world_xy(sq_str)
                body.pos = [px, py, z_surf]
                is_white = bname.startswith("w_")
                mat_name = "piece_white" if is_white else "piece_black"
                kind = _piece_kind_from_body(bname)

                # Move slim physics collision cylinder to group=3 (visible in Studio group 3,
                # hidden from default mujoco.Renderer groups 0-2) while keeping grasp physics intact
                for g in body.geoms:
                    if physics.get("compound_pieces"):
                        from sim_physics import configure_piece
                        configure_piece(body, g, kind, is_white, mesh_scale, physics)
                        break
                    r0, h0 = float(g.size[0]), float(g.size[1])
                    h_new = h0 * min(piece_scale, 1.30)
                    # Match the pawn head at the grasp height (see _staunton_mesh_data).
                    radius = PAWN_HEAD_RADIUS_MM / 1000 * mesh_scale if kind == "pawn" else r0 * 0.95
                    g.size = [radius, h_new, 0.0]
                    g.pos = [0.0, 0.0, h_new]
                    masses = physics.get("mass_g", {})
                    if bname in masses or kind in masses:
                        g.mass = float(masses.get(bname, masses.get(kind))) / 1000.0
                    else:
                        g.mass = max(float(g.mass), 0.012)
                    g.group = 3
                    if kind == "pawn" and board_cfg.get("pawn_base"):
                        # Approximate the flared foot separately. Keep total mass and
                        # grasp height fixed, with only one surface resting on the slab.
                        foot_h = 0.0036 * mesh_scale
                        foot_mass = float(g.mass) * 0.30
                        g.mass -= foot_mass
                        g.size = [radius, h_new - foot_h / 2, 0.0]
                        g.pos = [0.0, 0.0, h_new + foot_h / 2]
                        if board_cfg.get("round_pawn_head"):
                            # End the collision surface on the same sphere as the
                            # Staunton mesh, without a sharp cylinder rim at 28.6 mm.
                            head_z = PAWN_HEAD_Z_MM / 1000 * mesh_scale
                            stem_z = foot_h + radius
                            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                            g.size = [radius, (head_z - stem_z) / 2, 0.0]
                            g.pos = [0.0, 0.0, (head_z + stem_z) / 2]
                        body.add_geom(
                            name=f"{bname}_foot", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            size=[0.0088 * mesh_scale, foot_h / 2, 0.0],
                            pos=[0.0, 0.0, foot_h / 2], mass=foot_mass, group=3,
                            contype=g.contype, conaffinity=g.conaffinity, friction=g.friction.copy(),
                        )
                    break

                # Visual-only Staunton mesh in group=2 (zero mass/density, no collisions)
                # White knights face opponent (-y_world -> 180 deg Z); black knights face +y_world (identity)
                vis_quat = [0.0, 0.0, 0.0, 1.0] if (kind == "knight" and is_white) else [1.0, 0.0, 0.0, 0.0]
                body.add_geom(
                    name=f"{bname}_vis_mesh",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=f"staunton_{kind}",
                    pos=[0.0, 0.0, 0.0],
                    quat=vis_quat,
                    material=mat_name,
                    group=2,
                    contype=0,
                    conaffinity=0,
                    density=0.0,
                    mass=0.0,
                )
                piece_bodies.append((bname, px, py, z_surf))

    # Update keyframes so mj_resetDataToKeyframe also places pieces on the real board
    if piece_bodies:
        tail = []
        for _, px, py, pz in piece_bodies:
            tail.extend([px, py, pz, 1.0, 0.0, 0.0, 0.0])
        set_chess_keyframe_poses(spec, tail)


def set_chess_keyframe_poses(spec, piece_qpos):
    """Update the piece free joints while preserving the eight arm joints."""
    for key in spec.keys:
        if len(key.qpos) == 8 + len(piece_qpos):
            key.qpos = [*[float(key.qpos[i]) for i in range(8)], *piece_qpos]


# ---------------------------------------------------------------------------
# Main scene entry point
# ---------------------------------------------------------------------------


def apply_scene(spec, cfg: dict[str, Any]) -> None:
    """Apply real-lab scene geometry, Staunton pieces, board layout, clean workcell, and wrist camera."""
    import mujoco

    # 1. Cleanly DELETE unused workcell enclosure/frame geoms (no alpha=0 ghost shadow casters!)
    #    Keep only the base mounting plate directly under the follower robot base.
    keep_workcell = {"workcell_plate_base_12x16_8_right_follower"}
    for geom in list(spec.geoms):
        gname = geom.name or ""
        if gname.startswith("workcell_") and gname not in keep_workcell:
            spec.delete(geom)

    # 2. Procedural fine surface textures (corrugated cardboard, white lab table, board micro-grain)
    tex_cb = spec.add_texture(name="cardboard_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, width=512, height=512)
    tex_cb.data = _make_cardboard_rgb(512, 512)
    cmat = spec.add_material(name="cardboard_mat", rgba=[1.0, 1.0, 1.0, 1.0], specular=0.05, shininess=0.08)
    cmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "cardboard_tex"
    cmat.texrepeat = [2.5, 2.5]

    tex_tbl = spec.add_texture(name="lab_table_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=256)
    tex_tbl.data = _make_table_rgb(256, 256)
    tmat = spec.add_material(name="lab_table_mat", rgba=[1.0, 1.0, 1.0, 1.0], specular=0.10, shininess=0.15)
    tmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lab_table_tex"
    tmat.texrepeat = [2.0, 2.0]

    # Subtle matte micro-grain texture on chessboard squares (neutral white-centered so A4 rgba controls tone)
    tex_bl = spec.add_texture(name="chess_light_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=256)
    tex_bl.data = _make_board_micro_rgb(256, 256, seed=7)
    tex_bd = spec.add_texture(name="chess_dark_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=256)
    tex_bd.data = _make_board_micro_rgb(256, 256, seed=13)
    for mname, tname in (("chess_light", "chess_light_tex"), ("chess_dark", "chess_dark_tex")):
        m = spec.material(mname)
        if m is not None:
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tname
            m.texrepeat = [1.0, 1.0]

    # 3. Align chessboard & upgrade 32 pieces to authentic Staunton meshes + group=3 colliders
    is_chess = spec.body("chessboard") is not None
    if is_chess and cfg.get("real_board_layout", True):
        physics = cfg.get("physics", {})
        _align_real_chessboard(spec, cfg["board"], physics)
        _chess_contacts(spec, physics)

    board_z = float(cfg.get("board", {}).get("surface_z", 0.056)) if (is_chess and cfg.get("real_board_layout", True)) else 0.01

    # 4. Real lab geometry:
    #    - Cardboard tray ONLY under the chessboard (stops at the white lab table edge near y = -0.075)
    spec.worldbody.add_geom(
        name="lab_cardboard_tray",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.04, -0.26, max(0.002, board_z - 0.048)],
        size=[0.24, 0.20, 0.004],
        material="cardboard_mat",
        group=2,
        contype=0,
        conaffinity=0,
    )
    #    - White lab tabletop under the robot arm base and extending left (+y_world)
    spec.worldbody.add_geom(
        name="lab_white_table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.02, 0.05, 0.020],
        size=[0.24, 0.14, 0.003],
        material="lab_table_mat",
        group=2,
        contype=0,
        conaffinity=0,
    )
    #    - Cardboard box flaps ONLY where present in real frames (top/+x, bottom/-x, right/-y).
    #      Left side (+y_world, behind the arm) is OPEN to the bright lab wall & shelves!
    flaps = [
        ("lab_box_wall_pos_x", [0.255, -0.22, 0.21], [0.004, 0.28, 0.21], [0.985, 0.0, 0.17, 0.0]),
        ("lab_box_wall_neg_x", [-0.175, -0.22, 0.19], [0.004, 0.28, 0.20], [0.985, 0.0, -0.17, 0.0]),
        ("lab_box_wall_neg_y", [0.04, -0.455, 0.21], [0.26, 0.004, 0.21], [0.99, 0.14, 0.0, 0.0]),
    ]
    for fname, fpos, fsize, fquat in flaps:
        spec.worldbody.add_geom(
            name=fname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=fpos,
            size=fsize,
            quat=fquat,
            material="cardboard_mat",
            group=2,
            contype=0,
            conaffinity=0,
        )

    # 5. Static lab wall & shelves backdrop (Episodes 0-5 temporal median, arm & board masked out)
    backdrop = _decode_lab_backdrop_rgb()
    if backdrop is not None:
        bw, bh, bdata = backdrop
        btex = spec.add_texture(name="lab_backdrop_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, width=bw, height=bh)
        btex.data = bdata
        bmat = spec.add_material(name="lab_backdrop_mat", rgba=[1.0, 1.0, 1.0, 1.0], specular=0.0, shininess=0.0)
        bmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lab_backdrop_tex"
        bmat.texrepeat = [1.0, 1.0]
        spec.worldbody.add_geom(
            name="lab_wall_backdrop",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=_LAB_BACKDROP_POS,
            quat=_LAB_BACKDROP_QUAT,
            size=_LAB_BACKDROP_SIZE,
            material="lab_backdrop_mat",
            group=2,
            contype=0,
            conaffinity=0,
        )
        # Keep floor collision active in group=3 so it never occludes the distant left lab wall
        floor = spec.geom("floor")
        if floor is not None:
            floor.group = 3

    # 6. Calibrated wrist camera pose on cam_mount
    w_cfg = cfg.get("wrist", {})
    w_cam = spec.camera("wrist")
    cam_mount = spec.body("cam_mount")
    if w_cam is not None and cam_mount is not None and "pos" in w_cfg and "xyaxes" in w_cfg:
        spec.delete(w_cam)
        cam_mount.add_camera(
            name="wrist",
            mode=mujoco.mjtCamLight.mjCAMLIGHT_FIXED,
            pos=w_cfg["pos"],
            xyaxes=w_cfg["xyaxes"],
            fovy=92.2,
        )
