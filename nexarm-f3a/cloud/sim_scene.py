"""Scene geometry, chessboard layout, workcell environment, and camera placement for MuJoCo."""

from __future__ import annotations

import math

import cv2
import numpy as np

FILES = "abcdefgh"


def _make_cardboard_rgb(h: int = 256, w: int = 256) -> bytes:
    """Procedural warm corrugated cardboard texture with subtle grain and fold lines."""
    rng = np.random.default_rng(42)
    base = np.array([154.0, 108.0, 72.0], np.float32)
    low = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 18.0)[..., None] * 45.0
    rib = np.sin(np.linspace(0, 90 * math.pi, w, dtype=np.float32))[None, :, None] * 1.1
    grain = cv2.GaussianBlur(rng.standard_normal((h, w, 3)).astype(np.float32), (0, 0), 1.4) * 1.6
    img = base + low + rib + grain
    # Dark crease lines like a folded shipping carton
    img[h // 2 - 1 : h // 2 + 1, :] *= 0.68
    img[:, w // 3 : w // 3 + 1] *= 0.78
    return np.clip(img, 20, 235).astype(np.uint8).tobytes()


def _align_real_chessboard(spec, board_cfg: dict) -> None:
    """Place, orient (White near arm, 180 deg rotated) and scale the chessboard & 32 pieces
    to match the physical folding magnetic chess set recorded in V1SchachBauer_clean."""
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

    # Center fold crease visible on the real magnetic folding board
    board.add_geom(
        name="chessboard_fold_crease",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, z_surf + 0.0005],
        size=[half + frame_w, 0.0008, 0.0002],
        rgba=[0.03, 0.03, 0.03, 1.0],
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
        # After 180 deg Z rotation around (cx, cy): x = cx - (f_idx - 3.5)*sq, y = cy - (r_idx - 3.5)*sq
        return cx + (3.5 - f_idx) * sq, cy + (3.5 - r_idx) * sq

    # Scale piece visuals (Staunton base + collar + finial, visual-only) and update initial positions & keyframes
    piece_Scale = sq / 0.025
    piece_bodies = []
    for body in spec.bodies:
        bname = body.name or ""
        if (bname.startswith("w_") or bname.startswith("b_")) and "_" in bname[2:]:
            sq_str = bname.rsplit("_", 1)[-1]
            if len(sq_str) == 2 and sq_str[0] in FILES and sq_str[1] in "12345678":
                px, py = square_world_xy(sq_str)
                body.pos = [px, py, z_surf]
                mat_name = "piece_white" if bname.startswith("w_") else "piece_black"
                # Upgrade collision/main cylinder slightly taller for real set + add visual Staunton base & head
                for g in body.geoms:
                    r0, h0 = float(g.size[0]), float(g.size[1])
                    r_vis = r0 * min(piece_Scale, 1.22)
                    h_new = h0 * min(piece_Scale, 1.30)
                    # Keep physics collision cylinder slim so gripper jaws clear neighbour pawns cleanly
                    g.size = [r0 * 0.95, h_new, 0.0]
                    g.pos = [0.0, 0.0, h_new]
                    body.add_geom(
                        name=f"{bname}_vis_stem",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        size=[r_vis * 0.92, h_new * 0.92, 0.0],
                        pos=[0.0, 0.0, h_new * 0.95],
                        material=mat_name,
                        contype=0,
                        conaffinity=0,
                    )
                    body.add_geom(
                        name=f"{bname}_vis_base",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        size=[r_vis * 1.42, 0.0030, 0.0],
                        pos=[0.0, 0.0, 0.0030],
                        material=mat_name,
                        contype=0,
                        conaffinity=0,
                    )
                    body.add_geom(
                        name=f"{bname}_vis_collar",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        size=[r_vis * 1.14, 0.0016, 0.0],
                        pos=[0.0, 0.0, h_new * 1.45],
                        material=mat_name,
                        contype=0,
                        conaffinity=0,
                    )
                    body.add_geom(
                        name=f"{bname}_vis_head",
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[r_vis * (1.05 if "pawn" in bname else 1.15), 0.0, 0.0],
                        pos=[0.0, 0.0, h_new * 1.90],
                        material=mat_name,
                        contype=0,
                        conaffinity=0,
                    )
                    break
                piece_bodies.append((bname, px, py, z_surf))

    # Update keyframes if present so mj_resetDataToKeyframe also places pieces on the real board
    if piece_bodies:
        tail = []
        for _, px, py, pz in piece_bodies:
            tail.extend([px, py, pz, 1.0, 0.0, 0.0, 0.0])
        for key in spec.keys:
            if len(key.qpos) == 8 + 7 * len(piece_bodies):
                key.qpos = [*[float(key.qpos[i]) for i in range(8)], *tail]


def apply_scene(spec, cfg: dict) -> None:
    """Apply real-lab scene geometry, board layout, cardboard box/table, and wrist camera placement to MjSpec."""
    import mujoco

    # Hide unrealistic white workcell enclosure walls/extrusions not present inside the cardboard box
    for geom in spec.geoms:
        gname = geom.name or ""
        if gname.startswith("workcell_panel_") or gname.startswith("workcell_enclosure_") or gname.startswith("workcell_rail_left"):
            geom.rgba = [0.0, 0.0, 0.0, 0.0]

    # Add procedural cardboard texture & surrounding cardboard box walls + white arm table
    tex = spec.add_texture(
        name="cardboard_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=256,
        height=256,
    )
    tex.data = _make_cardboard_rgb(256, 256)
    cmat = spec.add_material(name="cardboard_mat", rgba=[1.0, 1.0, 1.0, 1.0], specular=0.06, shininess=0.1)
    cmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "cardboard_tex"
    cmat.texrepeat = [3.0, 3.0]

    is_chess = spec.body("chessboard") is not None
    if is_chess and cfg.get("real_board_layout", True):
        _align_real_chessboard(spec, cfg["board"])

    board_z = float(cfg.get("board", {}).get("surface_z", 0.056)) if (is_chess and cfg.get("real_board_layout", True)) else 0.01
    # Cardboard tray under the chessboard and extending across the floor
    spec.worldbody.add_geom(
        name="lab_cardboard_tray",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.04, -0.18, max(0.002, board_z - 0.048)],
        size=[0.42, 0.45, 0.004],
        material="cardboard_mat",
        contype=0,
        conaffinity=0,
    )
    # Off-white lab tabletop under the arm base (visible left of the arm in scene & bottom corners of wrist)
    spec.worldbody.add_geom(
        name="lab_white_table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.02, 0.02, 0.022],
        size=[0.24, 0.145, 0.003],
        rgba=[0.93, 0.91, 0.87, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Surrounding cardboard box flaps (top/+x, bottom/-x, far/-y, behind-arm/+y) matching real_scene enclosure
    flaps = [
        ("lab_box_wall_pos_x", [0.245, -0.16, 0.22], [0.004, 0.38, 0.22], [0.985, 0.0, 0.17, 0.0]),
        ("lab_box_wall_neg_x", [-0.165, -0.16, 0.20], [0.004, 0.38, 0.21], [0.985, 0.0, -0.17, 0.0]),
        ("lab_box_wall_neg_y", [0.04, -0.435, 0.22], [0.28, 0.004, 0.22], [0.99, 0.14, 0.0, 0.0]),
        ("lab_box_wall_pos_y", [0.04, 0.20, 0.24], [0.32, 0.004, 0.24], [0.99, -0.14, 0.0, 0.0]),
    ]
    for fname, fpos, fsize, fquat in flaps:
        spec.worldbody.add_geom(
            name=fname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=fpos,
            size=fsize,
            quat=fquat,
            material="cardboard_mat",
            contype=0,
            conaffinity=0,
        )

    # Calibrated wrist camera pose on cam_mount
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
