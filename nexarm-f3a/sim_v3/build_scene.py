"""Build the V3 workcell on the calibrated V2 chess scene."""

import argparse
import math
import sys
import tempfile
import tomllib
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cloud"))

from sim import FILES, SCHACH_DIR, build_spec, square_to_world_xyz
from sim_camera import load_config
from sim_scene import set_chess_keyframe_poses

DEFAULT_SCENE = SCHACH_DIR / "chess_scene.xml"
V2_PROFILE = "nexarm_chess_v2_so101"
OUTPUT = HERE / "outputs" / "chess_v3.mjb"

# The 5-piece Queens Kiss board setup recorded in nexarm_queens_kiss_20261216_162944:
# White Queen on d5, Black King on e5, plus 3 bystander pieces (w_rook d2, w_king g1, b_pawn g3).
QUEENS_KISS_LAYOUT: dict[str, str] = {
    "w_queen_d1": "d5",
    "b_king_e8": "e5",
    "w_rook_a1": "d2",
    "w_king_e1": "g1",
    "b_pawn_g7": "g3",
}


def number(value, key):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    return value


def mm(section, key, count=1, *, positive=False):
    raw = section[key]
    numbers = [raw] if count == 1 else raw
    if not isinstance(numbers, list) or len(numbers) != count:
        raise ValueError(f"{key} must have {count} values")
    distances = tuple(number(value, key) / 1000 for value in numbers)
    if positive and min(distances) <= 0:
        raise ValueError(f"{key} must be positive")
    return distances[0] if count == 1 else distances


def yaw_quat(degrees):
    half = math.radians(degrees) / 2
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)])


def rotate_quat(rotation, orientation):
    result = np.empty(4)
    mujoco.mju_mulQuat(result, rotation, orientation)
    return result


def add_box(parent, name, pos, size, material, **contact):
    parent.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        material=material,
        contype=2,
        conaffinity=3,
        **contact,
    )


def place_arm_and_cameras(spec, arm, appearance, scene_camera=None):
    mount = spec.body("nexarm_mount")
    pan = spec.joint("joint_1_base_to_link_1")
    base = spec.geom("base_link_collision_0")
    # In the vendor CAD, the pan axis and base collision box use the mount frame.
    reference = np.array([*pan.pos[:2], base.pos[2] - base.size[2]])
    origin = mount.pos.copy() + reference
    point = np.array([*mm(arm, "pan_xy_mm", 2), mm(arm, "base_bottom_z_mm")])
    rotation = yaw_quat(number(arm["yaw_deg"], "arm.yaw_deg"))
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, rotation)
    matrix = matrix.reshape(3, 3)
    mount.pos = point - matrix @ reference
    mount.quat = rotation
    plate = spec.geom("workcell_plate_base_12x16_8_right_follower")
    if point[2] > 0:
        width, depth = mm(arm, "plate_size_xy_mm", 2, positive=True)
        plate_xy = mm(arm, "plate_center_xy_mm", 2) if "plate_center_xy_mm" in arm else (point[0], point[1])
        plate.pos = [plate_xy[0], plate_xy[1], point[2] / 2]
        plate.size = [width / 2, depth / 2, point[2] / 2]
        plate.quat = rotation
    else:
        spec.delete(plate)

    # Use explicit V3 scene camera measurements when present; otherwise fall back to V2 pose.
    scene = appearance["scene"]
    if scene_camera and "pos_mm" in scene_camera and "xyaxes" in scene_camera:
        scene["pos"] = list(mm(scene_camera, "pos_mm", 3))
        scene["xyaxes"] = [float(number(v, "scene_camera.xyaxes")) for v in scene_camera["xyaxes"]]
    else:
        scene["pos"] = (point + matrix @ (np.asarray(scene["pos"]) - origin)).tolist()
        scene["xyaxes"] = (np.asarray(scene["xyaxes"]).reshape(2, 3) @ matrix.T).ravel().tolist()
    camera = spec.camera("scene")
    fovy = camera.fovy
    spec.delete(camera)
    spec.worldbody.add_camera(name="scene", pos=scene["pos"], xyaxes=scene["xyaxes"], fovy=fovy)

    for light in spec.lights:
        light.pos = point + matrix @ (light.pos - origin)
        light.dir = matrix @ light.dir
    for view in ("scene", "wrist"):
        for light in appearance[view].get("view_lighting", {}).get("lights", {}).values():
            if "dir" in light:
                light["dir"] = (matrix @ light["dir"]).tolist()


def place_board(spec, measured, board_config, piece_layout=None):
    center = mm(measured, "center_xy_mm", 2)
    surface = mm(measured, "surface_z_mm")
    half_x, half_y = (length / 2 for length in mm(measured, "playing_size_mm", 2, positive=True))
    a, h, first, eighth = mm(measured, "frame_mm", 4)
    if min(a, h, first, eighth) < 0:
        raise ValueError("frame_mm must not contain negative widths")
    half_z = mm(measured, "thickness_mm", positive=True) / 2
    angle = number(measured["yaw_deg"], "board.yaw_deg")
    pitch_x, pitch_y = half_x / 4, half_y / 4
    board_config.update(
        center_xy=list(center),
        surface_z=surface,
        square_size=pitch_x,
        pitch_xy=[pitch_x, pitch_y],
        yaw_deg=angle,
    )
    magnet = measured.get("magnet")
    if isinstance(magnet, dict):
        force_n = float(number(magnet.get("force_n", 0.0), "board.magnet.force_n"))
        decay_mm = float(number(magnet.get("decay_mm", 2.5), "board.magnet.decay_mm"))
        max_gap_mm = float(number(magnet.get("max_gap_mm", 15.0), "board.magnet.max_gap_mm"))
        if force_n < 0 or decay_mm <= 0 or max_gap_mm <= 0:
            raise ValueError("board.magnet requires force_n >= 0 and positive decay_mm / max_gap_mm")
        board_config["magnet"] = {
            "force_n": force_n,
            "decay_mm": decay_mm,
            "max_gap_mm": max_gap_mm,
        }
    hinge_tent_deg = float(number(measured.get("hinge_tent_deg", 0.0), "board.hinge_tent_deg"))
    if abs(hinge_tent_deg) > 10.0:
        raise ValueError("board.hinge_tent_deg must be within +-10 deg")
    if hinge_tent_deg != 0.0:
        board_config["hinge_tent_deg"] = hinge_tent_deg
    rim_lip = float(number(measured.get("rim_lip_mm", 0.0), "board.rim_lip_mm")) / 1000.0
    if rim_lip < 0.0:
        raise ValueError("board.rim_lip_mm must not be negative")

    board = spec.body("chessboard")
    board.pos = [*center, surface]
    board.quat = yaw_quat(angle)

    frame_x = half_x + (a + h) / 2
    frame_y = half_y + (first + eighth) / 2
    frame_cx = (h - a) / 2
    frame_cy = (eighth - first) / 2

    slab = spec.geom("chessboard_slab")
    slab_rgba = slab.rgba.copy()
    slab.pos = [frame_cx, frame_cy, -half_z]
    slab.size = [frame_x, frame_y, half_z]
    slab.group = 3
    slab.rgba = [0.20, 0.75, 0.35, 0.50]
    # Smooth folding-board surface friction (slab has priority=1 so piece-board slides/rolls realistically
    # while jaw-piece contacts retain the pieces' 1.5 grip friction).
    slab.condim = 3
    slab.friction = [0.4, 0.002, 0.0001]

    # Visual-only board core recessed by tile_depth so tiles and seams sit flush at Z = surface.
    tile_depth = min(0.0002, half_z * 0.5)
    board.add_geom(
        name="chessboard_base_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -(half_z + tile_depth / 2)],
        size=[half_x, half_y, half_z - tile_depth / 2],
        rgba=slab_rgba,
        group=2,
        contype=0,
        conaffinity=0,
        density=0.0,
        mass=0.0,
    )

    for edge, width, x, y, sx, sy in (
        ("west", a, -half_x - a / 2, 0, a / 2, half_y),
        ("east", h, half_x + h / 2, 0, h / 2, half_y),
        ("south", first, frame_cx, -half_y - first / 2, frame_x, first / 2),
        ("north", eighth, frame_cx, half_y + eighth / 2, frame_x, eighth / 2),
    ):
        geom = spec.geom(f"chessboard_frame_{edge}")
        if width == 0:
            spec.delete(geom)
        else:
            geom.pos = [x, y, -half_z]
            geom.size = [sx, sy, half_z]
            geom.group = 2
            geom.contype = 0
            geom.conaffinity = 0
            geom.density = 0.0
            geom.mass = 0.0
            if rim_lip > 0.0:
                # Piece-only (contype=4, conaffinity=2) raised rim along the outer frame border so
                # rolling pieces catch on the frame edge like the real folding board without ever
                # snagging the arm/jaws or touching upright pieces on edge squares.
                inset = min(0.004, width * 0.4)
                rim_w = max(width - inset, 0.002)
                if edge == "west":
                    rx, ry, rsx, rsy = -half_x - inset - rim_w / 2, 0.0, rim_w / 2, half_y + first + eighth
                elif edge == "east":
                    rx, ry, rsx, rsy = half_x + inset + rim_w / 2, 0.0, rim_w / 2, half_y + first + eighth
                elif edge == "south":
                    rx, ry, rsx, rsy = frame_cx, -half_y - inset - rim_w / 2, frame_x, rim_w / 2
                else:
                    rx, ry, rsx, rsy = frame_cx, half_y + inset + rim_w / 2, frame_x, rim_w / 2
                board.add_geom(
                    name=f"chessboard_rim_{edge}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[rx, ry, rim_lip / 2],
                    size=[rsx, rsy, rim_lip / 2],
                    rgba=[0.20, 0.75, 0.35, 0.45],
                    group=3,
                    contype=4,
                    conaffinity=2,
                    solref=slab.solref,
                    solimp=slab.solimp,
                    friction=[0.4, 0.002, 0.0001],
                )

    # Real folding-board hinge runs along Y between File d and File e (local x = 0).
    seam_half_x = pitch_x * (0.5 - 0.492)
    crease = spec.geom("chessboard_fold_crease")
    crease.pos = [0.0, 0.0, -tile_depth / 2]
    crease.size = [min(float(crease.size[1]), seam_half_x * 0.9), half_y, tile_depth / 2]
    for f, file in enumerate(FILES):
        for r in range(8):
            tile = spec.geom(f"chess_square_{file}{r + 1}")
            tile.pos = [
                (f - 3.5) * pitch_x,
                (r - 3.5) * pitch_y,
                -tile_depth / 2,
            ]
            tile.size = [pitch_x * 0.492, pitch_y * 0.492, tile_depth / 2]

    pose = []
    rotation = yaw_quat(angle - 180)
    for piece in list(spec.bodies):
        if piece.name.startswith(("w_", "b_")):
            if piece_layout is not None and piece.name not in piece_layout:
                spec.delete(piece)
                continue
            target_sq = piece_layout[piece.name] if piece_layout is not None else piece.name.rsplit("_", 1)[1]
            piece.pos = square_to_world_xyz(target_sq, board_config)
            piece.quat = rotate_quat(rotation, piece.quat)
            pose.extend([*piece.pos, *piece.quat])
    if piece_layout is not None:
        for key in spec.keys:
            if len(key.qpos) >= 8:
                key.qpos = [*[float(key.qpos[i]) for i in range(8)], *pose]
    else:
        set_chess_keyframe_poses(spec, pose)


def add_workspace(spec, table):
    for geom in list(spec.geoms):
        if geom.name in {
            "floor",
            "lab_white_table",
            "lab_cardboard_tray",
            "lab_wall_backdrop",
        } or geom.name.startswith("lab_box_wall_"):
            spec.delete(geom)
    x, y = mm(table, "center_xy_mm", 2)
    lx, ly = mm(table, "size_xy_mm", 2, positive=True)
    half_z = mm(table, "thickness_mm", positive=True) / 2
    add_box(
        spec.worldbody,
        "tabletop",
        (x, y, -half_z),
        (lx / 2, ly / 2, half_z),
        "lab_table_mat",
        friction=[0.45, 0.002, 0.0001],
    )
    # Catch floor below the tabletop so pieces that roll off the table do not free-fall forever.
    spec.worldbody.add_geom(
        name="catch_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.35],
        size=[2.0, 2.0, 0.05],
        rgba=[0.85, 0.85, 0.85, 1.0],
        contype=2,
        conaffinity=3,
    )
    # In the overhead photo the arm is at the bottom and the bin is to the right.
    top = spec.camera("top")
    fovy = top.fovy
    spec.delete(top)
    distance = 0.55 * max(ly, lx * 3 / 4) / math.tan(math.radians(fovy / 2))
    spec.worldbody.add_camera(name="top", pos=[x, y, distance], quat=yaw_quat(180), fovy=fovy)
    spec.visual.global_.azimuth = -90
    spec.visual.global_.elevation = -55


def add_panels(spec, panels):
    right, left = mm(panels, "inside_x_mm", 2)
    back = mm(panels, "back_y_mm")
    front = mm(panels, "front_y_mm")
    if right >= left or back >= front:
        raise ValueError("Expected increasing panel coordinates along X and Y")
    half_z = mm(panels, "height_mm", positive=True) / 2
    half_t = mm(panels, "thickness_mm", positive=True) / 2
    spec.add_material(name="panel_white", rgba=[0.92, 0.91, 0.90, 1], specular=0.04)
    # Solid foam workcell panels for chess pieces (contype=4, conaffinity=2 collides with piece
    # bit 2 while avoiding false snags of the oversized arm/camera-mount collision boxes on rank 7-8).
    panel_contact = {
        "contype": 4,
        "conaffinity": 2,
        "solref": [0.004, 1.0],
        "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
        "friction": [0.5, 0.005, 0.0001],
    }
    for name, x, y, sx, sy in (
        ("back", (left + right) / 2, back - half_t, (left - right) / 2 + 2 * half_t, half_t),
        ("left", left + half_t, (back + front) / 2, half_t, (front - back) / 2),
        ("right", right - half_t, (back + front) / 2, half_t, (front - back) / 2),
    ):
        spec.worldbody.add_geom(
            name=f"panel_{name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, half_z],
            size=[sx, sy, half_z],
            material="panel_white",
            **panel_contact,
        )


def add_collection_box(spec, box):
    x, y = mm(box, "center_xy_mm", 2)
    bottom = mm(box, "bottom_z_mm")
    length, width, height = mm(box, "outer_size_mm", 3, positive=True)
    front = mm(box, "front_height_mm", positive=True)
    wall = mm(box, "wall_thickness_mm", positive=True)
    floor = mm(box, "floor_thickness_mm", positive=True)
    if 2 * wall >= min(length, width) or floor >= front or front > height:
        raise ValueError("The collection box walls and floor must leave a positive interior")
    body = spec.worldbody.add_body(
        name="collection_box",
        pos=[x, y, bottom],
        quat=yaw_quat(number(box["yaw_deg"], "box.yaw_deg")),
    )
    lx, ly, half_wall = length / 2, width / 2, wall / 2
    material = "collection_box_red"
    spec.add_material(name=material, rgba=[0.78, 0.025, 0.045, 1], specular=0.25, shininess=0.3)
    slab = spec.geom("chessboard_slab")
    contact = {
        "priority": slab.priority,
        "solref": slab.solref,
        "solimp": slab.solimp,
        "friction": slab.friction,
    }
    add_box(
        body,
        "collection_box_floor",
        (0, 0, floor / 2),
        (lx, ly, floor / 2),
        material,
        **contact,
    )
    # One convex wall on each side, with the lowered lip towards the robot (+Y).
    profile = [(-ly, floor), (ly, floor), (ly, front), (-ly, height)]
    if front < height:
        profile.append((ly / 3, height))
    vertices = [[x, y, z] for x in (-half_wall, half_wall) for y, z in profile]
    spec.add_mesh(name="bin_side", uservert=np.asarray(vertices, dtype=np.float32).ravel())
    for suffix, side, rim in (("neg", -1, height), ("pos", 1, front)):
        body.add_geom(
            name=f"collection_box_x_{suffix}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="bin_side",
            pos=[side * (lx - half_wall), 0, 0],
            material=material,
            contype=2,
            conaffinity=3,
            **contact,
        )
        add_box(
            body,
            f"collection_box_y_{suffix}",
            (0, side * (ly - half_wall), (rim + floor) / 2),
            (lx - wall, half_wall, (rim - floor) / 2),
            material,
            **contact,
        )


def scale_tall_royals(spec, z_scale: float = 1.30, xy_scale: float = 1.12):
    """Match V3 Queen (~66 mm) and King (~75 mm) collision & visual height to the 36 mm tournament set.

    Applied on MjSpec before compile() so MuJoCo computes exact body_ipos, body_inertia and geom_rbound.
    """
    for kind in ("queen", "king"):
        mesh = spec.mesh(f"staunton_{kind}")
        if mesh is not None:
            mesh.scale = [xy_scale, xy_scale, z_scale]
    for body in spec.bodies:
        bname = body.name or ""
        if not (bname.startswith(("w_", "b_")) and ("_queen_" in bname or "_king_" in bname)):
            continue
        for g in body.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                continue
            g.pos = [g.pos[0] * xy_scale, g.pos[1] * xy_scale, g.pos[2] * z_scale]
            if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                g.size = [g.size[0] * xy_scale, g.size[1] * z_scale, 0.0]
            elif g.type in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_BOX):
                g.size = [g.size[0] * xy_scale, g.size[1] * xy_scale, g.size[2] * z_scale]
            elif g.type == mujoco.mjtGeom.mjGEOM_SPHERE:
                g.size = [g.size[0] * xy_scale, 0.0, 0.0]


def build(scene=DEFAULT_SCENE, camera_config=None, piece_layout=None):
    with (HERE / "measurements.toml").open("rb") as source:
        measured = tomllib.load(source)
    status = measured["status"]
    if status not in ("preview", "measured"):
        raise ValueError('status must be "preview" or "measured"')

    appearance = load_config(camera_config, dataset=V2_PROFILE)
    spec = build_spec(scene, appearance)
    spec.modelname = f"NexArm Chess V3 ({status})"
    place_arm_and_cameras(spec, measured["arm"], appearance, measured.get("scene_camera"))
    place_board(spec, measured["board"], appearance["board"], piece_layout=piece_layout)
    scale_tall_royals(spec)
    add_workspace(spec, measured["table"])
    add_panels(spec, measured["panels"])
    add_collection_box(spec, measured["box"])
    appearance["active_profile"] = "v3"
    model = spec.compile()
    # Gentle rotational damping on all chess piece freejoints so toppled pieces roll realistically
    # on the board (max ~139 mm matching real 143 mm, 17/20 toward -X, 0 off-board).
    for i in range(model.nbody):
        bname = model.body(i).name or ""
        if bname.startswith(("w_", "b_")) and model.body_jntnum[i] > 0:
            dof = int(model.jnt_dofadr[model.body_jntadr[i]])
            model.dof_damping[dof + 3 : dof + 6] = 5.0e-6
    return model, appearance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--view",
        action="store_true",
        help="Open the native MuJoCo viewer after building",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        help="Optional V2 camera and physics configuration",
    )
    args = parser.parse_args()
    temporary = None
    try:
        model, _ = build(camera_config=args.camera_config)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=OUTPUT.parent, suffix=".mjb", delete=False
        ) as stream:
            temporary = Path(stream.name)
        mujoco.mj_saveModel(model, str(temporary))
        temporary.replace(OUTPUT)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"V3 build failed: {error}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print(f"V3: {OUTPUT}", flush=True)
    if args.view:
        from mujoco import viewer

        viewer.launch(model)


if __name__ == "__main__":
    main()
