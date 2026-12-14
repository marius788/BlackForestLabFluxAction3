"""Read-only V2 geometry audit. All fitted lengths are estimates in millimetres."""

import argparse
import json
from pathlib import Path

import numpy as np

import sim_record as record
from check_board_alignment import LANDMARKS, measure, ray_slopes
from check_v2_cameras import POINTS
from sim import DEFAULT_CAMERA_LATENCY_FRAMES, JOINTS, MujocoRobot, square_to_world_xyz

TRAIN = [*range(40), *range(46, 70), *range(76, 83)]


def geometry(robot):
    """Read actual compiled geometry, independent of the chess label conversion."""
    model, data = robot.model, robot.data
    board = robot.camera_cfg["board"]
    robot.reset()
    pan = data.joint(JOINTS[0]).xanchor.copy()

    def bounds(name):
        geom = data.geom(name)
        radius = np.abs(geom.xmat.reshape(3, 3)) @ model.geom(name).size
        return geom.xpos - radius, geom.xpos + radius

    plate = bounds("workcell_plate_base_12x16_8_right_follower")
    low, high = bounds("chessboard_slab")
    frame = [bounds("chessboard_frame_" + side) for side in ("north", "south", "west", "east")]
    outer = np.max([hi for _, hi in frame], axis=0) - np.min([lo for lo, _ in frame], axis=0)
    centers = np.array([[data.geom(f"chess_square_{f}{r}").xpos.copy()
                         for r in range(1, 9)] for f in "abcdefgh"])
    steps = [np.diff(centers, axis=i).reshape(-1, 3) for i in (0, 1)]
    pitch = np.array([np.linalg.norm(step, axis=1).mean() for step in steps])
    grid = centers[:, :, :2]
    errors = []
    for file in "abcdefgh":
        for rank in "12345678":
            label = file + rank
            target = square_to_world_xyz(label, board)
            tile = data.geom("chess_square_" + label).xpos
            errors.append(np.linalg.norm(np.r_[tile[:2], high[2]] - target))
    pieces = [data.body(i) for i in range(model.nbody) if model.body(i).name.startswith(("w_", "b_"))]
    offsets = [np.linalg.norm(piece.xpos - square_to_world_xyz(piece.name[-2:], board)) for piece in pieces]
    tile_top = bounds("chess_square_e2")[1][2]
    return {
        "pitch_xy_mm": pitch * 1000, "playing_area_xy_mm": pitch * 8000,
        "file_step_xyz_mm": steps[0].mean(0) * 1000, "rank_step_xyz_mm": steps[1].mean(0) * 1000,
        "outer_xy_mm": outer[:2] * 1000, "slab_xy_mm": (high - low)[:2] * 1000,
        "pan_world_mm": pan * 1000, "plate_top_world_mm": plate[1][2] * 1000,
        "center_from_pan_xy_mm": (grid.mean((0, 1)) - pan[:2]) * 1000,
        "near_grid_edge_from_pan_mm": (pan[1] - grid[:, 0, 1].mean() - pitch[1] / 2) * 1000,
        "surface_world_mm": high[2] * 1000,
        "surface_above_plate_mm": (high[2] - plate[1][2]) * 1000,
        "visible_above_contact_mm": (tile_top - high[2]) * 1000,
        "max_label_error_mm": max(errors) * 1000, "piece_count": len(pieces),
        "max_piece_error_mm": max(offsets) * 1000,
    }


def fit_grid(views, height=None):
    """Fit a horizontal square grid from multiple poses with fixed camera calibration.

    Each point is the camera centre plus its ray times the vertical drop.
    The grid basis is [a,b], [-b,a]. All lengths including height are in mm.
    Weight each image equally, regardless of how many corners were annotated.
    """
    design, targets = [], []
    for corners, origin, slopes in views:
        u, v = (4 - corners).T
        ones, zeros = np.ones_like(u), np.zeros_like(u)
        x, y = slopes[:, :2].T
        weight = 1 / np.sqrt(len(u))
        design.extend([np.c_[ones, zeros, u, -v, x] * weight, np.c_[zeros, ones, v, u, y] * weight])
        targets.extend([(origin[0] + origin[2] * x) * weight, (origin[1] + origin[2] * y) * weight])
    matrix, rhs = np.vstack(design), np.concatenate(targets)
    if height is not None:
        rhs = rhs - matrix[:, 4] * height
        matrix = matrix[:, :4]
    result, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("Camera poses do not constrain the requested grid parameters")
    cx, cy, a, b = result[:4]
    rms = np.linalg.norm(matrix @ result - rhs) / np.sqrt(len(views))
    return np.array([cx, cy, np.hypot(a, b), np.degrees(np.arctan2(b, a)),
                     result[4] if height is None else height, rms])


def wrist_views(robot, paths, latency):
    samples = [s for s in json.loads(POINTS.read_text(encoding="utf-8")) if s["camera"] == "wrist"]
    for idx, (square, frame, left, right) in LANDMARKS.items():
        file = ord(square[0]) - ord("a")
        samples.append(dict(episode=idx, frame=frame, points=[[file, 2, *left], [file + 1, 2, *right]]))
    views = []
    for sample in samples:
        states = paths[sample["episode"]]
        robot.set_initial_pose(states[sample["frame"] - latency])
        cam = robot.data.camera("wrist")
        points = np.asarray(sample["points"])
        slopes = ray_slopes(points[:, 2:], cam, robot.camera_cfg["wrist"])
        views.append((points[:, :2], cam.xpos.copy() * 1000, slopes))
    return views


def grasp_centers(robot, paths):
    """Independent kinematic proxy. The pinch site need not coincide with the pawn centre."""
    groups = {file: [] for file in "def"}
    for idx, path in paths.items():
        gaps = np.array([robot.to_sim(row)[5] for row in path])
        opened = np.flatnonzero(gaps > 0.009)
        closed = np.flatnonzero((np.arange(len(gaps)) > opened[0]) & (gaps <= 0.0052)) if len(opened) else []
        if not len(closed):
            raise ValueError(f"Missing grip in episode {idx}")
        robot.set_initial_pose(path[closed[0]])
        file = "f" if idx < 19 or idx >= 76 else "e" if idx < 40 else "d"
        groups[file].append(robot.data.site("pinch_site").xpos.copy() * 1000)
    return {file: np.median(rows, axis=0) for file, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", type=Path, help="nexarm_chess_v2_so101 directory")
    src.add_argument("--states", type=Path, help="Cached training states in NexArm units keyed by episode ID")
    args = parser.parse_args()
    cfg = record.replay_camera_config(args.source or Path("nexarm_chess_v2_so101"))
    if cfg.get("active_profile") != "nexarm_chess_v2_so101":
        parser.error("Expected V2 profile")
    if args.states:
        with np.load(args.states) as cache:
            paths = {i: cache[str(i)] for i in TRAIN}
    else:
        info, episodes, _ = record.load_reference_metadata(args.source)
        mapping = record.replay_mapping(args.source, info)
        rows = episodes.set_index("episode_index", drop=False)
        paths = {}
        for i in TRAIN:
            data = record.load_episode_dataframe(args.source, rows.loc[i], info)
            paths[i] = record.robot_values(np.stack(data["observation.state"]), mapping)
    robot = MujocoRobot(record.DEFAULT_SCENE, config_path=record.DEFAULT_CONFIG, camera_config=cfg)
    model = geometry(robot)
    for key, value in model.items():
        print(key, np.round(value, 4))
    tile_z = model["surface_world_mm"] + model["visible_above_contact_mm"]
    print("Scene estimates at fixed camera and height: episode, center_x center_y pitch yaw_deg tile_top_z rms_mm")
    scene = robot.data.camera("scene")
    for sample in json.loads(POINTS.read_text(encoding="utf-8")):
        if sample["camera"] == "scene":
            points = np.asarray(sample["points"])
            slopes = ray_slopes(points[:, 2:], scene, cfg["scene"])
            result = fit_grid([(points[:, :2], scene.xpos * 1000, slopes)], height=tile_z)
            print(sample["episode"], result.round(3))
    print("Grip medians (world mm)")
    centers = grasp_centers(robot, paths)
    for file, xyz in centers.items():
        print(file, xyz.round(2))
    print("d-f half spacing (mm)", round(np.linalg.norm((centers["d"] - centers["f"])[:2]) / 2, 2))
    edges = np.array([measure(robot, idx, paths[idx]) for idx in LANDMARKS])
    print("Near-edge median dx dy dz yaw at configured pitch", np.median(edges, axis=0).round(2))
    print("Wrist fit: latency, center_x center_y pitch yaw_deg tile_top_z rms_mm")
    for lag in range(DEFAULT_CAMERA_LATENCY_FRAMES - 1, DEFAULT_CAMERA_LATENCY_FRAMES + 2):
        views = wrist_views(robot, paths, lag)
        print(lag, fit_grid(views).round(3))
        if lag == DEFAULT_CAMERA_LATENCY_FRAMES:
            print("fixed tile height", fit_grid(views, height=tile_z).round(3))
            print("views", len(views), "corners", sum(len(view[0]) for view in views))


if __name__ == "__main__":
    main()
