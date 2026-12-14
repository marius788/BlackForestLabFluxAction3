"""Measure V2 board alignment from real joint states and near-grasp wrist landmarks."""

import argparse
from pathlib import Path

import numpy as np

import sim_record as record
from sim import DEFAULT_CAMERA_LATENCY_FRAMES, MujocoRobot, square_to_world_xyz

# Real 640x480 training frames. Two corners on the far edge of the
# start square (rank 2/3 boundary), in ascending file order.
LANDMARKS = {
    5: ("f2", 115, (211, 221), (409, 235)),
    7: ("f2", 136, (216, 189), (421, 189)),
    23: ("e2", 150, (203, 237), (403, 232)),
    25: ("e2", 132, (233, 204), (431, 207)),
    33: ("e2", 161, (231, 177), (425, 185)),
    34: ("e2", 131, (236, 187), (434, 214)),
    52: ("d2", 182, (221, 235), (408, 237)),
    53: ("d2", 130, (202, 227), (386, 219)),
    64: ("d2", 131, (181, 196), (365, 164)),
    68: ("d2", 160, (190, 244), (388, 222)),
    78: ("f2", 134, (186, 177), (394, 131)),
    81: ("f2", 121, (189, 240), (387, 208)),
}


def ray_slopes(uv, camera, optics):
    """World displacement per metre of vertical drop from a calibrated fisheye camera."""
    half = np.deg2rad(optics["fisheye_hfov_deg"]) / 2
    k = optics["distortion_k1"]
    f = 320 / (half * (1 + k * half**2))
    xy = np.asarray(uv) + 0.5 - optics["principal_point"]
    radius = np.linalg.norm(xy, axis=1)
    theta = radius / f
    for _ in range(8):
        theta -= (theta * (1 + k * theta**2) - radius / f) / (1 + 3 * k * theta**2)
    pinhole = xy * (np.tan(theta) / np.maximum(radius, 1e-12))[:, None]
    rays = (np.c_[pinhole, np.ones(len(xy))] * [1, -1, -1]) @ camera.xmat.reshape(3, 3).T
    if np.any(rays[:, 2] >= 0):
        raise ValueError("All landmarks must be below the camera")
    return rays / -rays[:, 2, None]


def edge_pose(uv, camera, optics, pitch):
    """Intersect two fisheye rays with a horizontal plane at known corner spacing."""
    slopes = ray_slopes(uv, camera, optics)
    across = slopes[0] - slopes[1]
    span = np.linalg.norm(across)
    if span < 1e-8:
        raise ValueError("Coincident landmarks")
    midpoint = camera.xpos + slopes.mean(axis=0) * pitch / span
    return midpoint, np.rad2deg(np.arctan2(across[1], across[0]))


def measure(robot, idx, states):
    square, frame, left, right = LANDMARKS[idx]
    cfg = robot.camera_cfg
    board = cfg["board"]
    pitch = board["square_size"]
    # Forward kinematics of measured joints only. No controller tracking error.
    robot.set_initial_pose(states[frame - DEFAULT_CAMERA_LATENCY_FRAMES])
    camera = robot.data.camera("wrist")
    mid, yaw = edge_pose([left, right], camera, cfg["wrist"], pitch)
    expected = np.array(square_to_world_xyz(square, board)) + [0, -pitch / 2, 0.0007]
    return np.r_[(mid - expected) * 1000, yaw]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    cfg = record.replay_camera_config(args.source)
    if cfg.get("active_profile") != "nexarm_chess_v2_so101":
        parser.error("The landmarks are specific to nexarm_chess_v2_so101")
    info, episodes, _ = record.load_reference_metadata(args.source)
    mapping = record.replay_mapping(args.source, info)
    robot = MujocoRobot(record.DEFAULT_SCENE, fps=info["fps"], config_path=record.DEFAULT_CONFIG,
                        camera_config=cfg)
    robot.reset()
    results = []
    print("episode,dx_mm,dy_mm,dz_mm,yaw_deg")
    for idx in LANDMARKS:
        row = episodes[episodes.episode_index == idx].iloc[0]
        df = record.load_episode_dataframe(args.source, row, info)
        states = record.robot_values(np.stack(df["observation.state"]), mapping)
        result = measure(robot, idx, states)
        results.append(result)
        print(idx, *(f"{v:.2f}" for v in result), sep=",")
    med = np.median(results, axis=0)
    print("median", *(f"{v:.2f}" for v in med), sep=",")
    print("MAD", *(f"{v:.2f}" for v in np.median(np.abs(results - med), axis=0)), sep=",")


if __name__ == "__main__":
    main()
