"""Fit MuJoCo velocity gains on the approach portion of V2 training episodes only."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

import sim_record as record
from sim import KEYS, MujocoRobot

TRAIN_IDS = [*range(40), *range(46, 70), *range(76, 83)]
FACTORS = np.array([0.75, 1, 1.25, 1.5, 1.75, 2])


def approach(robot, states, commands):
    """Stop 0.8 s before the jaws first close to the diameter of a pawn head."""
    gap = np.array([robot.to_sim(s)[5] for s in states])
    opened = np.flatnonzero(gap > 0.009)
    if not len(opened):
        raise ValueError("Gripper never opened")
    closing = np.flatnonzero((np.arange(len(gap)) > opened[0]) & (gap <= 0.0052))
    if not len(closing) or closing[0] <= 24:
        raise ValueError("Missing approach segment")
    stop = closing[0] - 24
    return states[:stop + 1], commands[:stop]


def mean_error(robot, samples, gains):
    """Mean absolute next-state error, giving each episode equal weight."""
    model, data = robot.model, robot.data
    model.actuator_biasprm[:, 2] = gains
    errors = []
    for states, commands in samples:
        mujoco.mj_resetData(model, data)
        robot.set_initial_pose(states[0])
        trajectory = []
        for command in commands:
            robot.send_action(dict(zip(KEYS, command, strict=True)))
            trajectory.append(robot.from_sim(data.qpos[robot.qpos]))
        errors.append(np.abs(np.asarray(trajectory) - states[1:]).mean(axis=0))
    return np.mean(errors, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Compare saved gains to baseline without fitting")
    args = parser.parse_args()
    cfg = record.replay_camera_config(args.source)
    info, episodes, _ = record.load_reference_metadata(args.source)
    if cfg.get("active_profile") != "nexarm_chess_v2_so101" or info["fps"] != 30:
        parser.error("Expected the 30 Hz nexarm_chess_v2_so101 dataset")
    mapping = record.replay_mapping(args.source, info)
    robot = MujocoRobot(record.DEFAULT_SCENE, config_path=record.DEFAULT_CONFIG, camera_config=cfg)
    # Isolate actuator following error from contacts during this diagnostic only.
    robot.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    gains = robot.model.actuator_biasprm[:, 2].copy()
    fit, validation = [], []
    for n, idx in enumerate(TRAIN_IDS):
        if args.verify_only and n % 4:
            continue
        row = episodes[episodes.episode_index == idx].iloc[0]
        df = record.load_episode_dataframe(args.source, row, info)
        states = record.robot_values(np.stack(df["observation.state"]), mapping)
        commands = record.robot_values(np.stack(df["action"]), mapping)
        (fit if n % 4 else validation).append(approach(robot, states, commands))
    if args.verify_only:
        scales = np.array(cfg["action_dynamics"]["servo_kv_scale"])
    else:
        losses = [mean_error(robot, fit, gains * factor) for factor in FACTORS]
        scales = FACTORS[np.argmin(losses, axis=0)]
    print("Joint order (degrees, gripper in percentage points)", *KEYS)
    print("servo_kv_scale", scales.tolist())
    print("Validation episodes", len(validation))
    for name, values in (("baseline", gains), ("fitted", gains * scales)):
        print(name, mean_error(robot, validation, values).round(3))


if __name__ == "__main__":
    main()
