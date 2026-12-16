"""Screen recorded pawn moves with MuJoCo physics before rendering any videos."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

import sim_record as record
from sim import KEYS, MujocoRobot, square_to_world_xyz


def screen_move(robot, task, commands, *, on_frame=None, on_contact_step=None, strict_physics=False):
    match = re.fullmatch(r"move the white pawn from ([a-h]2) to ([a-h][34])", task)
    if not match:
        raise ValueError(f"Unsupported task: {task!r}")
    start, end = match.groups()
    board = robot.camera_cfg["board"]
    pawn = robot.data.body(f"w_pawn_{start}")
    others = [i for i in range(robot.model.nbody)
              if i != pawn.id and robot.model.body(i).name.startswith(("w_", "b_"))]
    initial = robot.data.xpos[others].copy()
    start_xyz = square_to_world_xyz(start, board)
    goal = square_to_world_xyz(end, board)
    half = board["square_size"] / 2
    on_start = np.max(np.abs(pawn.xpos[:2] - start_xyz[:2])) < half
    peak = pawn.xpos[2]
    # A piece can sink into the board and spring back between two video frames.
    # Inspect the actual collision pairs at the solver frequency, including the target.
    model, data = robot.model, robot.data
    other_geom = np.isin(model.geom_bodyid, others)
    piece_geom = other_geom | (model.geom_bodyid == pawn.id)
    # The back of the gripper can hit a tall piece even if both pads clear it.
    arm = np.array(["_collision_" in model.geom(i).name for i in range(model.ngeom)])
    target_geom = model.geom_bodyid == pawn.id
    left = model.geom("link_6_left_jaw_collision_0").id
    right = model.geom("link_6_right_jaw_collision_0").id
    slab = model.geom("chessboard_slab").id
    penetration = 0.0
    pad_penetration = 0.0
    touched = set()
    contact_parts = set()
    first_contact = None
    max_shift = 0.0
    dt = model.opt.timestep
    hold_steps = best_hold = settled_steps = 0
    upright = np.cos(np.deg2rad(15))

    def observe():
        nonlocal penetration, max_shift, peak, pad_penetration
        nonlocal hold_steps, best_hold, settled_steps, first_contact
        peak = max(peak, pawn.xpos[2])
        shift = data.xpos[others] - initial
        max_shift = max(max_shift, np.sqrt(np.sum(shift * shift, axis=1).max(initial=0)))
        pairs = data.contact.geom
        a, b = pairs[:, 0], pairs[:, 1]
        if on_contact_step is not None:
            on_contact_step(frame, a, b, target_geom, left, right)
        board_hit = ((a == slab) & piece_geom[b]) | ((b == slab) & piece_geom[a])
        penetration = max(penetration, -data.contact.dist[board_hit].min(initial=0.0))
        if strict_physics:
            pad_hit = (((a == left) | (a == right)) & target_geom[b]) | (((b == left) | (b == right)) & target_geom[a])
            pad_penetration = max(pad_penetration, -data.contact.dist[pad_hit].min(initial=0.0))
        # A bounce can reach the lift threshold without a grasp. Require contact
        # with both pads during transport, then support by the board after release.
        contacts = np.concatenate((a[target_geom[b]], b[target_geom[a]]))
        held = pawn.xpos[2] - goal[2] >= 0.010 and left in contacts and right in contacts
        hold_steps = hold_steps + 1 if held else 0
        best_hold = max(best_hold, hold_steps)
        settled = (
            slab in contacts and not arm[contacts].any()
            and pawn.xmat[8] >= upright and abs(pawn.xpos[2] - goal[2]) < 0.003
            and np.max(np.abs(pawn.xpos[:2] - goal[:2])) < half
        )
        settled_steps = settled_steps + 1 if settled else 0
        for part, obj in ((a, b), (b, a)):
            for j in np.flatnonzero(arm[part] & other_geom[obj]):
                if first_contact is None:
                    first_contact = frame
                touched.add(model.body(model.geom_bodyid[obj[j]]).name)
                contact_parts.add(model.geom(part[j]).name)

    initial_time = data.time if strict_physics else 0
    for frame, command in enumerate(commands):
        if on_frame is not None:
            on_frame(frame)
        robot.send_action(dict(zip(KEYS, command.tolist(), strict=True)), on_substep=observe)

    delta = pawn.xpos - goal
    shift = np.linalg.norm(robot.data.xpos[others] - initial, axis=1).max(initial=0)
    checks = {
        "start": on_start,
        "lift": peak - goal[2] >= 0.010,
        "grasp": best_hold * dt >= 0.040,
        "release": settled_steps * dt >= 0.100,
        "square": np.max(np.abs(delta[:2])) < half,
        "height": abs(delta[2]) < 0.003,
        "upright": pawn.xmat[8] >= upright,
        "neighbors": max_shift < 0.005,
        "board_penetration": penetration < 0.001,
        "unintended_contact": not touched,
    }
    if strict_physics:
        checks["pad_penetration"] = pad_penetration < 0.001
        checks["physics_clock"] = np.isclose(data.time - initial_time, len(commands) * robot.steps * dt, atol=1e-7)
    return {
        "move": f"{start}-{end}",
        "passed": all(checks.values()),
        "failed_checks": " ".join(k for k, ok in checks.items() if not ok),
        "lift_mm": round((peak - goal[2]) * 1000, 2),
        "max_grasp_ms": round(best_hold * dt * 1000, 2),
        "final_support_ms": round(settled_steps * dt * 1000, 2),
        "target_error_mm": round(np.linalg.norm(delta[:2]) * 1000, 2),
        "other_shift_mm": round(shift * 1000, 2),
        "max_other_shift_mm": round(max_shift * 1000, 3),
        "max_penetration_mm": round(penetration * 1000, 3),
        "touched_others": " ".join(sorted(touched)),
        "contact_parts": " ".join(sorted(contact_parts)),
        "first_contact_frame": first_contact,
        **({"max_pad_penetration_mm": round(pad_penetration * 1000, 3)} if strict_physics else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--camera-config", type=Path, default=record.DEFAULT_CAMERA_CONFIG)
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info, episodes, tasks = record.load_reference_metadata(args.source)
    mapping = record.replay_mapping(args.source, info)
    selected = record.parse_episode_selection(args.episodes, episodes["episode_index"].tolist())
    robot = MujocoRobot(record.DEFAULT_SCENE, fps=info["fps"], config_path=record.DEFAULT_CONFIG,
                        camera_config=record.replay_camera_config(args.source, args.camera_config))
    passed = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        for i, idx in enumerate(selected):
            row = episodes[episodes.episode_index == idx].iloc[0]
            data = record.load_episode_dataframe(args.source, row, info)
            task_id, = data.task_index.unique()
            states = record.robot_values(np.stack(data["observation.state"]), mapping)
            image = None
            if robot.camera_cfg["board"].get("initial_layout") != "standard":
                image = record._read_episode_scene_frame0(args.source, row, info)
                if image is None:
                    raise ValueError(f"Missing initial scene image for episode {idx}")
            record._apply_initial_episode_state(robot, idx, states[0], image)
            result = {"episode": idx, "frames": len(states), **screen_move(robot, tasks[task_id], states)}
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            f.flush()
            if result["passed"]:
                passed.append(idx)
            print(f"{i + 1}/{len(selected)}: episode {idx} {result['failed_checks'] or 'OK'}", flush=True)
    print(f"{len(passed)}/{len(selected)} candidates:", *passed)


if __name__ == "__main__":
    main()
