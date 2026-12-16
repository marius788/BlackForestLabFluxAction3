"""Measure paired V2 gripper trajectories and physical moves without a renderer."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sim_record as record
from check_pawn_replays import screen_move
from gripper_replay import MODES, TRAIN_EPISODES, camera_config, prepare_replay
from sim import MujocoRobot

SPEEDS = {"fast": 1.1, "slow": 0.9}
REPRESENTATIVES = (46, 21, 2)


def hold_bounds(state):
    indices = np.flatnonzero(state < 25)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    longest = max(runs, key=len)
    if len(longest) < 8:
        raise ValueError("Missing sustained closure in real state")
    return int(longest[0]), int(longest[-1]) + 1


def transition_metrics(action, state, start, stop):
    """Half-excursion timing and peak one-frame speed, for grasp and release."""
    result = {}
    for name, event, sign in (("close", start, -1), ("open", stop, 1)):
        lo = max(event - 15, 0)
        hi = min(event + 16, len(state))
        t = np.arange(lo, hi) / 30
        crossing = []
        for series in (action, state):
            y = series[lo:hi] * sign
            middle = (np.median(y[:3]) + np.median(y[-3:])) / 2
            hit = np.flatnonzero(y >= middle)
            if len(hit) and hit[0]:
                j = hit[0]
                crossing.append(np.interp(middle, y[j - 1 : j + 1], t[j - 1 : j + 1]))
            else:
                crossing.append(np.nan)
        result[name + "_delay_ms"] = float((crossing[1] - crossing[0]) * 1000)
        result[name + "_speed_pp_s"] = float(np.max(sign * np.diff(state[lo:hi])) * 30)
        result[name + "_action_speed_pp_s"] = float(np.max(sign * np.diff(action[lo:hi])) * 30)
    return result


def compare_row(action, state, real_action, real_state):
    start, stop = hold_bounds(real_state)
    quarter = (stop - start) // 4
    hold = slice(start + quarter, stop - quarter)
    return dict(
        action_pp=float(np.median(action[hold])),
        state_pp=float(np.median(state[hold])),
        action_error_pp=float(np.median(action[hold] - real_action[hold])),
        state_error_pp=float(np.median(state[hold] - real_state[hold])),
        action_mae_pp=float(np.mean(np.abs(action - real_action))),
        state_mae_pp=float(np.mean(np.abs(state - real_state))),
        pre_state_pp=float(np.median(state[max(0, start - 15) : start])),
        post_state_pp=float(np.median(state[stop : stop + 15])),
        **transition_metrics(action, state, start, stop),
    )


def trace_move(robot, task, replay):
    n = len(replay.commands)
    states = np.empty((n, 6))
    force = np.zeros((n, 2))
    depth = np.zeros(n)
    actuator = np.zeros(n)
    dual = np.zeros(n)
    jaw_gap = np.zeros(n)
    height = np.full(n, np.nan)
    parts = Counter()
    wrench = np.empty(6)
    model, data = robot.model, robot.data
    left_q = data.joint("left_jaw_slide_joint").qpos
    right_q = data.joint("right_jaw_slide_joint").qpos

    def contacts(i, a, b, target, left, right):
        actuator[i] = max(actuator[i], abs(data.actuator_force[-1]))
        both = []
        contact_heights = []
        for side, pad in enumerate((left, right)):
            hits = np.flatnonzero(((a == pad) & target[b]) | ((b == pad) & target[a]))
            normal_sum = 0.0
            for j in hits:
                mujoco.mj_contactForce(model, data, j, wrench)
                normal_sum += wrench[0]
                if wrench[0] > 0:
                    geom = b[j] if a[j] == pad else a[j]
                    parts[model.geom(geom).name.rsplit("_", 1)[-1]] += 1
                    pawn = model.geom_bodyid[geom]
                    up = data.xmat[pawn].reshape(3, 3)[:, 2]
                    contact_heights.append((data.contact[j].pos - data.xpos[pawn]) @ up * 1000)
                depth[i] = max(depth[i], -data.contact[j].dist * 1000)
            force[i, side] = max(force[i, side], normal_sum)
            both.append(normal_sum > 0)
        if all(both):
            dual[i] += 1
            height[i] = np.mean(contact_heights)

    def observe(i):
        states[i] = robot.from_sim(data.qpos[robot.qpos])
        jaw_gap[i] = (left_q[0] + right_q[0]) * 1000

    result = screen_move(
        robot, task, replay.commands, on_frame=observe, on_contact_step=contacts, strict_physics=True
    )
    result.update(
        pad_depth_mm=float(depth.max()),
        pad_peak_n=float(force.max()),
        actuator_peak_n=float(actuator.max()),
        contact_geoms=dict(parts),
    )
    return result, states, force, dual / robot.steps, depth, actuator, jaw_gap, height


def saved_baseline(root, plan, samples):
    """Join closed frame shards to the baseline run's ordered screen plan."""
    shards = []
    for path in sorted((root / "data").rglob("*.parquet")):
        try:
            shards.append(pq.read_table(path).to_pandas())
        except (OSError, pa.ArrowInvalid) as exc:
            print(f"Skipping unreadable live shard {path.name}: {exc}", flush=True)
    accepted = [row for row in plan if row["passed"] == "True"]
    if not shards:
        return
    for index, frames in pd.concat(shards).groupby("episode_index"):
        item = accepted[int(index)]
        idx = int(item["episode"])
        frames = frames.sort_values("frame_index")
        if len(frames) < int(item["frames"]):
            continue  # The final frames can reside in the active shard.
        episode, mapping = samples[idx]
        reference = prepare_replay(episode, mapping, "state", SPEEDS[item["variant"]])
        if len(frames) != len(reference.state) or len(frames) != int(item["frames"]):
            raise ValueError(f"Ambiguous synthetic episode {index}")
        if not np.allclose(frames.timestamp, np.arange(len(frames)) / 30, atol=1e-5, rtol=0):
            raise ValueError(f"Incorrect frame clock in synthetic episode {index}")
        action = np.stack(frames.action)[:, -1]
        state = np.stack(frames["observation.state"])[:, -1]
        yield dict(
            episode=idx,
            mode="saved",
            variant=item["variant"],
            **compare_row(action, state, 100 - reference.action[:, -1], 100 - reference.state[:, -1]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=record.GDRIVE_OUT_DIR / "nexarm_chess_v2_so101")
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Use six training moves at each speed")
    parser.add_argument("--recorded-only", action="store_true")
    parser.add_argument(
        "--interventions", action="store_true", help="Isolate contact geometry and force on three moves"
    )
    parser.add_argument("--compare-detail", action="store_true", help="Include the CAD contact profile")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--episodes", type=int, nargs="+", help="Subset of the baseline training screen plan")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    info, eps, tasks = record.load_reference_metadata(args.source)
    eps = eps.set_index("episode_index", drop=False)
    mapping = record.replay_mapping(args.source, info)
    if info["fps"] != 30 or mapping is None or (mapping.scale[-1], mapping.offset[-1]) != (-1, 100):
        parser.error("Expected V2 SO-101 data at 30 Hz")
    with (args.baseline_run / "screen.csv").open(encoding="utf-8", newline="") as file:
        plan = list(csv.DictReader(file))
    if any(int(row["episode"]) not in TRAIN_EPISODES for row in plan):
        raise ValueError("Baseline plan contains a reserved source")
    samples = {}
    results = []
    for idx in TRAIN_EPISODES:
        frame = record.load_episode_dataframe(args.source, eps.loc[idx], info)
        if not np.allclose(frame.timestamp, np.arange(len(frame)) / 30, atol=1e-5, rtol=0):
            raise ValueError(f"Incorrect frame clock in real episode {idx}")
        samples[idx] = (frame, mapping)
        action, state = np.stack(frame.action)[:, -1], np.stack(frame["observation.state"])[:, -1]
        (task_id,) = frame.task_index.unique()
        results.append(
            dict(
                episode=idx,
                mode="real",
                task=tasks[task_id],
                variant="1.0",
                **compare_row(action, state, action, state),
            )
        )
    results.extend(saved_baseline(args.baseline_run / "sim_variants", plan, samples))
    if not args.recorded_only:
        modes = args.modes
        profiles = {"state" if mode in ("state", "action", "hybrid") else mode for mode in modes}
        if args.compare_detail or args.interventions:
            profiles.add("calibrated")
        if args.interventions:
            profiles.add("state")
        models = {
            mode: MujocoRobot(record.DEFAULT_SCENE, camera_config=camera_config(args.source, mode))
            for mode in sorted(profiles)
        }
        if args.interventions or args.compare_detail:
            detail = record.REPO_ROOT / "config/sim_camera_detail.json"
            cfg = record.replay_camera_config(args.source, detail, drive="action")
            cfg["physics"]["max_step_ms"] = 1
            models["detail"] = MujocoRobot(record.DEFAULT_SCENE, camera_config=cfg)
            modes = (*modes, "detail")
        if args.interventions:
            modes = ("state", "calibrated", "detail", "no_target_arm_contact", "half_force")
        selected = [int(row["episode"]) for row in plan]
        if args.episodes is not None:
            if not set(args.episodes) <= set(selected) or len(set(args.episodes)) != len(args.episodes):
                parser.error("--episodes needs distinct training sources from the baseline screen plan")
            selected = args.episodes
        elif args.interventions:
            selected = REPRESENTATIVES
        elif args.pilot:
            selected = [46, 21, 2, 47, 22, 8]
        traces = {}
        for idx in selected:
            frame, _ = samples[idx]
            (task_id,) = frame.task_index.unique()
            for variant, speed in SPEEDS.items():
                for mode in modes:
                    drive = mode if mode in MODES else "calibrated"
                    replay = prepare_replay(frame, mapping, drive, speed)
                    profile = "state" if mode in ("state", "action", "hybrid") else drive
                    robot = models["detail" if mode == "detail" else profile]
                    record._apply_initial_episode_state(robot, idx, replay.state[0])
                    model = robot.model
                    target = model.geom_bodyid == model.body("w_pawn_" + tasks[task_id].split()[-3]).id
                    original = model.geom_contype[target].copy(), model.geom_conaffinity[target].copy()
                    cap = model.actuator_forcerange[-1].copy()
                    if mode == "no_target_arm_contact":
                        # Preserve pawn-to-board and pawn-to-piece collisions (bit 2).
                        model.geom_contype[target] = 16
                        model.geom_conaffinity[target] = 2
                    if mode == "half_force":
                        model.actuator_forcerange[-1] *= 0.5
                    try:
                        result, states, force, dual, depth, actuator, gap, height = trace_move(
                            robot, tasks[task_id], replay
                        )
                    finally:
                        model.geom_contype[target], model.geom_conaffinity[target] = original
                        model.actuator_forcerange[-1] = cap
                    real_action, real_state = 100 - replay.action[:, -1], 100 - replay.state[:, -1]
                    action = [100 - robot.from_sim(robot.to_sim(command))[-1] for command in replay.commands]
                    state = 100 - states[:, -1]
                    start, stop = hold_bounds(real_state)
                    q = (stop - start) // 4
                    hold = slice(start + q, stop - q)
                    contact_z = height[hold]
                    result.update(
                        hold_dual_pct=float(dual[hold].mean() * 100),
                        hold_pad_n=float(np.median(force[hold])),
                        hold_depth_mm=float(np.median(depth[hold])),
                        hold_actuator_n=float(np.median(actuator[hold])),
                        hold_jaw_gap_mm=float(np.median(gap[hold])),
                        hold_contact_z_mm=float(np.nanmedian(contact_z))
                        if np.isfinite(contact_z).any()
                        else None,
                        arm_state_mae_deg=float(np.abs(states[:, :5] - replay.state[:, :5]).mean()),
                    )
                    results.append(
                        dict(
                            episode=idx,
                            task=tasks[task_id],
                            mode=mode,
                            variant=variant,
                            **result,
                            **compare_row(np.asarray(action), state, real_action, real_state),
                        )
                    )
                    if idx in REPRESENTATIVES:
                        name = f"{idx}_{variant}_{mode}"
                        traces[name] = np.column_stack(
                            (
                                replay.source_frames,
                                real_action,
                                real_state,
                                action,
                                state,
                                force,
                                dual,
                                depth,
                                actuator,
                                gap,
                                height,
                            )
                        )
            print(f"{idx}: paired physics complete", flush=True)
            (args.out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        np.savez_compressed(args.out / "trajectories.npz", **traces)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for mode in dict.fromkeys(row["mode"] for row in results):
        rows = [row for row in results if row["mode"] == mode]
        cols = ("action_pp", "state_pp", "action_error_pp", "state_error_pp", "state_mae_pp",
                "open_delay_ms", "close_delay_ms")
        passed = sum(row["passed"] for row in rows) if "passed" in rows[0] else "-"
        print(mode, len(rows), passed, {k: round(float(np.nanmedian([r[k] for r in rows])), 3) for k in cols},
              flush=True)


if __name__ == "__main__":
    main()
