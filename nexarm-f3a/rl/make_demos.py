"""Turn the real teleoperation recordings into RL demonstrations in the course format.

1. Derive the task parameters from the 66 physics-checked training episodes and write
   rl/pawn_task.json: step size per joint (max_delta), command limits (= the client's range
   guard), start poses per move, episode length.
2. Replay every demo through PawnMoveEnv at 10 Hz (no randomization) and keep the ones that
   still pass all ten checks.
3. Replay each passing demo again: once clean, and --copies times with Gaussian noise on the
   executed actions and domain randomization without pawn/board offsets (DART, Laskey et al.
   2017; the blind tracking expert cannot react to offsets anyway). The label stays the
   clean tracking action back to the demo trajectory, so behaviour cloning also learns how to
   correct small errors instead of only seeing perfect paths. Same split as the course data:
   a = executed (noisy) action for the replay buffer, a_clean = expert action for BC.
4. Write outputs/rl/demos.npz with n-step transitions exactly like lab12_util.collect_demos does,
   so lab12_util.train_offpolicy loads them unchanged, plus outputs/rl/demos_report.csv.
   Extra arrays: src (recording id) and copy (0 = clean) per transition, for a leak-free split.

Usage (in nexarm-f3a/):
    uv run --project plugin --with mujoco python rl/make_demos.py
    uv run --project plugin --with mujoco python rl/make_demos.py --drive state --screen-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import time
from pathlib import Path

import common
import numpy as np
from move_checker import parse_task
from replay import fold_episode

ARM_FLOOR = 1.0      # smallest allowed step per 10 Hz control step, degrees
GRIPPER_FLOOR = 5.0  # gripper percent points
HOLD_STEPS = 30      # 3 s after the longest demo to release and stand still
NOISE_LEVELS = (0.1, 0.2, 0.3, 0.4)   # action noise std of the DART copies, fraction of max_delta


def load_recordings(source: Path, ids: list[int]) -> tuple[dict, list[dict]]:
    import pyarrow.parquet as pq
    import sim_record as record

    info, episodes, tasks = record.load_reference_metadata(source)
    mapping = record.replay_mapping(source, info)
    tables = {}
    demos = []
    for idx in ids:
        row = episodes[episodes.episode_index == idx].iloc[0]
        rel = info["data_path"].format(chunk_index=int(row["data/chunk_index"]),
                                       file_index=int(row["data/file_index"]))
        if rel not in tables:
            tables[rel] = pq.read_table(source / rel).to_pandas()
        df = tables[rel]
        df = df[df.episode_index == idx].sort_values("frame_index")
        start, end = parse_task(tasks[int(df.task_index.iloc[0])])
        demos.append({
            "episode": idx,
            "move": f"{start}-{end}",
            "state": record.robot_values(np.stack(df["observation.state"]), mapping),
            "action": record.robot_values(np.stack(df["action"]), mapping),
        })
    return info, demos


def task_parameters(demos: list[dict], drive: str, limits_file: Path, margin: float) -> dict:
    limits = json.loads(limits_file.read_text(encoding="utf-8"))
    names = list(limits["joints"])
    low = np.array([limits["joints"][n][0] for n in names]) - margin
    high = np.array([limits["joints"][n][1] for n in names]) + margin
    low[5], high[5] = 0.0, 100.0   # the gripper uses its full range
    steps = np.concatenate([np.abs(np.diff(d[drive][::3], axis=0)) for d in demos])
    max_delta = np.maximum(np.percentile(steps, 99.5, axis=0), [ARM_FLOOR] * 5 + [GRIPPER_FLOOR])
    clipped = float(np.mean(np.any(steps > max_delta, axis=1)))
    moves = sorted({d["move"] for d in demos})
    longest = max(len(d[drive]) for d in demos)
    return {
        "dataset": common.DATASET_NAME,
        "dynamics": drive,
        "control_hz": 10,
        "moves": moves,
        "joints": names,
        "max_delta": [round(float(v), 3) for v in max_delta],
        "cmd_low": [round(float(v), 2) for v in low],
        "cmd_high": [round(float(v), 2) for v in high],
        "cmd_limits_note": f"{limits_file.name} +-{margin:g} deg (the range guard of cloud/client.py)",
        "home_pose": [limits["start_pose"][n] for n in names],
        "start_poses": {m: [np.round(d["state"][0], 2).tolist() for d in demos if d["move"] == m]
                        for m in moves},
        "horizon": math.ceil(longest / 3) + HOLD_STEPS,
        "demo_steps_clipped": round(clipped, 4),
        "demo_episodes": [d["episode"] for d in demos],
    }


def replay(env, demo: dict, drive: str, record_transitions: bool, copy: int = 0) -> dict:
    """Play one recording through the environment; actions reproduce its 10 Hz commands.

    copy 0 is the clean replay in the nominal scene. Copy k > 0 runs with domain randomization,
    start noise and action noise of std NOISE_LEVELS[(k - 1) % 4] (fraction of max_delta); its
    rng depends only on (episode, copy), so the export is reproducible.
    """
    commands = demo[drive]
    noise = 0.0 if copy == 0 else NOISE_LEVELS[(copy - 1) % len(NOISE_LEVELS)]
    env.randomize = copy > 0
    env.rng = np.random.default_rng([demo["episode"], copy])
    start = np.asarray(commands[0], dtype=float)
    if copy > 0:
        start = start + np.r_[env.rng.normal(0, env.dr["start_noise_deg"], 5), 0.0]
    obs = env.reset(move=demo["move"], start_state=start, pawn_offset=None if copy else (0.0, 0.0))
    transitions, clean_actions, grasp_offset, clipped = [], [], None, 0
    done = False
    while not done:
        k = min(FRAME_STRIDE * (env.t + 1), len(commands) - 1)
        raw = (commands[k] - env.cmd) / env.max_delta
        clipped += int(np.any(np.abs(raw) > 1))
        clean = np.clip(raw, -1, 1)
        action = clean if noise == 0 else np.clip(clean + env.rng.normal(0, noise, clean.shape), -1, 1)
        nxt, reward, done, info = env.step(action)
        if grasp_offset is None and env.checker.held:
            grasp_offset = (env.robot.data.site_xpos[env._pinch] - env.checker.pawn.xpos).tolist()
        if record_transitions:
            transitions.append((obs, action.astype(np.float32), reward, nxt, done))
            clean_actions.append(clean.astype(np.float32))
        obs = nxt
    return {
        "episode": demo["episode"], "copy": copy, "noise": noise, "move": demo["move"],
        "passed": info["success"], "failed_checks": info["failed_checks"], "return": round(env.ret, 2),
        "clipped_steps": clipped, "grasp_offset": grasp_offset, "transitions": transitions,
        "clean_actions": clean_actions,
    }


FRAME_STRIDE = 3


def _worker(task_file: str, jobs: list[tuple[dict, int]], drive: str, record_transitions: bool) -> list[dict]:
    from pawn_env import DEFAULT_DR, PawnMoveEnv

    # The tracking expert follows the recorded path blindly, so pawn and board offsets would only
    # make copies fail without changing the labels: the copies randomize everything else.
    dr = dict(DEFAULT_DR, pawn_offset_m=0.0, board_offset_m=0.0)
    env = PawnMoveEnv(randomize=False, task_file=Path(task_file), dr=dr)
    return [replay(env, d, drive, record_transitions, copy) for d, copy in jobs]


def replay_all(task_file: Path, demos, drive, record_transitions, workers, copies: int = 0) -> list[dict]:
    jobs = [(d, c) for d in demos for c in range(copies + 1)]
    chunks = [jobs[i::workers] for i in range(workers)]
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_worker, str(task_file), c, drive, record_transitions) for c in chunks if c]
        results = [r for job in futures for r in job.result()]
    return sorted(results, key=lambda r: (r["episode"], r["copy"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=common.DEFAULT_SOURCE)
    parser.add_argument("--episodes", type=int, nargs="+", default=common.DEMO_IDS)
    parser.add_argument("--drive", choices=("action", "state"), default="action",
                        help="replay the recorded leader commands (action, with the calibrated motor "
                             "response) or the measured follower states (state)")
    parser.add_argument("--joint-limits", type=Path, default=common.REPO / "config" / "joint_limits.json")
    parser.add_argument("--margin", type=float, default=5.0, help="same as client.py --range-margin")
    parser.add_argument("--task-out", type=Path, default=common.TASK_FILE)
    parser.add_argument("--out", type=Path, default=common.DEMO_FILE)
    parser.add_argument("--screen-only", action="store_true", help="only report how many demos pass")
    parser.add_argument("--reuse-screen", action="store_true",
                        help="take the passing demos and grasp offset from the existing --task-out")
    parser.add_argument("--copies", type=int, default=8, help="noisy, randomized replays per demo (DART)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-step", type=int, default=3)
    args = parser.parse_args()
    assert not set(args.episodes) & set(common.EVAL_IDS), "evaluation episodes must not become demos"

    t0 = time.time()
    _, demos = load_recordings(args.source, args.episodes)
    if args.reuse_screen:
        task = json.loads(args.task_out.read_text(encoding="utf-8"))
        passed = task["demo_episodes_passed"]
        first = []
        print(f"reusing {args.task_out}: {len(passed)} passing demos", flush=True)
    else:
        task = task_parameters(demos, args.drive, args.joint_limits, args.margin)
        args.task_out.parent.mkdir(parents=True, exist_ok=True)
        args.task_out.write_text(json.dumps(task, indent=1), encoding="utf-8")
        print(f"{len(demos)} recordings, horizon {task['horizon']} steps, max_delta {task['max_delta']}, "
              f"{task['demo_steps_clipped']:.2%} of demo steps faster than max_delta", flush=True)

        # Pass 1: which demos survive the 10 Hz replay, and where does the pinch point sit on the pawn?
        first = replay_all(args.task_out, demos, args.drive, False, args.workers)
        offsets = np.array([r["grasp_offset"] for r in first if r["passed"] and r["grasp_offset"]])
        passed = [r["episode"] for r in first if r["passed"]]
        print(f"pass 1: {len(passed)}/{len(first)} demos pass at 10 Hz ({time.time() - t0:.0f} s)", flush=True)
        for r in first:
            if not r["passed"]:
                print(f"  episode {r['episode']} {r['move']}: {r['failed_checks']}", flush=True)
        if args.screen_only:
            return
        task["grasp_offset"] = np.round(np.median(offsets, axis=0), 4).tolist()
        task["demo_episodes_passed"] = passed
        args.task_out.write_text(json.dumps(task, indent=1), encoding="utf-8")

    # Pass 2: record transitions with the final reward: clean replay + DART copies, keep successes.
    keep = [d for d in demos if d["episode"] in passed]
    second = replay_all(args.task_out, keep, args.drive, True, args.workers, args.copies)
    course = common.load_course()
    rows = {k: [] for k in ("s", "a", "R", "s2", "disc", "d", "a_clean", "src", "copy")}
    n_ok = 0
    for r in second:
        n_ok += int(r["passed"])
        if not r["passed"]:
            if r["copy"] == 0:
                print(f"  episode {r['episode']} changed its result in pass 2: {r['failed_checks']}", flush=True)
            continue
        folded = fold_episode(course, r["transitions"], r, args.gamma, args.n_step)
        assert len(folded) == len(r["clean_actions"])   # one folded sample per step, in order
        for (s, a, R, s2, disc, d), clean in zip(folded, r["clean_actions"]):
            for key, value in zip(rows, (s, a, R, s2, disc, d, clean, r["episode"], r["copy"])):
                rows[key].append(value)
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items() if k not in ("src", "copy")}
    arrays["src"] = np.asarray(rows["src"], dtype=np.int32)
    arrays["copy"] = np.asarray(rows["copy"], dtype=np.int32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays, ok=np.ones(len(arrays["s"]), dtype=bool),
                        n_ep=len(second), n_ok=n_ok, horizon=int(task["horizon"]),
                        replay_version=common.REPLAY_VERSION, randomized=bool(args.copies))
    report = args.out.with_name("demos_report.csv")
    with report.open("w", encoding="utf-8", newline="") as f:
        fields = ["episode", "copy", "noise", "move", "passed", "failed_checks", "return", "clipped_steps"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(first + second)
    for noise in sorted({r["noise"] for r in second}):
        group = [r["passed"] for r in second if r["noise"] == noise]
        print(f"  noise {noise:.1f}: {sum(group)}/{len(group)} replays pass", flush=True)
    print(f"{n_ok} successful replays of {len(keep)} demos, {len(arrays['s'])} transitions -> {args.out}",
          flush=True)
    print(f"task -> {args.task_out}, report -> {report}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
