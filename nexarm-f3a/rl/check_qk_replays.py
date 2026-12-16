"""Screen all Queens Kiss recordings in the calibrated MuJoCo V3 twin and watch them live.

1. Derives rl/qk_task.json, rl/qk_tracks.npz and config/joint_limits_qk.json directly from the
   recorded Queens Kiss dataset (native NexArm degrees, gripper 0..100).
2. Replays all episodes at 10 Hz through QueensKissEnv (nominal V3 scene, no randomization) and
   saves outputs/rl/qk_replay_report.csv + outputs/rl/qk_v3_camera_check.png (Real vs Sim 640x480
   and 84x84).
3. With --view, opens the interactive 3D MuJoCo viewer on the desktop and plays the episodes live
   so you can watch the Queen grasp, King knock-over, Queen placement on e5 and box toss.

Usage (from repo root or nexarm-f3a/):
    uv run --offline --project nexarm-f3a/plugin --no-sync --with mujoco python nexarm-f3a/rl/check_qk_replays.py --source "F:\\queens kiss\\nexarm_queenskiss_v1" --exclude-episodes 50 80
    uv run --offline --project nexarm-f3a/plugin --no-sync --with mujoco python nexarm-f3a/rl/check_qk_replays.py --view --speed 1.5
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image

RL_DIR = Path(__file__).resolve().parent
REPO_DIR = RL_DIR.parent
for _p in (REPO_DIR, REPO_DIR / "cloud", RL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
from qk_env import (  # noqa: E402
    DETAIL_CAMERA_CONFIG,
    FRAMES_PER_STEP,
    QK_TASK_FILE,
    QK_TRACKS_FILE,
    QueensKissEnv,
    resize_real_frame_84,
)
from rl import queens_kiss as qk_loader  # noqa: E402
from sim import KEYS  # noqa: E402

DEFAULT_QK_SOURCE = Path(r"F:\queens kiss\nexarm_queenskiss_v1")  # = HF ma2435/nexarm_queenskiss_v1 (95 episodes)
JOINT_LIMITS_QK = REPO_DIR / "config" / "joint_limits_qk.json"
ARM_FLOOR = 1.0
GRIPPER_FLOOR = 5.0
HOLD_STEPS = 25


def load_raw_episodes(source: Path) -> list[dict]:
    """Fast Parquet-only loader for 30 Hz state/action per episode (no video decode needed for batch physics)."""
    import pyarrow.parquet as pq

    info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    ep_files = sorted((source / "meta" / "episodes").glob("*/*.parquet"))
    ep_df = pq.read_table(ep_files[0]).to_pandas() if len(ep_files) == 1 else (
        __import__("pandas").concat([pq.read_table(f).to_pandas() for f in ep_files], ignore_index=True)
    )
    ep_df = ep_df.sort_values("episode_index")

    data_files = sorted((source / "data").glob("*/*.parquet"))
    tables = [pq.read_table(f, columns=["episode_index", "frame_index", "observation.state", "action"]).to_pandas()
              for f in data_files]
    df_all = __import__("pandas").concat(tables, ignore_index=True)

    demos = []
    for _, row in ep_df.iterrows():
        idx = int(row["episode_index"])
        sub = df_all[df_all.episode_index == idx].sort_values("frame_index")
        demos.append({
            "episode": idx,
            "state": np.stack(sub["observation.state"].to_numpy()).astype(np.float32),
            "action": np.stack(sub["action"].to_numpy()).astype(np.float32),
        })
    return demos


def build_task_and_limits(demos: list[dict], drive: str = "action", margin: float = 5.0,
                          source_name: str = DEFAULT_QK_SOURCE.name, excluded: list[int] | None = None) -> dict:
    joint_names = [k.removesuffix(".pos") for k in KEYS]
    all_states = np.concatenate([d["state"] for d in demos], axis=0)
    all_actions = np.concatenate([d["action"] for d in demos], axis=0)
    both = np.concatenate([all_states, all_actions], axis=0)

    q01 = np.quantile(both, 0.005, axis=0)
    q99 = np.quantile(both, 0.995, axis=0)
    first_states = np.stack([d["state"][0] for d in demos], axis=0)
    home_pose = np.median(first_states, axis=0)

    limits_payload = {
        "frame": "robot",
        "source_dataset": source_name,
        "excluded_episodes": sorted(excluded or []),
        "quantiles": [0.005, 0.995],
        "joints": {
            name: [round(float(lo), 3), round(float(hi), 3)]
            for name, lo, hi in zip(joint_names, q01, q99, strict=True)
        },
        "start_pose": {
            name: round(float(val), 3)
            for name, val in zip(joint_names, home_pose, strict=True)
        },
        "note": "Queens Kiss robot-frame joint ranges (q0.5..q99.5) and median start pose for client.py & RL.",
    }
    JOINT_LIMITS_QK.parent.mkdir(parents=True, exist_ok=True)
    JOINT_LIMITS_QK.write_text(json.dumps(limits_payload, indent=2) + "\n", encoding="utf-8")

    cmd_low = q01 - margin
    cmd_high = q99 + margin
    cmd_low[5], cmd_high[5] = 0.0, 100.0

    steps_10hz = np.concatenate([np.abs(np.diff(d[drive][::FRAMES_PER_STEP], axis=0)) for d in demos], axis=0)
    max_delta = np.maximum(np.percentile(steps_10hz, 99.5, axis=0), [ARM_FLOOR] * 5 + [GRIPPER_FLOOR])
    clipped = float(np.mean(np.any(steps_10hz > max_delta, axis=1)))
    longest_frames = max(len(d[drive]) for d in demos)
    horizon = math.ceil(longest_frames / FRAMES_PER_STEP) + HOLD_STEPS

    # Estimate canonical phase-1 -> phase-2 transition step (first gripper release after Queen grasp, around step 95..115)
    split_steps = []
    for d in demos:
        g = d[drive][::FRAMES_PER_STEP, 5]
        closed = np.flatnonzero(g >= 45.0)
        if len(closed):
            first_close = int(closed[0])
            reopen = np.flatnonzero(g[first_close + 5 :] < 40.0)
            if len(reopen):
                split_steps.append(first_close + 5 + int(reopen[0]))
    median_split = int(np.median(split_steps)) if split_steps else 105

    task = {
        "task_name": "queens_kiss",
        "instruction": qk_loader.TASK,
        "dataset": source_name,
        "dynamics": drive,
        "control_hz": 10,
        "joints": joint_names,
        "max_delta": [round(float(v), 3) for v in max_delta],
        "cmd_low": [round(float(v), 2) for v in cmd_low],
        "cmd_high": [round(float(v), 2) for v in cmd_high],
        "home_pose": [round(float(v), 2) for v in home_pose],
        "start_poses": [np.round(d["state"][0], 2).tolist() for d in demos],
        "horizon": horizon,
        "phase2_split_step": median_split,
        "demo_steps_clipped": round(clipped, 4),
        "demo_episodes": [d["episode"] for d in demos],
        "excluded_episodes": sorted(excluded or []),
    }
    QK_TASK_FILE.write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")
    return task


def replay_one(env: QueensKissEnv, demo: dict, drive: str) -> dict:
    commands = demo[drive]
    env.randomize = False
    env.reset(start_state=commands[0], queen_offset=(0.0, 0.0), king_offset=(0.0, 0.0))
    clipped = 0
    done = False
    info = {}
    while not done:
        k = min(FRAMES_PER_STEP * (env.t + 1), len(commands) - 1)
        raw = (commands[k] - env.cmd) / env.max_delta
        clipped += int(np.any(np.abs(raw) > 1.0))
        act = np.clip(raw, -1.0, 1.0)
        _, _, done, info = env.step(act)
    res = env.checker.result() if info.get("physics_stable", True) else {
        "passed": False, "phase1_passed": False, "failed_checks": "physics_stable",
        "queen_lift_mm": 0.0, "king_lift_mm": 0.0, "queen_e5_error_mm": 999.0,
        "king_box_xy_mm": 999.0, "king_final_mm": [0.0, 0.0, 0.0],
        "bystander_shift_mm": 0.0, "penetration_mm": 0.0,
    }
    return {
        "episode": demo["episode"],
        "frames_30hz": len(commands),
        "passed": int(res["passed"]),
        "phase1_passed": int(res["phase1_passed"]),
        "failed_checks": res["failed_checks"],
        "return": round(env.ret, 3),
        "clipped_steps": clipped,
        **{k: v for k, v in res.items() if k not in ("passed", "phase1_passed", "failed_checks")},
    }


def _worker(task_file: str, chunk: list[dict], drive: str) -> list[dict]:
    env = QueensKissEnv(task_file=Path(task_file), randomize=False, render_images=False)
    try:
        return [replay_one(env, d, drive) for d in chunk]
    finally:
        env.close()


def save_camera_comparison(source: Path, demo0: dict, out_path: Path) -> None:
    """Save side-by-side Real vs Sim V3 comparison (640x480 and 84x84) on Episode 0 frame 0."""
    dataset, _ = qk_loader.load_recordings(source)
    sample = dataset[0]
    real_s = (sample["observation.images.scene"].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    real_w = (sample["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

    env640 = QueensKissEnv(task_file=QK_TASK_FILE, randomize=False, render_images=False)
    env640.robot.connect()
    env640.reset(start_state=demo0["state"][0], queen_offset=(0.0, 0.0), king_offset=(0.0, 0.0))
    sim_full = env640.robot.get_observation()
    sim_s640, sim_w640 = sim_full["scene"], sim_full["wrist"]
    env640.robot.disconnect()
    env640.close()

    env = QueensKissEnv(task_file=QK_TASK_FILE, randomize=False, render_images=True)
    obs = env.reset(start_state=demo0["state"][0], queen_offset=(0.0, 0.0), king_offset=(0.0, 0.0))
    sim_s84 = obs["img"][:3].transpose(1, 2, 0)
    sim_w84 = obs["img"][3:].transpose(1, 2, 0)
    real_s84 = resize_real_frame_84(real_s)
    real_w84 = resize_real_frame_84(real_w)
    env.close()

    def upsample(im84):
        return cv2.resize(im84, (320, 240), interpolation=cv2.INTER_NEAREST)

    top_row = np.hstack([real_s, sim_s640])
    mid_row = np.hstack([real_w, sim_w640])
    bot_row = np.hstack([upsample(real_s84), upsample(sim_s84), upsample(real_w84), upsample(sim_w84)])
    canvas = np.vstack([top_row, mid_row, bot_row])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)


def watch_live(demos: list[dict], drive: str, episodes: list[int], speed: float) -> None:
    """Open the interactive 3D MuJoCo desktop viewer and replay episodes live."""
    from mujoco import viewer

    env = QueensKissEnv(task_file=QK_TASK_FILE, randomize=False, render_images=False)
    m, d = env.robot.model, env.robot.data
    step_dt = (FRAMES_PER_STEP / 30.0) / max(speed, 0.1)

    print(f"Live V3 Viewer gestartet ({len(episodes)} Episoden, {speed:.1f}x Tempo). Fenster schliessen zum Beenden.", flush=True)
    with viewer.launch_passive(m, d) as handle:
        # Frame the whole V3 table + board + red collection box nicely
        handle.cam.lookat[:] = [-0.08, -0.26, 0.05]
        handle.cam.distance = 0.72
        handle.cam.azimuth = 125.0
        handle.cam.elevation = -34.0

        ep_map = {dm["episode"]: dm for dm in demos}
        for ep_idx in episodes:
            if not handle.is_running():
                break
            demo = ep_map[ep_idx]
            commands = demo[drive]
            env.reset(start_state=commands[0], queen_offset=(0.0, 0.0), king_offset=(0.0, 0.0))
            handle.sync()
            done = False
            info = {}
            while not done and handle.is_running():
                t_start = time.perf_counter()
                k = min(FRAMES_PER_STEP * (env.t + 1), len(commands) - 1)
                act = np.clip((commands[k] - env.cmd) / env.max_delta, -1.0, 1.0)
                _, _, done, info = env.step(act)
                handle.sync()
                rem = step_dt - (time.perf_counter() - t_start)
                if rem > 0:
                    time.sleep(rem)
            res = env.checker.result()
            status = "FULL PASS" if res["passed"] else ("PHASE-1 OK" if res["phase1_passed"] else "FAIL")
            print(
                f"  Ep {ep_idx:02d}: {status:10s} | Queen->e5 err {res['queen_e5_error_mm']:4.1f} mm | "
                f"King final {res['king_final_mm']} mm | failed: {res['failed_checks'] or '-'}",
                flush=True,
            )
            time.sleep(0.4)
    env.close()


def watch_expert(episodes: list[int] | None, speed: float) -> None:
    """Open the interactive 3D MuJoCo viewer and run Phase-1 tracks + Phase-2 closed-loop IK expert."""
    from mujoco import viewer
    from qk_expert import QKScriptedExpert, QKTracks

    tracks = QKTracks()
    env = QueensKissEnv(task_file=QK_TASK_FILE, randomize=False, render_images=False)
    expert = QKScriptedExpert(env, tracks=tracks)
    m, d = env.robot.model, env.robot.data
    step_dt = (FRAMES_PER_STEP / 30.0) / max(speed, 0.1)

    if episodes:
        ep_to_ti = {ep: ti for ti, ep in enumerate(tracks.episodes)}
        selected = [(ep, ep_to_ti[ep]) for ep in episodes if ep in ep_to_ti]
        if not selected:
            print(f"Keine der Episoden {episodes} in qk_tracks.npz ({tracks.episodes}).", flush=True)
            env.close()
            return
    else:
        selected = [(ep, ti) for ti, ep in enumerate(tracks.episodes)]

    print(
        f"Live V3 Closed-Loop Expert Viewer gestartet ({len(selected)} Bahnen, {speed:.1f}x Tempo). "
        "Fenster schliessen zum Beenden.",
        flush=True,
    )
    with viewer.launch_passive(m, d) as handle:
        handle.cam.lookat[:] = [-0.08, -0.26, 0.05]
        handle.cam.distance = 0.72
        handle.cam.azimuth = 125.0
        handle.cam.elevation = -34.0

        for ep_idx, ti in selected:
            if not handle.is_running():
                break
            env.reset(start_state=tracks.tracks[ti][0], queen_offset=(0.0, 0.0), king_offset=(0.0, 0.0))
            expert.reset(track=ti)
            handle.sync()
            done = False
            while not done and handle.is_running():
                t_start = time.perf_counter()
                act = expert.action(noise_scale=0.0)
                _, _, done, _ = env.step(act)
                handle.sync()
                rem = step_dt - (time.perf_counter() - t_start)
                if rem > 0:
                    time.sleep(rem)
            res = env.checker.result()
            status = "FULL PASS" if res["passed"] else ("PHASE-1 OK" if res["phase1_passed"] else "FAIL")
            extra = f" | abort: {expert.abort_reason}" if expert.abort_reason else ""
            print(
                f"  Ep {ep_idx:02d}: {status:10s} | Queen->e5 err {res['queen_e5_error_mm']:4.1f} mm | "
                f"King final {res['king_final_mm']} mm | failed: {res['failed_checks'] or '-'}{extra}",
                flush=True,
            )
            time.sleep(0.4)
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_QK_SOURCE)
    parser.add_argument("--drive", choices=("action", "state"), default="action")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--episodes", type=int, nargs="+", help="Specific episodes to check/watch")
    parser.add_argument("--exclude-episodes", type=int, nargs="+", default=[],
                        help="Episodes left out of the task derivation and the tracks (e.g. incomplete or repeated takes)")
    parser.add_argument("--view", action="store_true", help="Open interactive 3D MuJoCo viewer to watch live")
    parser.add_argument("--expert", action="store_true", help="With --view: use Phase-2 closed-loop IK expert instead of blind open-loop")
    parser.add_argument("--open-loop", action="store_true", help="With --view: force blind open-loop replay (overrides --expert)")
    parser.add_argument("--speed", type=float, default=1.5, help="Playback speed multiplier for --view")
    parser.add_argument("--skip-camera-sheet", action="store_true")
    args = parser.parse_args()

    if args.view and args.expert and not args.open_loop:
        watch_expert(args.episodes, args.speed)
        return

    t0 = time.time()
    demos = load_raw_episodes(args.source)
    excluded = sorted(set(args.exclude_episodes))
    unknown = sorted(set(excluded) - {d["episode"] for d in demos})
    if unknown:
        parser.error(f"--exclude-episodes: {unknown} not in {args.source.name}")
    demos = [d for d in demos if d["episode"] not in set(excluded)]
    if not QK_TASK_FILE.is_file() or not args.view:
        task = build_task_and_limits(demos, drive=args.drive, source_name=args.source.name, excluded=excluded)
        print(
            f"Abgeleitet: {len(demos)} Episoden (ohne {excluded or '-'}) -> horizon={task['horizon']} (10 Hz), "
            f"phase2_split={task['phase2_split_step']}, max_delta={task['max_delta']}",
            flush=True,
        )

    selected_ids = args.episodes if args.episodes else [d["episode"] for d in demos]
    if args.view:
        watch_live(demos, args.drive, selected_ids, args.speed)
        return

    selected = [d for d in demos if d["episode"] in set(selected_ids)]
    chunks = [selected[i :: args.workers] for i in range(args.workers)]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(_worker, str(QK_TASK_FILE), c, args.drive) for c in chunks if c]
        rows = sorted((r for f in futs for r in f.result()), key=lambda r: r["episode"])

    full_pass = [r["episode"] for r in rows if r["passed"]]
    p1_pass = [r["episode"] for r in rows if r["phase1_passed"]]

    # Update qk_task.json & export qk_tracks.npz (keeping all Phase-1-passing trajectories + flag for full pass)
    task = json.loads(QK_TASK_FILE.read_text(encoding="utf-8"))
    task["demo_episodes_full_passed"] = full_pass
    task["demo_episodes_phase1_passed"] = p1_pass
    QK_TASK_FILE.write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")

    track_ids = p1_pass if p1_pass else [d["episode"] for d in demos]
    keep_demos = [d for d in demos if d["episode"] in set(track_ids)]
    cmds = [d[args.drive].astype(np.float32) for d in keep_demos]
    lengths = np.array([len(c) for c in cmds], dtype=np.int32)
    np.savez_compressed(
        QK_TRACKS_FILE,
        commands=np.concatenate(cmds, axis=0),
        length=lengths,
        offset=np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int32),
        episode=np.array([d["episode"] for d in keep_demos], dtype=np.int32),
        full_passed=np.array([int(d["episode"] in set(full_pass)) for d in keep_demos], dtype=np.int32),
        drive=args.drive,
    )

    out_dir = common.OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    report_csv = out_dir / "qk_replay_report.csv"
    with report_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter
    fail_counts = Counter(chk for r in rows for chk in r["failed_checks"].split())
    print(f"\n=== Queens Kiss V3 Replay Check ({args.drive}, {time.time() - t0:.1f} s) ===", flush=True)
    print(f"  Phase 1 bestanden (Dame d5 -> Koenig umstossen -> Dame steht auf e5): {len(p1_pass)}/{len(rows)}", flush=True)
    print(f"  Komplett Open-Loop bestanden (inkl. blinder Koenigswurf in rote Box): {len(full_pass)}/{len(rows)}", flush=True)
    print(f"  Haeufigste fehlende Checks: {dict(fail_counts.most_common())}", flush=True)
    print(f"  CSV-Report: {report_csv}", flush=True)
    print(f"  Tracks:     {QK_TRACKS_FILE} ({len(keep_demos)} Bahnen)", flush=True)

    if not args.skip_camera_sheet:
        cam_png = out_dir / "qk_v3_camera_check.png"
        save_camera_comparison(args.source, demos[0], cam_png)
        print(f"  Kamera-Check (Real vs V3 640x480 & 84x84): {cam_png}", flush=True)


if __name__ == "__main__":
    main()
