"""Collect Queens Kiss vision demonstrations with the two-phase scripted expert (Lab 12 recipe).

Like lab12_vision.collect_image_demos: the expert reads the simulator (track replay + King pose + IK),
the cache stores only what the policy sees, obs = {"img": (6, 84, 84) uint8, "prop": (13,) / (19,)}.
DART: `act` is the executed noisy action (critic replay), `clean` the noise-free label (BC).
All episodes are kept (failures teach the critic), except physically unstable ones.

    --kind sac       QueensKissEnv, action = command step            -> outputs/rl/qk_demos_vision.npz
    --kind residual  ResidualQueensKissEnv, action = residual that reproduces the expert's step
                                                                     -> outputs/rl/qk_demos_residual.npz

Before the first collection the tracks are screened once (nominal scene, no noise, phase 1 only):
tracks whose replay does not pass phase 1 are not used (outputs/rl/qk_track_screen.json).

GPU node (MUJOCO_GL=egl, one EGL context per worker process):
    MUJOCO_GL=egl python rl/qk_collect_demos.py --kind sac --n-success 80 --workers 24
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import common
import numpy as np

SCREEN_FILE = common.OUT_DIR / "qk_track_screen.json"
DEMO_FILES = {"sac": common.OUT_DIR / "qk_demos_vision.npz", "residual": common.OUT_DIR / "qk_demos_residual.npz"}
DEMO_VERSION = 1

_W: dict = {}


# ------------------------------------------------------------------------------------------ screening
def _screen_one(ti: int) -> tuple[int, bool]:
    from qk_env import QueensKissEnv
    from qk_expert import QKScriptedExpert, QKTracks

    tracks = QKTracks()
    env = QueensKissEnv(randomize=False, render_images=False, seed=0)
    try:
        env.reset(start_state=tracks.tracks[ti][0], queen_offset=(0.0, 0.0), king_offset=(0.0, 0.0))
        ex = QKScriptedExpert(env, tracks)
        ex.reset(ti)
        ok = False
        for _ in range(tracks.release[ti] + QKScriptedExpert.RELEASE_HOLD + 1):
            _, _, done, info = env.step(ex.action(0.0))
            ok = ok or bool(info["phase1_success"])
            if done:
                break
        return ti, ok
    finally:
        env.close()


def track_ids(workers: int = 8, refresh: bool = False) -> list[int]:
    """Indices of rl/qk_tracks.npz whose replay passes phase 1 in V3 (cached screen)."""
    from qk_env import QK_TRACKS_FILE

    stamp = os.path.getmtime(QK_TRACKS_FILE)
    if SCREEN_FILE.is_file() and not refresh:
        data = json.loads(SCREEN_FILE.read_text(encoding="utf-8"))
        if abs(data.get("tracks_mtime", 0) - stamp) < 1e-3:
            return data["phase1_ok"]
    from qk_expert import QKTracks

    n = len(QKTracks())
    with mp.get_context("spawn").Pool(min(workers, n)) as pool:
        res = dict(pool.map(_screen_one, range(n)))
    ok = [i for i in range(n) if res[i]]
    SCREEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCREEN_FILE.write_text(json.dumps({"tracks_mtime": stamp, "phase1_ok": ok,
                                       "phase1_failed": [i for i in range(n) if not res[i]]}, indent=1),
                           encoding="utf-8")
    print(f"track screen: {len(ok)}/{n} tracks pass phase 1 -> {SCREEN_FILE}", flush=True)
    return ok


# ------------------------------------------------------------------------------------------ workers
def _init_worker(kind: str, ids: list[int], noise: float, base_seed: int, randomize: bool,
                 scene: str = "default") -> None:
    import torch

    torch.set_num_threads(1)
    from qk_env import DR_SCENES
    from qk_expert import QKScriptedExpert, QKTracks

    dr = DR_SCENES[scene]
    tracks = QKTracks()
    if kind == "residual":
        from qk_residual_env import ResidualQueensKissEnv
        env = ResidualQueensKissEnv(randomize=randomize, tracks=tracks, track_ids=ids, dr=dr)
        inner = env.env
    else:
        from qk_env import QueensKissEnv
        env = QueensKissEnv(randomize=randomize, dr=dr)
        inner = env
    _W.update(kind=kind, env=env, inner=inner, expert=QKScriptedExpert(inner, tracks, ids), noise=noise,
              base_seed=base_seed)


def run_episode(ep: int) -> dict:
    """One expert episode with the per-episode RNG [base_seed, ep] (reproducible)."""
    env, inner, ex, noise = _W["env"], _W["inner"], _W["expert"], _W["noise"]
    inner.rng = np.random.default_rng([_W["base_seed"], ep])
    o = env.reset(**_W["reset"](ep)) if _W.get("reset") else env.reset()
    ex.reset()
    imgs, props, acts, cleans, rews = [o["img"]], [o["prop"]], [], [], []
    done, info = False, {}
    while not done:
        holding = getattr(env, "holding", False)
        step_clean = np.zeros(6) if holding else ex.clean_action()
        if holding:
            clean = np.zeros(6)
        elif _W["kind"] == "residual":
            clean = env.ctrl.residual_for(inner.t, inner.cmd, step_clean)
        else:
            clean = step_clean
        a = np.clip(clean + inner.rng.normal(0.0, noise, 6), -1.0, 1.0) if noise > 0 else np.clip(clean, -1, 1)
        o, r, done, info = env.step(a)
        imgs.append(o["img"]); props.append(o["prop"]); acts.append(a); cleans.append(clean); rews.append(r)
    res = inner.checker.result() if info.get("physics_stable", True) else {}
    return {
        "ep": ep, "img": np.stack(imgs), "prop": np.stack(props).astype(np.float32),
        "act": np.stack(acts).astype(np.float32), "clean": np.stack(cleans).astype(np.float32),
        "rew": np.asarray(rews, dtype=np.float32), "ok": bool(info.get("success", False)),
        "phase1": bool(res.get("phase1_passed", False)), "stable": bool(info.get("physics_stable", True)),
        "failed": info.get("failed_checks", ""), "track": int(ex.track), "abort": ex.abort_reason,
        "king_final_mm": res.get("king_final_mm", [0.0, 0.0, 0.0]), "ret": float(np.sum(rews)),
    }


# ------------------------------------------------------------------------------------------ main
def collect(kind: str, n_success: int, max_episodes: int, workers: int, noise: float, seed: int,
            randomize: bool, out: Path, ids: list[int], scene: str = "default", init=None, initargs=()) -> dict:
    """init(*initargs) sets up a worker with another environment and expert (rl/qk_goal_train.py)."""
    t0 = time.time()
    episodes, n_ok, unstable = [], 0, 0
    ctx = mp.get_context("spawn")
    if init is None:
        init, initargs = _init_worker, (kind, ids, noise, seed, randomize, scene)
    with ctx.Pool(workers, initializer=init, initargs=initargs) as pool:
        for res in pool.imap_unordered(run_episode, range(max_episodes)):
            if not res["stable"]:
                unstable += 1
                continue
            episodes.append(res)
            n_ok += int(res["ok"])
            if len(episodes) % 10 == 0:
                print(f"  {len(episodes)} episodes, {n_ok} successful ({n_ok / len(episodes):.0%}), "
                      f"{unstable} unstable dropped, {(time.time() - t0) / 60:.1f} min", flush=True)
            if n_ok >= n_success:
                pool.terminate()
                break
    episodes.sort(key=lambda e: e["ep"])
    H = max(len(e["act"]) for e in episodes)
    n = len(episodes)
    img = np.zeros((n, H + 1, *episodes[0]["img"].shape[1:]), dtype=np.uint8)
    prop = np.zeros((n, H + 1, episodes[0]["prop"].shape[1]), dtype=np.float32)
    act, clean = np.zeros((n, H, 6), np.float32), np.zeros((n, H, 6), np.float32)
    rew = np.zeros((n, H), np.float32)
    for i, e in enumerate(episodes):
        T = len(e["act"])
        img[i, :T + 1], prop[i, :T + 1], act[i, :T], clean[i, :T], rew[i, :T] = (
            e["img"], e["prop"], e["act"], e["clean"], e["rew"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, img=img, prop=prop, act=act, clean=clean, rew=rew,
        ok=np.array([e["ok"] for e in episodes]), phase1=np.array([e["phase1"] for e in episodes]),
        length=np.array([len(e["act"]) for e in episodes], dtype=np.int32),
        episode_seed=np.array([e["ep"] for e in episodes], dtype=np.int64),
        track=np.array([e["track"] for e in episodes], dtype=np.int32),
        king_final_mm=np.array([e["king_final_mm"] for e in episodes], dtype=np.float32),
        ret=np.array([e["ret"] for e in episodes], dtype=np.float32),
        failed=np.array([e["failed"] for e in episodes]), abort=np.array([e["abort"] for e in episodes]),
        kind=kind, noise=noise, seed=seed, randomized=randomize, track_ids=np.array(ids, dtype=np.int32),
        version=DEMO_VERSION,
    )
    summary = {
        "kind": kind, "scene": scene, "episodes": n, "successful": n_ok, "success_rate": n_ok / max(n, 1),
        "phase1_rate": float(np.mean([e["phase1"] for e in episodes])), "unstable_dropped": unstable,
        "minutes": (time.time() - t0) / 60, "noise": noise, "randomized": randomize, "track_ids": ids,
        "mean_return": float(np.mean([e["ret"] for e in episodes])),
        "king_dist_e5_mm_median": float(np.median([np.hypot(e["king_final_mm"][0] + 13.0, e["king_final_mm"][1] + 274.0)
                                                   for e in episodes if not e["ok"]] or [0.0])),
        "failed_checks": {}, "file": str(out), "size_mb": out.stat().st_size / 2**20,
    }
    for e in episodes:
        for chk in (e["failed"] or "").split():
            summary["failed_checks"][chk] = summary["failed_checks"].get(chk, 0) + 1
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"demos ({kind}): {n} episodes / {n_ok} successful ({summary['success_rate']:.0%}), phase 1 "
          f"{summary['phase1_rate']:.0%}, {unstable} unstable dropped, {summary['minutes']:.1f} min, "
          f"{summary['size_mb']:.0f} MB -> {out}", flush=True)
    print(f"  failed checks: {summary['failed_checks']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=("sac", "residual"), default="sac")
    parser.add_argument("--n-success", type=int, default=80)
    parser.add_argument("--max-episodes", type=int, default=400)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--noise", type=float, default=0.05, help="DART noise on the executed action")
    parser.add_argument("--seed", type=int, default=1000, help="episode RNG = [seed, episode]")
    parser.add_argument("--no-dr", action="store_true", help="nominal scene (ablation)")
    parser.add_argument("--scene", choices=("default", "real", "real_sharp"), default="default",
                        help="real: measured colours, cameras and board pose, phase 1 only (residual)")
    parser.add_argument("--refresh-screen", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.scene != "default" and args.kind != "residual":
        parser.error("--scene real* needs --kind residual")
    ids = track_ids(args.workers, args.refresh_screen)
    collect(args.kind, args.n_success, args.max_episodes, args.workers, args.noise, args.seed,
            not args.no_dr, args.out or DEMO_FILES[args.kind], ids, args.scene)


if __name__ == "__main__":
    main()
