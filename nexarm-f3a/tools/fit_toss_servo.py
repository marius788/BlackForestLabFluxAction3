"""Fit the simulator's arm servo model to fast real motions (king-toss recordings), without changing any config.

    python tools/fit_toss_servo.py                     fit + report
    python tools/fit_toss_servo.py --check-toss 2      also replay the recorded throws in Phase2Env with the fit
    python tools/fit_toss_servo.py --grip-delays 0 2 3 4 6 --reps 1
                                                       replay the throws with only the gripper command delayed
                                                       by N 30 Hz frames (current arm model), no fit

Independent check (outputs/rl/qk_toss_debug/REPORT.md, 2026-12-18): the arm is not the main cause. Smoothed
the same way, real and simulated peak pinch speed agree (0.75 vs 0.71 m/s); released at the real gripper
onset the simulated arm would reach the real distance (0.45 m). The simulated gripper lets go 3-5 frames too
early: its position servo pushes with the full 116 N force limit until the interpolated command reaches the
blocked jaw reading (68.8), then the force drops to 0 within ~15 ms. observation.state is read before the
action is sent (lerobot_record.py), so a fitted dead time from these recordings is 1 frame too long.

Why: cloud/calibrate_v2_motors.py fitted servo_kv_scale on slow chess approaches (factors 0.75..2). On the
throws the simulated pinch reaches only ~75 % of the real follower's peak speed and replayed throws land
~8 cm short. The real follower instead starts ~100 ms after the leader command and then catches up.

Model per arm joint (MuJoCo position actuator, cloud/sim.py): torque = kp (target - q) - kv qdot, clipped to
forcerange, plus a command dead time of L frames (the frame-t target is the leader command of frame t - L).
Grid: kv factor (on the current gains, i.e. after servo_kv_scale), kp factor, torque-limit factor, L. Open-loop rollouts like
calibrate_v2_motors.py, contacts off, from the real follower pose at rest before the wind-up to 0.6 s after
the release; error = mean |sim - real follower| per joint (degrees). Joints are fitted independently
(coordinate-wise, as in calibrate_v2_motors.py) and the combined choice is re-evaluated jointly.
Fit/validation split by episode (every 4th toss validates). Gripper: not fitted (contacts); its dead time is
reported from the data (follower opening onset vs leader command).

Writes outputs/rl/qk_servo_fit/fit.json and prints the proposed values. Nothing in config/ is changed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "rl"))
OUT = REPO / "outputs" / "rl" / "qk_servo_fit"
LOCAL_DATA = REPO / "outputs" / "qk_toss_data"      # local copy of the toss recordings (external SSD optional)
DATA = LOCAL_DATA if LOCAL_DATA.is_dir() else Path("F:/queens kiss")
FPS = 30
PRE_S, POST_S = 0.3, 0.6
KV_FACTORS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25)
KP_FACTORS = (1.0, 1.5, 2.5)
LATENCIES = (0, 1, 2, 3, 4)
FORCE_FACTORS = (1.0,)            # actuator_forcerange factor (torque limit), --force 1 1.5 2 3


def segments() -> list[dict]:
    import pandas as pd

    lib = json.loads((REPO / "rl" / "qk_real_tosses.json").read_text(encoding="utf-8"))["tosses"]
    frames, out = {}, []
    for k, t in enumerate(lib):
        if t["dataset"] not in frames:
            frames[t["dataset"]] = pd.read_parquet(DATA / t["dataset"] / "data" / "chunk-000" / "file-000.parquet")
        g = frames[t["dataset"]]
        g = g[g.episode_index == t["episode"]]
        st = np.stack(g["observation.state"].to_numpy()).astype(float)
        ac = np.stack(g["action"].to_numpy()).astype(float)
        a = max(0, int(round((t["windup_s"] - PRE_S) * FPS)))
        b = min(len(st) - 1, int(round((t["release_s"] + POST_S) * FPS)))
        held = st[int(round(t["windup_s"] * FPS)), 5]
        r_cmd = int(round(t["release_s"] * FPS))
        onset = next((i for i in range(r_cmd - 5, len(st)) if st[i, 5] < held - 5.0), None)
        out.append({"toss": k, "states": st[a:b + 1], "commands": ac[a:b + 1], "full_commands": ac, "start": a,
                    "grip_delay_frames": None if onset is None else onset - r_cmd})
    return out


class Rollout:
    def __init__(self):
        import mujoco
        from qk_env import QueensKissEnv
        from sim import KEYS

        self.mj, self.keys = mujoco, KEYS
        self.env = QueensKissEnv(randomize=False, render_images=False, seed=0)
        self.robot = self.env.robot
        m = self.robot.model
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.kv0 = m.actuator_biasprm[:, 2].copy()
        self.kp0 = m.actuator_gainprm[:, 0].copy()
        self.kp_bias0 = m.actuator_biasprm[:, 1].copy()
        self.force0 = m.actuator_forcerange.copy()

    def set(self, kv_f, kp_f, force_f=1.0) -> None:
        m = self.robot.model
        kv_f, kp_f = np.r_[np.broadcast_to(kv_f, 5), 1.0], np.r_[np.broadcast_to(kp_f, 5), 1.0]
        m.actuator_biasprm[:, 2] = self.kv0 * kv_f
        m.actuator_gainprm[:, 0] = self.kp0 * kp_f
        m.actuator_biasprm[:, 1] = self.kp_bias0 * kp_f
        m.actuator_forcerange[:] = self.force0 * np.r_[np.broadcast_to(force_f, 5), 1.0][:, None]

    def run(self, seg: dict, latency: int) -> np.ndarray:
        """Joint degrees (len(states) - 1, 6) of an open-loop rollout of the leader commands."""
        r, d = self.robot, self.robot.data
        self.mj.mj_resetData(r.model, d)
        r.set_initial_pose(seg["states"][0])
        cmds, a = seg["full_commands"], seg["start"]
        traj = []
        for i in range(1, len(seg["states"])):
            c = cmds[max(0, a + i - 1 - latency)]
            r.send_action(dict(zip(self.keys, c.tolist(), strict=True)))
            traj.append(r.from_sim(d.qpos[r.qpos]))
        return np.asarray(traj)

    def error(self, segs, latency) -> np.ndarray:
        """Mean |sim - real| per joint (episodes weighted equally) and peak-speed ratio sim/real of the pinch."""
        return np.mean([np.abs(self.run(s, latency) - s["states"][1:])[:, :5].mean(axis=0) for s in segs], axis=0)

    def pinch_speed_ratio(self, segs, latency) -> float:
        e, mj = self.env, self.mj
        ratios = []
        for s in segs:
            sim = self.run(s, latency)
            ps, pr = [], []
            for q_sim, q_real in zip(sim, s["states"][1:]):
                for q, store in ((q_sim, ps), (q_real, pr)):
                    e._set_arm(np.asarray(q, dtype=float))
                    mj.mj_kinematics(e.robot.model, e.robot.data)
                    store.append(e.robot.data.site_xpos[e._pinch].copy())
            vs = np.linalg.norm(np.gradient(np.asarray(ps), 1 / FPS, axis=0), axis=1).max()
            vr = np.linalg.norm(np.gradient(np.asarray(pr), 1 / FPS, axis=0), axis=1).max()
            ratios.append(vs / vr)
        return float(np.median(ratios))


def fit(args) -> dict:
    segs = segments()
    val = [s for s in segs if s["toss"] % 4 == 0]
    trn = [s for s in segs if s["toss"] % 4 != 0]
    ro = Rollout()
    t0 = time.time()
    base = {"err": ro.error(val, 0).round(2).tolist(), "speed_ratio": round(ro.pinch_speed_ratio(val, 0), 3)}
    print(f"baseline (current sim, L=0): validation error per joint {base['err']} deg, "
          f"peak pinch speed sim/real {base['speed_ratio']}", flush=True)
    best = None
    table = []
    for lat in args.latencies:
        for kp in args.kp:
            for force in args.force:
                errs = []
                for kv in KV_FACTORS:
                    ro.set(kv, kp, force)
                    errs.append(ro.error(trn, lat))
                errs = np.asarray(errs)                              # (n_kv, 5)
                kv_best = np.asarray(KV_FACTORS)[errs.argmin(axis=0)]
                ro.set(kv_best, kp, force)
                joint = ro.error(trn, lat)
                row = {"latency_frames": lat, "kp_factor": kp, "force_factor": force, "kv_factor": kv_best.tolist(),
                       "train_err": joint.round(2).tolist(), "train_err_mean": round(float(joint.mean()), 3),
                       "train_speed_ratio": round(ro.pinch_speed_ratio(trn, lat), 3)}
                table.append(row)
                print(f"L={lat} kp x{kp} force x{force}: kv x {kv_best.tolist()} -> train error {row['train_err']} "
                      f"(mean {row['train_err_mean']}), peak pinch speed sim/real {row['train_speed_ratio']} "
                      f"[{time.time() - t0:.0f} s]", flush=True)
                if best is None or row["train_err_mean"] < best["train_err_mean"]:
                    best = row
    ro.set(np.asarray(best["kv_factor"]), best["kp_factor"], best["force_factor"])
    best["val_err"] = ro.error(val, best["latency_frames"]).round(2).tolist()
    best["val_speed_ratio"] = round(ro.pinch_speed_ratio(val, best["latency_frames"]), 3)
    grip = [s["grip_delay_frames"] for s in segs if s["grip_delay_frames"] is not None]
    result = {
        "baseline": base, "best": best, "table": table,
        "current_kv": ro.kv0[:5].round(2).tolist(), "current_kp": ro.kp0[:5].round(1).tolist(),
        "proposed_kv": (ro.kv0[:5] * np.asarray(best["kv_factor"])).round(2).tolist(),
        "proposed_kp": (ro.kp0[:5] * best["kp_factor"]).round(1).tolist(),
        "current_forcerange": ro.force0[:5, 1].round(2).tolist(),
        "proposed_forcerange": (ro.force0[:5, 1] * best["force_factor"]).round(2).tolist(),
        "gripper_delay_frames_median": float(np.median(grip)), "gripper_delay_ms_median": float(np.median(grip)) * 1000 / FPS,
        "segments": {"train": len(trn), "validation": len(val)},
    }
    print(f"\nbest: L={best['latency_frames']} frames ({best['latency_frames'] * 1000 / FPS:.0f} ms), kp x{best['kp_factor']}, "
          f"force x{best['force_factor']}, "
          f"kv x {best['kv_factor']}\n  validation error {best['val_err']} deg (baseline {base['err']})\n"
          f"  peak pinch speed sim/real {best['val_speed_ratio']} (baseline {base['speed_ratio']})\n"
          f"  gripper follower opens {result['gripper_delay_ms_median']:.0f} ms after the leader command (median)")
    return result


# ------------------------------------------------------------------------------------------ toss check
def check_toss(result: dict, reps: int, workers: int) -> dict:
    """Replay every recorded throw in Phase2Env with the fitted servo model + command dead time."""
    import multiprocessing as mp

    lib = json.loads((REPO / "rl" / "qk_real_tosses.json").read_text(encoding="utf-8"))["tosses"]
    tasks = [(variant, t, k) for variant in ("current", "fitted") for t in range(len(lib)) for k in range(reps)]
    with mp.get_context("spawn").Pool(workers, initializer=_init_toss, initargs=(result,)) as pool:
        rows = list(pool.imap_unordered(_toss_episode, tasks))
    summary = {}
    for variant in ("current", "fitted"):
        r = [x for x in rows if x["variant"] == variant]
        lifted = [x for x in r if x["lifted"]]
        summary[variant] = {"episodes": len(r), "in_box_given_lifted": float(np.mean([x["in_box"] for x in lifted])) if lifted else 0.0,
                            "lifted": len(lifted) / len(r), "landing_mean_xy": np.mean([x["king_xy"] for x in lifted], axis=0).round(3).tolist()
                            if lifted else None}
        print(f"toss replay with {variant:7s} servo model: King in box | lifted {summary[variant]['in_box_given_lifted']:.0%} "
              f"({len(lifted)} lifted), mean landing {summary[variant]['landing_mean_xy']}")
    return {"summary": summary, "rows": rows}


_T: dict = {}


def _init_toss(result) -> None:
    from qk_collect_demos import track_ids
    from qk_phase2_env import KingMeasurementNoise, Phase2Env

    ids = track_ids(7)
    _T["result"] = result
    _T["env"] = Phase2Env(randomize=True, track_ids=ids, noise=KingMeasurementNoise.fixed(0, 0), toss="real")
    r = _T["env"].env.robot
    _T["kv0"] = r.model.actuator_biasprm[:, 2].copy()
    _T["kp0"] = r.model.actuator_gainprm[:, 0].copy()
    _T["kpb0"] = r.model.actuator_biasprm[:, 1].copy()
    _T["force0"] = r.model.actuator_forcerange.copy()
    _T["send"] = r.send_action
    from sim import KEYS

    _T["send_keys"] = KEYS


def _apply(variant: str) -> None:
    """Servo gains and an L-frame command FIFO in front of robot.send_action (fitted), or the current model."""
    import collections

    r = _T["env"].env.robot
    m = r.model
    m.actuator_biasprm[:, 2], m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1] = _T["kv0"], _T["kp0"], _T["kpb0"]
    m.actuator_forcerange[:] = _T["force0"]
    r.send_action = _T["send"]
    if variant.startswith("grip"):
        n = int(variant[4:])
        if n > 0:
            key = list(_T["send_keys"])[-1]                       # gripper is the last command key
            fifo: collections.deque = collections.deque()
            send = _T["send"]

            def grip_delayed(action, **kw):
                action = dict(action)
                fifo.append(action[key])
                action[key] = fifo.popleft() if len(fifo) > n else fifo[0]
                return send(action, **kw)

            r.send_action = grip_delayed
        return
    if variant != "fitted":
        return
    best = _T["result"]["best"]
    kv_f, kp_f = np.r_[best["kv_factor"], 1.0], np.r_[[best["kp_factor"]] * 5, 1.0]
    m.actuator_biasprm[:, 2] = _T["kv0"] * kv_f
    m.actuator_gainprm[:, 0] = _T["kp0"] * kp_f
    m.actuator_biasprm[:, 1] = _T["kpb0"] * kp_f
    m.actuator_forcerange[:] = _T["force0"] * np.r_[[best.get("force_factor", 1.0)] * 5, 1.0][:, None]
    lat = int(best["latency_frames"])
    if lat > 0:
        fifo: collections.deque = collections.deque()
        send = _T["send"]

        def delayed(action, **kw):
            fifo.append(dict(action))
            target = fifo.popleft() if len(fifo) > lat else fifo[0]
            return send(target, **kw)

        r.send_action = delayed


def _toss_episode(task) -> dict:
    variant, tid, k = task
    env = _T["env"]
    _apply(variant)
    env.base.toss_id = tid
    env.env.rng = np.random.default_rng([777, k])
    env.reset()
    done, info = False, {}
    while not done:
        _, _, done, info = env.step(np.zeros(6))
    c = env.env.checker
    chk = c.checks() if info.get("physics_stable", True) else {}
    return {"variant": variant, "toss": tid, "k": k, "lifted": bool(info.get("king_lifted")),
            "in_box": bool(chk.get("king_in_box", False)), "king_xy": [float(v) for v in c.king.xpos[:2]]}


def check_grip_delays(delays, reps: int, workers: int) -> dict:
    """Replay every recorded throw with only the gripper command delayed by N 30 Hz frames."""
    import multiprocessing as mp

    lib = json.loads((REPO / "rl" / "qk_real_tosses.json").read_text(encoding="utf-8"))["tosses"]
    tasks = [(f"grip{n}", t, k) for n in delays for t in range(len(lib)) for k in range(reps)]
    with mp.get_context("spawn").Pool(workers, initializer=_init_toss, initargs=({},)) as pool:
        rows = []
        for i, x in enumerate(pool.imap_unordered(_toss_episode, tasks), 1):
            rows.append(x)
            done = [r for r in rows if r["variant"] == x["variant"] and r["lifted"]]
            print(f"[{i:3d}/{len(tasks)}] {x['variant']:6s} toss {x['toss']:2d}: {'IN BOX' if x['in_box'] else 'miss  '} "
                  f"king at {np.round(x['king_xy'], 3).tolist()} | {x['variant']} so far "
                  f"{sum(r['in_box'] for r in done)}/{len(done)}", flush=True)
    summary = {}
    for n in delays:
        r = [x for x in rows if x["variant"] == f"grip{n}" and x["lifted"]]
        summary[f"grip{n}"] = {"delay_ms": round(n * 1000 / FPS), "lifted": len(r),
                               "in_box_given_lifted": float(np.mean([x["in_box"] for x in r])) if r else 0.0,
                               "landing_mean_xy": np.mean([x["king_xy"] for x in r], axis=0).round(3).tolist() if r else None}
    print("\ngripper dead time | King in box (given lifted) | mean landing (box centre [-0.294, -0.365])")
    for k, v in summary.items():
        print(f"  {v['delay_ms']:4d} ms | {v['in_box_given_lifted']:5.0%} of {v['lifted']} | {v['landing_mean_xy']}")
    return {"summary": summary, "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-toss", type=int, default=0, metavar="REPS", help="replay each recorded throw REPS times")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--latencies", type=int, nargs="+", default=list(LATENCIES), help="command dead time in 30 Hz frames")
    ap.add_argument("--kp", type=float, nargs="+", default=list(KP_FACTORS))
    ap.add_argument("--force", type=float, nargs="+", default=list(FORCE_FACTORS), help="torque-limit factors")
    ap.add_argument("--tag", default="", help="suffix of the output files (fit<tag>.json)")
    ap.add_argument("--grip-delays", type=int, nargs="+", help="only replay the throws with these gripper dead times")
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.grip_delays:
        res = check_grip_delays(args.grip_delays, args.reps, args.workers)
        (OUT / f"grip_delay{args.tag}.json").write_text(json.dumps(res), encoding="utf-8")
        print(f"-> {OUT}")
        return
    result = fit(args)
    (OUT / f"fit{args.tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if args.check_toss:
        toss = check_toss(result, args.check_toss, args.workers)
        (OUT / f"toss_check{args.tag}.json").write_text(json.dumps(toss), encoding="utf-8")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
