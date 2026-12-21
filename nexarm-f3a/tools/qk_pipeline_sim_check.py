"""Check rl/qk_pipeline.py in MuJoCo before it drives the real arm.

1. obs    Phase2Env (the training env of model 2) and QKPipelineRunner side by side from the same hand-over:
          the runner's 38-D actor observation, base step and commands must match the simulator's.
2. loop   The simulator plays the real arm for the runner: model 1 sees 84x84 renders, the King is
          measured by Multi48 on rendered 640x480 board frames (vision.synthetic.Render), model 2 picks
          and tosses. Prints per episode: phase 1, measurement error, lifted, success, abort reason.

    uv run --project plugin --with mujoco python tools/qk_pipeline_sim_check.py --episodes 5
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT)]

import common  # noqa: E402,F401
import numpy as np  # noqa: E402

M1 = ROOT / "policies/queens_kiss_v2/qk_residual/seed4/policy.pt"
M2 = ROOT / "outputs/experiments/2026-12-19_qk_model2/qk_p2_residual/seed0/policy.pt"
WEIGHTS = ROOT / "outputs/vision/adapted.pt"


def check_obs(runner, seed: int, steps: int = 200) -> dict:
    from agents import load_policy
    from qk_phase2_env import ACTOR_DIM, KingMeasurementNoise, Phase2Env

    policy = load_policy(M2)
    meta = policy.meta
    env = Phase2Env(randomize=False, seed=seed, track_ids=meta["track_ids"], res_scale=meta["res_scale"],
                    noise=KingMeasurementNoise.fixed(0.0, 0.0), toss=meta["toss"])
    obs = env.reset()
    while env.base.mode != "pick" and env.base.mode != "abort" and env.t < env.horizon:
        obs, _, done, _ = env.step(policy.act(obs[:ACTOR_DIM]))
        if done:
            break
    if env.base.mode != "pick":
        env.close()
        return {"skipped": f"sim base mode {env.base.mode}"}
    e, b = env.env, env.base
    r, rb = runner, runner.base
    r.stage, r.cmd, r.t, r.t0 = "model2", e.cmd.copy(), int(e.t), int(env.t0)
    r._sync(env._prop[:6].astype(float) * e.scale + e.center)
    rb.reset()
    rb.measured = (b.measured[0].copy(), b.measured[1].copy())
    rb.plan, rb.wp_t, rb.mode = copy.deepcopy(b.plan), b.wp_t, "pick"
    rb._planned_king_xy = None if b._planned_king_xy is None else b._planned_king_xy.copy()
    diff = {"prop": 0.0, "progress": 0.0, "meas": 0.0, "base": 0.0, "stage": 0.0, "cmd": 0.0}
    # Inside Phase2Env.step the base step for the next obs comes from the base state the previous step
    # left behind. Give the runner that state, the post-step joints, cmd and t, and let it rebuild the
    # base step and the obs; then let it execute the sim's residual and compare the new command.
    before = (copy.deepcopy(b.plan), b.wp_t)
    n = 0
    for _ in range(steps):
        if env.t >= env.horizon:
            break
        residual = policy.act(obs[:ACTOR_DIM])
        cmd_before, t_before = e.cmd.copy(), int(e.t)
        obs, _, done, _ = env.step(residual)
        n += 1
        if done:
            break
        measured = env._prop[:6].astype(float) * e.scale + e.center
        r.cmd, r.t = e.cmd.copy(), int(e.t)
        rb.plan, rb.wp_t = copy.deepcopy(before[0]), before[1]
        r._sync(measured)
        base_step = rb.clean_action()
        ro, so = r.observation(measured, base_step), obs[:ACTOR_DIM]
        diff["prop"] = max(diff["prop"], float(np.abs(ro[:12] - so[:12]).max()))
        diff["progress"] = max(diff["progress"], float(abs(ro[12] - so[12])))
        diff["meas"] = max(diff["meas"], float(np.abs(ro[13:21] - so[13:21]).max()))
        diff["base"] = max(diff["base"], float(np.abs(ro[21:27] - so[21:27]).max()))
        diff["stage"] = max(diff["stage"], float(np.abs(ro[27:] - so[27:]).max()))
        before = (copy.deepcopy(b.plan), b.wp_t)
        # command check: the runner's step from the pre-step state with the sim's residual
        a = np.clip(env.last_step, -1.0, 1.0)
        diff["cmd"] = max(diff["cmd"], float(np.abs(np.clip(cmd_before + a * e.max_delta, e.low, e.high) - e.cmd).max()))
        del t_before
    env.close()
    return {"steps": n, "max_abs_diff": {k: round(v, 5) for k, v in diff.items()}}


def arm_clearance(env) -> float:
    """Lowest arm geom (bounding sphere) above the board surface, over the board footprint (m)."""
    import mujoco

    from vision.geometry import BOARD

    m, d = env.robot.model, env.robot.data
    names = ("link_3", "link_4", "link_5", "link_6_gripper_base", "link_6_pinion_gear", "link_6_left_jaw",
             "link_6_right_jaw")
    bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
    low = float("inf")
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in bodies:
            p, r = d.geom_xpos[g], m.geom_rbound[g]
            if np.all(np.abs(p[:2] - BOARD["center_xy"]) < 0.19 + r):
                low = min(low, float(p[2] - r - BOARD["surface_z"]))
    return low


def run_loop(runner, episodes: int, seed: int, randomize: bool) -> list[dict]:
    from qk_env import KING_BODY, FastFisheye84, QueensKissEnv
    from vision.synthetic import Render

    env = QueensKissEnv(randomize=randomize, render_images=False, seed=seed)
    m = env.robot.model
    king_geom, king_body = m.geom(f"{KING_BODY}_body").id, m.body(KING_BODY).id
    cam84 = FastFisheye84(m, env.robot.camera_cfg)
    nominal_fovy = float(m.camera("scene").fovy[0])
    render = Render(env.robot, seed)
    rows = []
    try:
        for ep in range(episodes):
            env.rng = np.random.default_rng([seed, ep])
            prop = env.reset()
            measured = prop[:6].astype(float) * env.scale + env.center
            runner.reset(measured)
            clock, info, phase1, err, tic = 0.0, {}, None, None, time.perf_counter()
            king_peak = 0.0
            park_steps, park_low = 0, float("inf")
            lags = {"lag_m1": np.zeros(6), "lag_m2": np.zeros(6)}
            while not runner.done and env.t < env.horizon:
                stage = runner.stage
                if stage == "measure":
                    scene = render.frame()
                    wrist = None
                else:
                    m.camera("scene").fovy[0] = nominal_fovy
                    img = cam84.render_stacked(env.robot.data, gain=env._gain)
                    scene, wrist = img[:3].transpose(1, 2, 0), img[3:].transpose(1, 2, 0)
                cmds = runner.step(measured, scene, wrist, now=clock)
                if phase1 is None and runner.stage != "model1":
                    phase1 = bool(env.checker.phase1_done())
                found = runner.pending if runner.pending is not None else runner.base.measured
                if stage == "measure" and found is not None and err is None:
                    d = env.robot.data
                    true_p = d.geom_xpos[king_geom].copy()
                    true_a = d.xmat[king_body].reshape(3, 3)[:, 2]
                    mp, ma = found
                    ang = np.degrees(np.arccos(min(1.0, abs(float(np.dot(ma[:2], true_a[:2])) /
                                                         max(np.linalg.norm(true_a[:2]), 1e-9)))))
                    err = [round(float(np.linalg.norm(mp[:2] - true_p[:2]) * 1000), 1), round(float(ang), 1)]
                if len(cmds) == 1:          # measuring: the arm holds, no physics
                    clock += 0.07
                    continue
                gap = np.abs(np.asarray(cmds[0], dtype=float) - measured)   # what the client's jump guard sees
                key = "lag_m1" if stage == "model1" else "lag_m2"
                lags[key] = np.maximum(lags[key], gap)
                target = np.asarray(cmds[-1], dtype=float)
                a = (target - env.cmd) / env.max_delta
                prop, _, done, info = env.step(np.clip(a, -1.0, 1.0))
                if stage.startswith("park") or runner.stage.startswith("park"):
                    env.t -= 1      # park moves pause the episode clock (the runner pauses model 2's t)
                    park_steps += 1
                    park_low = min(park_low, arm_clearance(env))
                clock += 0.1
                measured = prop[:6].astype(float) * env.scale + env.center
                king_peak = max(king_peak, float(env.checker.king_peak_z - env.checker.surface_z))
                if done or not info["physics_stable"]:
                    break
            rows.append({
                "episode": ep, "track": runner.track, "phase1_at_handover": phase1,
                "stage": runner.stage, "abort": runner.abort_reason or None,
                "bursts": runner.bursts, "measure_err_mm_deg": err,
                "park_steps": park_steps, "park_min_clearance_mm": None if park_steps == 0 else round(park_low * 1000),
                "king_lifted": king_peak > 0.05, "success": bool(info.get("success")),
                "seconds": round(time.perf_counter() - tic, 1),
                **{k: np.round(v, 1).tolist() for k, v in lags.items()},
            })
            print(json.dumps(rows[-1]), flush=True)
    finally:
        render.r.close()
        cam84.close()
        env.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--nominal", action="store_true", help="loop without domain randomisation")
    p.add_argument("--skip-obs", action="store_true")
    p.add_argument("--no-park", action="store_true", help="measure above e5 (server --qk-park off)")
    a = p.parse_args()
    from qk_pipeline import QKPipelineRunner

    park = None
    if not a.no_park:
        start = json.loads((ROOT / "config/joint_limits_qk.json").read_text(encoding="utf-8"))["start_pose"]
        park = [start[k] for k in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]
    runner = QKPipelineRunner(M1, M2, WEIGHTS, None, wait_steps=12, park=park)
    if not a.skip_obs:
        print("obs check:", json.dumps(check_obs(runner, a.seed)), flush=True)
    rows = run_loop(runner, a.episodes, a.seed, randomize=not a.nominal)
    keys = ("phase1_at_handover", "king_lifted", "success")
    print("summary:", {k: sum(bool(r[k]) for r in rows) for k in keys}, "of", len(rows),
          "aborts:", [r["abort"] for r in rows if r["abort"]], flush=True)


if __name__ == "__main__":
    main()
