"""Queens Kiss (phase 1) for free squares: residual environment, scripted expert and evaluation.

GoalQueensKissEnv is ResidualQueensKissEnv with two changes: the base track is computed for the pair of squares of
the episode (rl/qk_goal_tracks.py) instead of recorded, and the policy is told the pair.

    prop (23) = 13 values of QueensKissEnv + 6 base action + 4 goal (start file, start rank, goal file, goal rank)

track=False removes the base track: the action is the plain command step and the network has to find the way itself.
Instead of the base action it reads a clock, and every pair has the same timing (CLOCK in rl/qk_goal_tracks.py):

    prop (29) = 13 values of QueensKissEnv + 12 clock + 4 goal

Timing of the real arm: the client sends three commands (0.10 s), then waits 0.05 to 0.07 s for the next plan, 0.16 s
per control step in the runs of 2026-12-24. One of these pauses fell into the push, just before the Queen touches the
King: over the last 20 mm to the King's axis her foot moved at 270 to 490 mm/s, in the demos at 640 (median). So the
swing is sent in one go (GoalController) and the simulation makes the pause before every other step (PAUSE_FRAMES).

    python rl/qk_goal_env.py eval --what track expert --pairs test --episodes 200     # needs no images
    python rl/qk_goal_env.py eval --policy outputs/rl/qk_goal/seed0/best.pt --pairs test --episodes 200
    python rl/qk_goal_env.py old --policy policies/queens_kiss_v2/qk_real_sharp/seed2/policy.pt    # recorded tracks
    python rl/qk_goal_env.py demos                                     # computed track against the demos of 191539
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import common  # noqa: F401  (puts rl/ and cloud/ on sys.path)
import numpy as np

from qk_env import DR_SCENES
from qk_evaluate import _E, EVAL_SEED, _policy_from_blob, policy_blob, summarize
from qk_goal_tracks import (CLOCK, FREE_PAIRS_FILE, GOAL_TASK_FILE, TEST_PAIRS, TRAIN_PAIRS, GoalPlanner, GoalTracks,
                            split_pair)
from qk_residual_env import PHASE1_HOLD, QKResidualController, ResidualQueensKissEnv

GOAL_DIM = 4
CLOCK_PERIODS = np.array([128.0, 64.0, 32.0, 16.0, 8.0, 4.0])      # control steps
CLOCK_DIM = 2 * len(CLOCK_PERIODS)
PAUSE_FRAMES = (1, 2)             # 30 Hz frames without a new command before a control step
_FREE = json.loads(FREE_PAIRS_FILE.read_text(encoding="utf-8"))
PAIR_SETS = {"train": TRAIN_PAIRS, "test": TEST_PAIRS, "all": TRAIN_PAIRS + TEST_PAIRS,
             "demo": tuple(_FREE["demo"]), "practice": tuple(_FREE["practice"] + _FREE["demo"]), "new": tuple(_FREE["new"])}


def clock_features(t: int) -> np.ndarray:
    """Control step as sine and cosine of several periods; t / horizon alone is too coarse to tell two steps apart."""
    angle = 2.0 * np.pi * t / CLOCK_PERIODS
    return np.concatenate([np.sin(angle), np.cos(angle)])


def prop_dim(track: bool) -> int:
    """Length of the network's joint input with and without the base track."""
    return 13 + (6 if track else CLOCK_DIM) + GOAL_DIM


def goal_planner(track: bool) -> GoalPlanner:
    """Without the base track every pair runs on the common clock."""
    return GoalPlanner(clock=None if track else CLOCK)


def goal_features(pair) -> np.ndarray:
    """Start and goal square as file and rank in [-1, 1]."""
    queen, king = split_pair(pair)
    return np.array([v for s in (queen, king) for v in (("abcdefgh".index(s[0]) - 3.5) / 3.5, (int(s[1]) - 4.5) / 3.5)],
                    dtype=np.float32)


def goal_board_mm(scene: str) -> tuple[float, float]:
    """Mean board position of a scene against the drawing; the base track aims there."""
    return tuple(1000.0 * v for v in (DR_SCENES[scene] or {}).get("board_center_m", (0.0, 0.0)))


class GoalController(QKResidualController):
    """The arm gets all steps of the swing at once, so the correction chosen for the first one holds for all of them."""

    swing = (0, 0)
    swing_residual = np.zeros(6)

    def step(self, t: int, cmd, residual) -> np.ndarray:
        if t == self.swing[0]:
            self.swing_residual = np.array(residual, dtype=float)
        elif self.in_swing(t):
            residual = self.swing_residual
        return super().step(t, cmd, residual)

    def in_swing(self, t: int) -> bool:
        """The command of step t follows the one before without a new observation."""
        return self.swing[0] < t < self.swing[1]


class FreeController(GoalController):
    """No base track: the action is the command step. The network reads the clock in place of the base action."""

    def base(self, t: int, cmd) -> np.ndarray:
        return clock_features(t)

    def step(self, t: int, cmd, residual) -> np.ndarray:
        residual = np.asarray(residual, dtype=float)
        if residual.shape != (6,) or not np.isfinite(residual).all():
            raise ValueError("Expected six finite actions")
        return np.clip(residual, -1.0, 1.0)

    def residual_for(self, t: int, cmd, step) -> np.ndarray:
        return np.clip(np.asarray(step, dtype=float), -1.0, 1.0)


def goal_controller(tracks: GoalTracks, max_delta, low, high, track: bool = True) -> GoalController:
    """Controller for a computed track; the simulation and the real arm (qk_goal_runtime.py) both use this one."""
    return (GoalController if track else FreeController)(tracks, max_delta, low, high, release_hold=0)


def start_goal_episode(ctrl: GoalController, plan, cmd, scale) -> None:
    """Load the track of this episode. Phase 1 ends with the arm above the pieces, not right after the release."""
    ctrl.tracks.set(plan)
    ctrl.track_ids, ctrl.release_hold, ctrl.swing = [0], plan.hold, plan.push
    ctrl.reset(cmd, scale)


def wait_for_plan(env, pause: tuple[int, int], in_swing: bool = False) -> None:
    """Pause of the real arm before the next step of `env` (QueensKissEnv): it has been observed and waits."""
    low, high = pause
    n = int(env.rng.integers(low, high + 1)) if env.randomize else high
    env.pause_frames = 0 if env.t == 0 or in_swing else n


class RecordedTrackEnv(ResidualQueensKissEnv):
    """The recorded d5e5 tracks with the pauses of the real arm. They also interrupt the push, as in the real runs."""

    pause = PAUSE_FRAMES

    def step(self, residual):
        wait_for_plan(self.env, self.pause)
        return super().step(residual)


class GoalQueensKissEnv(ResidualQueensKissEnv):
    def __init__(self, pairs=TRAIN_PAIRS, scene: str = "real_sharp", track: bool = True, randomize: bool = True,
                 seed: int | None = None, render_images: bool = True, planner: GoalPlanner | None = None,
                 aim: bool = True, pause: tuple[int, int] = PAUSE_FRAMES):
        self.pause, self.track = pause, track
        self.pairs = ["".join(split_pair(p)) for p in pairs]
        self.planner = planner or goal_planner(track)
        self.board_mm = goal_board_mm(scene) if randomize and aim else (0.0, 0.0)
        self.pair = self.pairs[0]
        self.next_pair: str | None = None             # set before reset(): this pair instead of a random one
        self.plan = None
        dr = {**(DR_SCENES[scene] or {}), "phase1_only": True}
        tracks = GoalTracks(self.planner)
        tracks.set(self.planner.plan(self.pair))       # replaced in every reset
        super().__init__(randomize=randomize, seed=seed, render_images=render_images, tracks=tracks, track_ids=[0],
                         task_file=GOAL_TASK_FILE, dr=dr)
        self.ctrl = goal_controller(self.tracks, self.env.max_delta, self.env.low, self.env.high, track)
        self.prop_dim = prop_dim(track)
        self.goal = goal_features(self.pair)
        self._plans: dict = {}
        self._seen = None

    def _wrap(self, obs):
        if not self.track and self.ctrl.in_swing(self.env.t):
            # The arm gets the whole swing in one plan: only the command and the time go on, camera pictures and
            # measured joints are still those from the start of the swing.
            old, new = (o["prop"] if isinstance(o, dict) else o for o in (self._seen, obs))
            prop = np.concatenate([old[:6], new[6:]])
            obs = {"img": self._seen["img"], "prop": prop} if isinstance(obs, dict) else prop
        self._seen = obs
        obs = super()._wrap(obs)
        if isinstance(obs, dict):
            return {"img": obs["img"], "prop": np.concatenate([obs["prop"], self.goal])}
        return np.concatenate([obs, self.goal])

    def base_plan(self, pair: str, start):
        """Computed track for the mean board position (kept per pair and start pose, home is used most)."""
        key = (pair, *np.round(start, 3).tolist())
        if key not in self._plans:
            if len(self._plans) > 200:
                self._plans.clear()
            plan = self.planner.plan(pair, start, board=self.board_mm)
            if not plan.ok:
                raise ValueError(f"{pair}: {'; '.join(plan.problems)}")
            self._plans[key] = plan
        return self._plans[key]

    def reset(self, pair=None, **kwargs):
        pair = pair or self.next_pair or self.pairs[int(self.env.rng.integers(len(self.pairs)))]
        self.next_pair = None
        queen, king = split_pair(pair)
        self.pair, self.goal = queen + king, goal_features(pair)
        obs = self.env.reset(queen_square=queen, king_square=king, **kwargs)
        try:
            self.plan = self.base_plan(self.pair, self.env.cmd)
        except ValueError:
            if self.track:
                raise
            # among the many pairs some cannot be reached from every start pose; the real arm always starts at home
            obs = self.env.reset(queen_square=queen, king_square=king, **{**kwargs, "start_state": self.planner.home})
            self.plan = self.base_plan(self.pair, self.env.cmd)
        start_goal_episode(self.ctrl, self.plan, self.env.cmd, self.env.scale)
        self.env.stop_step = self.ctrl.split + PHASE1_HOLD
        return self._wrap(obs)

    def step(self, residual):
        wait_for_plan(self.env, self.pause, self.ctrl.in_swing(self.env.t))
        return super().step(residual)


class GoalExpert:
    """Computed track for the true positions of board and pieces (privileged), for demos and as an upper bound."""

    abort_reason = ""

    def __init__(self, env: GoalQueensKissEnv):
        self.goal_env, self.track, self.rows = env, 0, None

    def reset(self) -> int:
        g, par = self.goal_env, self.goal_env.env.episode_params
        plan = g.planner.plan(g.pair, g.env.cmd, *(1000.0 * np.asarray(par[k]) for k in
                                                   ("board_offset_m", "queen_offset_m", "king_offset_m")), like=g.plan)
        self.rows = plan.rows
        self.track = g.pairs.index(g.pair) if g.pair in g.pairs else -1
        return self.track

    def clean_action(self) -> np.ndarray:
        e = self.goal_env.env
        return np.clip((self.rows[min(e.t + 1, len(self.rows) - 1)] - e.cmd) / e.max_delta, -1.0, 1.0)


# ------------------------------------------------------------------------------------------ evaluation
class TrackOnly:
    """Stands in for a policy: no correction, the arm drives the base track."""

    def __init__(self, env):
        pass

    def act(self, o, device="cpu"):
        return np.zeros(6, dtype=np.float32)


class ExpertPolicy:
    def __init__(self, env: GoalQueensKissEnv):
        self.env, self.expert = env, GoalExpert(env)

    def act(self, o, device="cpu"):
        e = self.env.env
        if e.t == 0:
            self.expert.reset()
        return np.zeros(6) if self.env.holding else self.env.ctrl.residual_for(e.t, e.cmd, self.expert.clean_action())


FIXED = {"track": TrackOnly, "expert": ExpertPolicy}


def _init_goal_eval(kwargs: dict) -> None:
    import torch

    torch.set_num_threads(1)
    env = GoalQueensKissEnv(PAIR_SETS["all"], **kwargs)
    _E.update(env=env, key=None, policy=None, fixed={k: v(env) for k, v in FIXED.items()})


def _init_recorded_eval(scene: str, track_ids, pause: tuple[int, int] = PAUSE_FRAMES) -> None:
    env = RecordedTrackEnv(render_images=False, track_ids=track_ids, dr={**(DR_SCENES[scene] or {}), "phase1_only": True})
    env.pause = pause
    _E.update(env=env, key=None, policy=None, fixed={"track": TrackOnly(env)})


def _goal_episode(task) -> dict:
    """One episode; `what` is a policy blob or a key of FIXED."""
    what, seed, ep, pair = task
    env, inner = _E["env"], _E["env"].env
    policy = _E["fixed"][what] if isinstance(what, str) else _policy_from_blob(what)
    inner.rng = np.random.default_rng([seed, ep])
    if isinstance(env, GoalQueensKissEnv):
        env.next_pair = pair
    t0, o = time.time(), env.reset()
    done, ret, info = False, 0.0, {}
    while not done:
        o, r, done, info = env.step(policy.act(o, "cpu"))
        ret += r
    c, stable = inner.checker, bool(info["physics_stable"])
    res, checks = c.result(), c.checks()
    failed = [k for k in info["failed_checks"].split() if k != "king_in_box"]        # phase 1 only
    return {"ep": ep, "pair": pair, "success": bool(info["success"]), "phase1": bool(res["phase1_passed"]),
            "stable": stable, "ret": ret, "failed": " ".join(failed), "king_lift_mm": res["king_lift_mm"],
            "queen_e5_error_mm": res["queen_e5_error_mm"], "grasp": bool(checks["queen_grasp"]),
            "toppled": bool(checks["king_toppled"]), "bystanders": bool(checks["bystanders"]),
            "queen_upright": bool(c.queen.xmat[8] >= c.queen_upright_cos), "steps": inner.t,
            "queen_xy_mm": np.round(1000 * (c.queen.xpos[:2] - c.goal_xyz[:2]), 1).tolist(),
            "board_mm": np.round(1000 * np.asarray(inner.episode_params["board_offset_m"]), 1).tolist(),
            "seconds": round(time.time() - t0, 2)}


def per_pair(rows: list[dict]) -> dict:
    out = {}
    for pair in dict.fromkeys(r["pair"] for r in rows):
        part = [r for r in rows if r["pair"] == pair]
        error = [r["queen_e5_error_mm"] for r in part if r["success"]]
        out[pair] = {"episodes": len(part), "success": float(np.mean([r["success"] for r in part])),
                     "toppled": float(np.mean([r["toppled"] for r in part])),
                     "error_mm_median": float(np.median([r["queen_e5_error_mm"] for r in part])),
                     "error_mm_when_ok": float(np.median(error)) if error else None}
    return out


class GoalEvalPool:
    """Same interface as qk_evaluate.EvalPool. Episode k always runs pair k mod n with the same random numbers."""

    def __init__(self, workers: int = 3, pairs=TRAIN_PAIRS, recorded=None, scene: str = "real_sharp", **kwargs):
        self.pairs = ["".join(split_pair(p)) for p in pairs]
        init, initargs = (_init_goal_eval, ({"scene": scene, **kwargs},)) if recorded is None else (
            _init_recorded_eval, (scene, recorded, *kwargs.values()))
        self.pool = mp.get_context("spawn").Pool(workers, initializer=init, initargs=initargs)

    def evaluate(self, policy, episodes: int = 50, eval_seed: int = EVAL_SEED, pairs=None) -> tuple[dict, list[dict]]:
        pairs = self.pairs if pairs is None else ["".join(split_pair(p)) for p in pairs]
        what = policy if isinstance(policy, str) else policy_blob(policy)
        tasks = [(what, eval_seed, k, pairs[k % len(pairs)]) for k in range(episodes)]
        rows = sorted(self.pool.imap_unordered(_goal_episode, tasks), key=lambda r: r["ep"])
        return {**summarize(rows), "pairs": per_pair(rows)}, rows

    def close(self):
        self.pool.terminate()
        self.pool.join()


def compare_with_demos(use: str = "test") -> list[dict]:
    """Drive the computed track (drawn board, nothing random) for every demo pair and measure it like the demos."""
    from qk_goal_data import DEMOS_FILE, Kinematics, motion

    kin, rows = Kinematics(), []
    demos = {k: e for k, e in json.loads(DEMOS_FILE.read_text(encoding="utf-8"))["episodes"].items()
             if e["use"] == use and e.get("success")}
    env = GoalQueensKissEnv(render_images=False, randomize=False, seed=0)
    log: list = []
    send = env.env.robot.send_action

    def logged(command, **kwargs):
        send(command, **kwargs)
        log.append((env.env._joint_degrees(), list(command.values())))

    env.env.robot.send_action = logged
    for key, demo in demos.items():
        pair = demo["queen"] + demo["king"]
        try:
            env.reset(pair, start_state=env.planner.home)
        except ValueError as reason:
            rows.append({"demo": key, "pair": pair, "problem": str(reason)})
            continue
        log.clear()
        done, info = False, {}
        while not done:
            _, _, done, info = env.step(np.zeros(6))
        state, action = (np.array(x, dtype=float) for x in zip(*log))
        ours, _ = motion(state, action, pair, kin)
        rows.append({"demo": key, "pair": pair, "success": bool(info["success"]),
                     "error_mm": env.env.checker.result()["queen_e5_error_mm"], "ours": ours, "theirs": demo})
    env.close()
    return rows


def show_demos(rows: list[dict]) -> None:
    def numbers(m):
        push = m["push"]
        return [m["grasp"]["height_mm"], m["grasp"]["lean_deg"], push["cross"][2], push["speed_mm_s"],
                push["end"][0], push["direction_deg"], m["place"]["height_mm"], *m["place"]["off_mm"],
                m["times_s"]["release"] - m["times_s"]["hold"]]

    names = ("grasp z", "lean", "push z", "mm/s", "behind", "angle", "place z", "off x", "off y", "seconds")
    print("computed track (simulated arm) / demo; mm, deg; behind = follow-through, seconds = grasp to release")
    print(f"{'demo':10s} {'pair':5s} " + " ".join(f"{n:>11s}" for n in names))
    diff = []
    for r in rows:
        if "ours" not in r:
            print(f"{r['demo']:10s} {r['pair']:5s} {r['problem']}")
            continue
        a, b = numbers(r["ours"]), numbers(r["theirs"])
        diff.append(np.subtract(a, b))
        cells = " ".join(f"{x:5.0f}/{y:<5.0f}" if i < 9 else f"{x:5.1f}/{y:<5.1f}" for i, (x, y) in enumerate(zip(a, b)))
        print(f"{r['demo']:10s} {r['pair']:5s} {cells}  Queen off by {r['error_mm']:.1f} mm {'' if r['success'] else 'FAILED'}")
    print(f"{'median difference':16s} " + " ".join(f"{v:11.1f}" for v in np.median(diff, axis=0)))


def show(name: str, summary: dict) -> None:
    n = summary["episodes"]
    print(f"{name}: success {summary['success']:.0%} of {n} (+- {100 * np.sqrt(0.25 / n):.0f} %), return "
          f"{summary['ret']:.2f}, Queen off by {summary['queen_error_mm_median']:.1f} mm, failed "
          f"{summary['failed_checks']}", flush=True)
    if len(summary["pairs"]) > 20:
        wrong = [pair for pair, s in summary["pairs"].items() if s["success"] < 1.0]
        print(f"   {len(summary['pairs'])} pairs, not always successful: {' '.join(wrong) or 'none'}", flush=True)
        return
    for pair, s in summary["pairs"].items():
        ok = "-" if s["error_mm_when_ok"] is None else f"{s['error_mm_when_ok']:.1f}"
        print(f"   {pair[:2]}->{pair[2:]}  {s['success']:4.0%} of {s['episodes']:3d}  King falls {s['toppled']:4.0%}  "
              f"Queen off by {s['error_mm_median']:5.1f} mm (successes {ok})", flush=True)


def paired(name: str, rows: list[dict], other: str, reference: list[dict]) -> str:
    """Two drivers on the same episodes: how often only one succeeds (sign test) and whose Queen stands closer."""
    pairs = list(zip(rows, reference, strict=True))
    only = sum(a["success"] and not b["success"] for a, b in pairs), sum(b["success"] and not a["success"] for a, b in pairs)
    p = min(1.0, 2.0 * sum(math.comb(sum(only), k) for k in range(min(only) + 1)) / 2 ** sum(only))
    error = np.array([[r["queen_e5_error_mm"] for r in pair] for pair in pairs if pair[0]["success"] and pair[1]["success"]])
    closer = f"{(error[:, 0] < error[:, 1]).mean():.0%}" if len(error) else "-"
    medians = " / ".join(f"{v:.1f}" for v in np.median(error, axis=0)) if len(error) else "-"
    return (f"{name} against {other}, same {len(pairs)} episodes: only {name} succeeds in {only[0]}, only {other} in "
            f"{only[1]} (p = {p:.2f}); where both succeed the Queen is off by {medians} mm, {name} closer in {closer}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("eval", "old", "demos"))
    parser.add_argument("--policy", type=Path, help="eval: network; old: its recorded tracks are driven")
    parser.add_argument("--what", nargs="*", choices=tuple(FIXED), default=[], help="fixed drivers without a network")
    parser.add_argument("--pairs", nargs="+", default=["test"], help="train, test, all, new (200 never seen) or pairs like d4c5")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--eval-seed", type=int, default=9000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--scene", choices=tuple(DR_SCENES), default="real_sharp")
    parser.add_argument("--no-aim", action="store_true", help="track for the drawn board, not for its mean position")
    parser.add_argument("--pause", type=int, nargs=2, default=PAUSE_FRAMES, metavar=("MIN", "MAX"),
                        help="30 Hz frames the arm waits before a control step (default as measured, 0 0 = none)")
    parser.add_argument("--out", type=Path, help="JSON with all episodes")
    args = parser.parse_args()
    if args.cmd == "demos":
        show_demos(compare_with_demos())
        return
    pairs = [q for p in args.pairs for q in PAIR_SETS.get(p, (p,))]
    policy, result = None, {}
    if args.policy:
        from qk_vision_models import load_policy

        policy = load_policy(args.policy)
    options = {"scene": args.scene, "pause": tuple(args.pause)}
    if args.cmd == "old":
        runs = [({"recorded": "track"}, ["d5e5"], {"recorded": policy.meta["track_ids"], **options})]
    else:                         # track and expert always drive the computed track, also next to a network without it
        options["aim"] = not args.no_aim
        runs = [({k: k for k in args.what}, pairs, {"render_images": False, **options})]
        if policy:
            runs.append(({"policy": policy}, pairs, {"track": policy.meta.get("track", True), **options}))
    for drivers, squares, kwargs in runs:
        if not drivers:
            continue
        pool = GoalEvalPool(args.workers, squares, **kwargs)
        try:
            for name, what in drivers.items():
                summary, rows = pool.evaluate(what, args.episodes, args.eval_seed)
                show(f"{name} ({args.scene})", summary)
                result[name] = {"summary": summary, "episodes": rows}
        finally:
            pool.close()
    if "policy" in result and "track" in result:
        print(paired("policy", result["policy"]["episodes"], "track", result["track"]["episodes"]), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result) + "\n", encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
