"""Dress rehearsal for the real arm: cloud/client.py's control loop against a running server, with
the calibrated twin playing the arm. Afterwards the ten checks of the move, as in the simulator.

It uses the client's own Client class with every plan check (first-command jump, step limit, chunk
span, range guard, fresh-state check) and the joint limits the real run uses, talks to the server
over HTTP like the real run, and drives PawnMoveEnv's robot (V2 profile, calibrated motor response).
What it cannot test is the hardware itself.

By default the twin sends grey camera images, because the rl/ policies do not read them and
rendering both cameras costs ~1 s per 30 Hz tick on the laptop (13 min per episode instead of ~1).
--render sends the real rendered views (needed for an image model such as FLUX).

    terminal 1: uv run --project plugin --with mujoco --with fastapi --with uvicorn python cloud/server.py ^
                    --rl-policy outputs/rl/sac/residual_seed0/policy.pt
    terminal 2: uv run --project plugin --with mujoco python rl/check_deployment.py --move e2-e4 --episodes 3
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import common
import numpy as np
from move_checker import task_text

CLIENT_LIMITS = common.REPO / "config" / "joint_limits_rl.json"


class EpisodeOver(Exception):
    """Raised by the twin when the episode length is reached, to end client.run()."""


class TwinArm:
    """The robot interface the client expects, backed by PawnMoveEnv's simulated arm."""

    GREY = np.full((256, 256, 3), 128, dtype=np.uint8)

    def __init__(self, env, max_frames: int, render: bool = False):
        self.env, self.max_frames, self.frames, self.render = env, max_frames, 0, render

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_observation(self) -> dict:
        robot = self.env.robot
        if self.render:
            return robot.get_observation()
        from sim import KEYS
        state = robot.from_sim(robot.data.qpos[robot.qpos])
        return {**dict(zip(KEYS, state, strict=True)), "scene": self.GREY, "wrist": self.GREY}

    def send_action(self, action: dict) -> dict:
        if self.frames >= self.max_frames:
            raise EpisodeOver
        env, checker = self.env, self.env.checker
        checker.frame = self.frames
        expected_time = env.robot.data.time + 1 / env.robot.fps
        sent = env.robot.send_action(action, on_substep=checker.observe)
        self.frames += 1
        if not env.physics_stable(expected_time):
            raise FloatingPointError(f"unstable twin at frame {self.frames}")
        return sent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--move", default="e2-e4")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", choices=("home", "demo"), default="home",
                        help="home = start_pose of the joint limits, as client.py --home does on the real arm")
    parser.add_argument("--dr", action="store_true", help="randomize the twin (pawn, board, friction, ...)")
    parser.add_argument("--joint-limits", type=Path, default=CLIENT_LIMITS)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--render", action="store_true", help="send rendered camera views (slow)")
    args = parser.parse_args()

    import client as cl
    from pawn_env import PawnMoveEnv

    health = cl.server_health(args.url)
    print(cl.describe_server(health), flush=True)
    if health is None or health.get("status") != "ready":
        raise SystemExit(f"no ready server at {args.url}")
    mismatch = cl.frame_mismatch(args.joint_limits, health)
    if mismatch:
        raise SystemExit(f"client.py would refuse --execute: {mismatch}")
    limits = cl.load_joint_limits(args.joint_limits)
    home = cl.load_start_pose(args.joint_limits)

    env = PawnMoveEnv(randomize=args.dr, p_home=1.0 if args.start == "home" else 0.0)
    start, end = args.move.split("-")
    results = []
    for i in range(args.episodes):
        env.rng = np.random.default_rng([args.seed, i])
        env.reset(move=args.move, start_state=home if args.start == "home" else None)
        if args.render:
            env.start_recording()        # creates the renderers; keeps the episode state
        arm = TwinArm(env, env.horizon * 3, render=args.render)
        client = cl.Client(arm, cl.http_predict(args.url, args.timeout), task_text(start, end), execute=True,
                           joint_limits=limits)
        t0 = time.time()
        try:
            reason = client.run(duration=None)
        except EpisodeOver:
            reason = "episode length reached"
        except FloatingPointError as exc:
            results.append(False)
            print(f"episode {i}: fail (physics_stable), {exc}", flush=True)
            continue
        result = env.checker.result()
        results.append(bool(result["passed"]) and arm.frames == arm.max_frames)
        print(f"episode {i}: {'SUCCESS' if results[-1] else 'fail'} ({result['failed_checks'] or 'all checks pass'}, "
              f"lift {result['lift_mm']} mm); "
              f"client stopped: {reason}; {arm.frames} commands, {time.time() - t0:.0f} s", flush=True)
    print(f"{sum(results)}/{len(results)} successful", flush=True)


if __name__ == "__main__":
    main()
