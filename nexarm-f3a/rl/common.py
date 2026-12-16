"""Paths and shared constants of the RL pipeline. Import this first: it puts cloud/ on sys.path."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
REPO = RL_DIR.parent                      # nexarm-f3a/
CLOUD_DIR = REPO / "cloud"
for _p in (CLOUD_DIR, RL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if str(REPO) not in sys.path:             # sim_v3.build_scene (Queens Kiss V3 scene)
    sys.path.append(str(REPO))


def _headless_plugin_shim() -> None:
    """Make cloud/sim.py importable on a GPU node without LeRobot (sztu-gpu training venv).

    sim.py only needs lerobot_robot_nexarm.bus / .calibration; the package __init__ pulls in the
    LeRobot robot classes. Only when `lerobot` is missing: register the plugin package without running
    its __init__ and give calibration.py the two LeRobot names it imports. No effect where LeRobot exists.
    """
    import importlib.util
    import types

    if importlib.util.find_spec("lerobot") is not None or "lerobot_robot_nexarm" in sys.modules:
        return
    src = REPO / "plugin" / "src" / "lerobot_robot_nexarm"
    if not src.is_dir():
        return
    from dataclasses import dataclass

    @dataclass
    class MotorCalibration:   # same fields as lerobot.motors.MotorCalibration
        id: int
        drive_mode: int
        homing_offset: int
        range_min: int
        range_max: int

    def enter_pressed() -> bool:
        return False

    stubs = {"lerobot": {}, "lerobot.motors": {"MotorCalibration": MotorCalibration},
             "lerobot.utils": {}, "lerobot.utils.utils": {"enter_pressed": enter_pressed}}
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        if "." not in name or name == "lerobot.utils":
            module.__path__ = []
        sys.modules[name] = module
    package = types.ModuleType("lerobot_robot_nexarm")
    package.__path__ = [str(src)]
    sys.modules["lerobot_robot_nexarm"] = package


_headless_plugin_shim()

TASK_FILE = RL_DIR / "pawn_task.json"     # written by make_demos.py, read by the environment
OUT_DIR = REPO / "outputs" / "rl"         # demos, models, curves (git-ignored)
DEMO_FILE = OUT_DIR / "demos.npz"
# Replay version 2 uses recomputed MuJoCo constants, bounded tracking and the new reward.
REPLAY_VERSION = 2
PAWN_LIMIT_M = 1.0  # per axis relative to the goal, far outside this tabletop task
PAWN_FEATURE_SCALE = 10.0

# The real recordings, LeRobot v3 in the SO-101 joint frame (see TRAINING_nexarm_chess_v2_so101.md).
DEFAULT_SOURCE = Path(os.environ.get(
    "NEXARM_V2_SOURCE",
    r"H:\Meine Ablage\01_STUDIUM_HKA\03_WS_26_27_Shenzhen\Reinforcement_Learning\FluxAction"
    r"\lerobot\local\nexarm_chess_v2_so101",
))
DATASET_NAME = "nexarm_chess_v2_so101"    # selects the V2 profile in config/sim_camera.json

# The 66 of 71 training episodes that pass check_pawn_replays.py with the V2 profile and
# --drive state (outputs/physics_v26/default_ids.txt, simulation_data/V2.md, phase 2.6).
# Excluded: 3, 9, 25, 27, 35 (a jaw touches a neighbouring pawn).
# Never use the 19 evaluation episodes 40-45, 70-75, 83-89: they are held out for FLUX.3.
DEMO_IDS = [
    0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28, 29,
    30, 31, 32, 33, 34, 36, 37, 38, 39, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
    61, 62, 63, 64, 65, 66, 67, 68, 69, 76, 77, 78, 79, 80, 81, 82,
]
EVAL_IDS = [*range(40, 46), *range(70, 76), *range(83, 90)]

# Course code of Lab 12 (SAC/PPO loops, replay buffers, evaluation, plots). It is not copied into
# this repo; set LAB12_DIR if it lives somewhere else on your machine.
DEFAULT_LAB12_DIR = Path(r"C:\SZTU\Reinforcment Learning\Lap Sessions\Week12\Lab12_Vision_DRL_en")


def validate_replay(data, env, version, randomized, n_ep):
    """Refuse stale or broken SAC buffers before writing any rows to replay."""
    import numpy as np

    if version != REPLAY_VERSION:
        raise ValueError("Incompatible replay version. Regenerate demos with collect_demos.py or make_demos.py.")
    # BC may start with clean demonstrations in a randomized environment. Residual
    # demos are collected under the same conditions as the online rollouts.
    if randomized is None or (bool(randomized) != env.randomize and
                              (hasattr(env, "tracker") or not env.randomize)):
        raise ValueError("Demo randomization does not match training. Recollect with matching --no-dr.")
    n = len(data["s"])
    if not n or n % env.horizon or not 0 < n // env.horizon <= n_ep:
        raise ValueError("Expected complete, nonempty demo episodes")
    for key, values in data.items():
        shape = {"s": (n, env.obs_dim), "s2": (n, env.obs_dim), "a": (n, env.act_dim)}.get(key, (n,))
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid replay array {key}: expected finite {shape}")
    if data["ok"].dtype != np.bool_ or np.any(np.abs(data["a"]) > 1):
        raise ValueError("Invalid replay success mask or actions")
    for key in ("s", "s2"):
        if np.any(np.abs(data[key][:, -9:-6]) > PAWN_LIMIT_M * PAWN_FEATURE_SCALE):
            raise ValueError(f"Implausible pawn position in {key}. Regenerate the demo cache.")
    times = data["s"][:, 16].reshape(-1, env.horizon)
    if not np.allclose(times, np.arange(env.horizon) / env.horizon):
        raise ValueError("Incomplete or misaligned replay episodes")


def load_demo_cache(env, buffer, success_buffer=None, *args, cache="demos.npz", verbose=True, **kwargs):
    """Drop-in for lab12_util.collect_demos when the cache exists, with the same result.

    The course version reads z["s"][i] per transition; on a compressed .npz every such access
    decompresses the whole array again (15 minutes for our 20 000 transitions). This copies each
    array into the buffers once.
    """
    import numpy as np

    if not os.path.exists(cache):
        raise FileNotFoundError(f"{cache}: collect the demonstrations first (rl/collect_demos.py)")
    with np.load(cache) as z:
        data = {k: z[k] for k in ("s", "a", "R", "s2", "disc", "d", "ok")}
        n_ep, n_ok = int(z["n_ep"]), int(z["n_ok"])
        if env is not None:
            validate_replay(data, env, z.get("replay_version"), z.get("randomized"), n_ep)
    for buf, mask in ((buffer, np.ones(len(data["s"]), dtype=bool)), (success_buffer, data["ok"])):
        if buf is None:
            continue
        n = int(mask.sum())
        if buf.size or n > buf.capacity:
            raise ValueError("Expected an empty replay buffer with room for all demos")
        buf.s[:n], buf.a[:n], buf.s2[:n] = data["s"][mask], data["a"][mask], data["s2"][mask]
        buf.R[:n, 0], buf.disc[:n, 0], buf.d[:n, 0] = data["R"][mask], data["disc"][mask], data["d"][mask]
        buf.ptr, buf.size = n % buf.capacity, n
    if verbose:
        print(f"demos: from {cache}, loaded {len(data['s'])} samples ({int(data['ok'].sum())} from "
              f"successful episodes)", flush=True)
    return n_ep, n_ok


def load_course():
    """Import the course-provided lab12_util.py (unmodified) and return the module."""
    lab_dir = Path(os.environ.get("LAB12_DIR", DEFAULT_LAB12_DIR))
    path = lab_dir / "lab12_util.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"Course file not found: {path}. Set LAB12_DIR to the folder with lab12_util.py (Lab 12)."
        )
    if "lab12_util" in sys.modules:
        return sys.modules["lab12_util"]
    spec = importlib.util.spec_from_file_location("lab12_util", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["lab12_util"] = module
    spec.loader.exec_module(module)
    return module
