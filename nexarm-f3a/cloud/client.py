"""Control the NexArm with FLUX 3 Action running behind cloud/server.py. Runs on the laptop.

Adopted from mariorch22/lerobot-nexarm (cloud/client.py, Apache-2.0) and extended with
full-chunk step/excursion safety checks and --port override.

    python cloud/client.py --task "put the small box on top of the big box" --fake-robot
    python cloud/client.py --task "..." --config config/inference.yaml
    python cloud/client.py --task "..." --config config/inference.yaml --execute

Without --execute nothing is sent to the arm: plans are only requested, checked and logged.
--fake-robot needs no arm and no cameras; it tests the server and the tunnel end to end.
--sim SCENE.xml drives a simulated NexArm in MuJoCo instead (see cloud/sim.py).

Loop: observe -> ask the server for 32 commands -> check the full plan -> send them at 30 Hz
while recording every tick -> repeat with the last 8 ticks as history. While the server is
planning, no command is sent and the arm holds its position.

Every run is recorded to outputs/runs/<time>_<mode>/ (switch off with --no-record):
ticks/<tick>_scene.jpg and _wrist.jpg are the exact 256x256 images the model receives, ticks.jsonl
holds the arm state per tick and flags repeated camera images, plans.jsonl holds all 32 commands
of every plan and the 8 ticks the model saw. Review a run with cloud/review_run.py.
"""

import argparse
import base64
import collections
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from lerobot.utils.robot_utils import precise_sleep

from lerobot_robot_nexarm.bus import JOINT_NAMES

KEYS = [f"{name}.pos" for name in JOINT_NAMES]  # arm joints in degrees, gripper 0..100
HISTORY = 8  # consecutive control ticks the SO-101 checkpoint is conditioned on (n_obs_steps)


def encode_image(rgb: np.ndarray, quality: int = 90) -> str:
    """Squash to 256x256 (what the model uses anyway) and encode as base64 JPEG."""
    small = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])  # OpenCV wants BGR
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(jpeg.tobytes()).decode()


def jump(state: list[float], command: list[float], arm_limit: float, gripper_limit: float) -> str | None:
    """Describe the first joint whose command is too far from the measured state, if any."""
    for name, measured, target in zip(JOINT_NAMES, state, command, strict=True):
        limit = gripper_limit if name == "gripper" else arm_limit
        if abs(target - measured) > limit:
            return f"{name}: measured {measured:.1f}, commanded {target:.1f} (limit {limit:g})"
    return None


def load_joint_limits(path: Path) -> dict[str, tuple[float, float]]:
    """Joint ranges of the training data as written by cloud/make_joint_limits.py."""
    joints = json.loads(path.read_text(encoding="utf-8"))["joints"]
    return {name: (float(low), float(high)) for name, (low, high) in joints.items()}


def out_of_range(
    commands: list[list[float]], limits: dict[str, tuple[float, float]], margin: float
) -> str | None:
    """Describe the first arm command outside the training range plus margin, if any.

    The jump guards only limit how fast the arm moves; a plan can still creep, a few degrees per
    plan, into poses the model never saw and where it may hit itself. The gripper is not checked:
    closing it fully is harmless and the plugin clips it to the calibrated range.
    """
    for step, command in enumerate(commands):
        for name, target in zip(JOINT_NAMES, command, strict=True):
            if name == "gripper" or name not in limits:
                continue
            low, high = limits[name]
            if target < low - margin or target > high + margin:
                return (
                    f"step {step} {name}: target {target:.1f} outside training range "
                    f"{low:.1f}..{high:.1f} (+-{margin:g})"
                )
    return None


def check_plan(
    state: list[float],
    commands: list[list[float]],
    arm_jump: float,
    gripper_jump: float,
    step_arm_jump: float = 10.0,
    step_gripper_jump: float = 25.0,
    chunk_arm_span: float = 45.0,
    chunk_gripper_span: float = 60.0,
) -> str | None:
    """Validate the full 32-command chunk before sending any action to the arm."""
    if not commands:
        return "server returned empty commands"
    problem = jump(state, commands[0], arm_jump, gripper_jump)
    if problem:
        return problem
    if step_arm_jump > 0 or step_gripper_jump > 0:
        for idx, (prev, nxt) in enumerate(zip(commands, commands[1:], strict=False)):
            for name, a, b in zip(JOINT_NAMES, prev, nxt, strict=True):
                limit = step_gripper_jump if name == "gripper" else step_arm_jump
                if limit > 0 and abs(b - a) > limit:
                    return (
                        f"step {idx} -> {idx + 1} {name}: {a:.1f} -> {b:.1f} "
                        f"(step limit {limit:g})"
                    )
    if chunk_arm_span > 0 or chunk_gripper_span > 0:
        for idx, cmd in enumerate(commands):
            for name, measured, target in zip(JOINT_NAMES, state, cmd, strict=True):
                limit = chunk_gripper_span if name == "gripper" else chunk_arm_span
                if limit > 0 and abs(target - measured) > limit:
                    return (
                        f"step {idx} {name}: measured {measured:.1f}, target {target:.1f} "
                        f"(chunk span limit {limit:g})"
                    )
    return None


def http_predict(url: str, timeout: float):
    """Return predict(task, frames) -> response dict for a running server."""

    def predict(task: str, frames: list[dict]) -> dict:
        body = json.dumps({"task": task, "frames": frames}).encode()
        request = urllib.request.Request(f"{url}/predict", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    return predict


class FakeRobot:
    """Stands in for the follower: grey images, and it 'moves' exactly to every command."""

    def __init__(self):
        self.state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
        self.image = np.full((480, 640, 3), 128, dtype=np.uint8)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_observation(self) -> dict:
        return {**dict(zip(KEYS, self.state, strict=True)), "scene": self.image, "wrist": self.image}

    def send_action(self, action: dict) -> dict:
        self.state = [float(action[key]) for key in KEYS]
        return action


class Client:
    def __init__(
        self,
        robot,
        predict,
        task: str,
        *,
        execute: bool = False,
        fps: float = 30.0,
        arm_jump: float = 15.0,
        gripper_jump: float = 30.0,
        step_arm_jump: float = 10.0,
        step_gripper_jump: float = 25.0,
        chunk_arm_span: float = 45.0,
        chunk_gripper_span: float = 60.0,
        jpeg_quality: int = 90,
        log_path: Path | None = None,
        record_dir: Path | None = None,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        range_margin: float = 5.0,
    ):
        self.joint_limits, self.range_margin = joint_limits, range_margin
        self.robot, self.predict, self.task, self.execute = robot, predict, task, execute
        self.fps, self.arm_jump, self.gripper_jump = fps, arm_jump, gripper_jump
        self.step_arm_jump, self.step_gripper_jump = step_arm_jump, step_gripper_jump
        self.chunk_arm_span, self.chunk_gripper_span = chunk_arm_span, chunk_gripper_span
        self.jpeg_quality = jpeg_quality
        self.log_path = log_path
        self.frames = collections.deque(maxlen=HISTORY)  # the newest ticks, oldest first
        self.last_command = None  # what was really sent to the arm; stays None in dry-run
        # Optional run recording: every tick's camera images (exactly the JPEGs the model gets),
        # arm state and the full plans. Ticks are buffered in memory while the arm moves and only
        # written while waiting for the server, so the 30 Hz loop is not slowed down.
        self.record_dir = record_dir
        self.tick = 0
        self.plan = 0  # plan whose commands are being sent; 0 before the first plan
        self.frame_ticks = collections.deque(maxlen=HISTORY)  # tick numbers of self.frames
        self.pending_ticks: list[dict] = []
        self.previous_images: dict[str, str] = {}
        if record_dir is not None:
            (record_dir / "ticks").mkdir(parents=True, exist_ok=True)

    def observe(self) -> list[float]:
        """Read the arm and both cameras and remember this tick for the next plan."""
        observation = self.robot.get_observation()
        state = [float(observation[key]) for key in KEYS]
        frame = {
            "image_scene": encode_image(observation["scene"], self.jpeg_quality),
            "image_wrist": encode_image(observation["wrist"], self.jpeg_quality),
            "state": state,
            "last_command": self.last_command,
        }
        self.frames.append(frame)
        self.tick += 1
        self.frame_ticks.append(self.tick)
        if self.record_dir is not None:
            self.pending_ticks.append({"tick": self.tick, "time": time.time(), "plan": self.plan, **frame})
        return state

    def flush_recording(self) -> None:
        """Write buffered ticks to record_dir: one JPEG per camera and one line in ticks.jsonl."""
        if self.record_dir is None or not self.pending_ticks:
            return
        with (self.record_dir / "ticks.jsonl").open("a", encoding="utf-8") as lines:
            for entry in self.pending_ticks:
                row = {key: entry[key] for key in ("tick", "time", "plan", "state", "last_command")}
                for camera in ("scene", "wrist"):
                    encoded = entry[f"image_{camera}"]
                    name = f"ticks/{entry['tick']:06d}_{camera}.jpg"
                    (self.record_dir / name).write_bytes(base64.b64decode(encoded))
                    row[camera] = name
                    # A repeated image means the camera delivered no new frame for this tick.
                    row[f"{camera}_repeat"] = self.previous_images.get(camera) == encoded
                    self.previous_images[camera] = encoded
                lines.write(json.dumps(row) + "\n")
        self.pending_ticks.clear()

    def record_plan(self, **entry) -> None:
        if self.record_dir is not None:
            with (self.record_dir / "plans.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")

    def log(self, **entry):
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")

    def run(self, duration: float | None = None) -> str:
        """Plan and execute until something stops the loop; return the reason."""
        try:
            reason = self._run(duration)
        finally:
            self.flush_recording()  # also after Ctrl+C or an exception
        self.record_plan(time=time.time(), stopped=reason)
        return reason

    def _run(self, duration: float | None) -> str:
        end = None if duration is None else time.perf_counter() + duration
        state = self.observe()
        plan = 0
        while end is None or time.perf_counter() < end:
            self.flush_recording()  # the arm is not moving now; disk writes cannot delay commands
            seen_ticks = list(self.frame_ticks)
            start = time.perf_counter()
            try:
                answer = self.predict(self.task, list(self.frames))
            except OSError as exc:  # timeout, connection refused, HTTP error
                return f"server: {exc}"
            latency = time.perf_counter() - start
            commands = answer["commands"]
            plan += 1
            self.record_plan(
                time=time.time(),
                plan=plan,
                task=self.task,
                executed=self.execute,
                latency_s=latency,
                server_s=answer.get("seconds"),
                history_ticks=seen_ticks,
                state=state,
                commands=commands,
            )
            self.log(
                time=time.time(),
                plan=plan,
                task=self.task,
                executed=self.execute,
                latency_s=latency,
                server_s=answer.get("seconds"),
                state=state,
                first=commands[0] if commands else None,
                last=commands[-1] if commands else None,
            )
            problem = check_plan(
                state,
                commands,
                self.arm_jump,
                self.gripper_jump,
                self.step_arm_jump,
                self.step_gripper_jump,
                self.chunk_arm_span,
                self.chunk_gripper_span,
            )
            if problem:
                self.record_plan(time=time.time(), plan=plan, rejected="jump guard", problem=problem)
                return f"jump guard rejected plan {plan}: {problem}"
            if self.joint_limits:
                problem = out_of_range(commands, self.joint_limits, self.range_margin)
                if problem:
                    self.log(time=time.time(), plan=plan, rejected="range guard", problem=problem)
                    self.record_plan(time=time.time(), plan=plan, rejected="range guard", problem=problem)
                    return f"range guard rejected plan {plan}: {problem}"
            self.plan = plan  # ticks from here on belong to this plan
            # The plan is anchored to `state`; a single garbled position reply can make that state
            # wrong while all values stay in range, and then the guard above compares the plan with
            # the same wrong value. Check the first command again against a fresh, independent read.
            fresh = self.observe()
            problem = jump(fresh, commands[0], self.arm_jump, self.gripper_jump)
            if problem:
                self.log(time=time.time(), plan=plan, rejected="fresh state check", state=state, fresh=fresh)
                self.record_plan(time=time.time(), plan=plan, rejected="fresh state check", problem=problem, fresh=fresh)
                return (
                    f"fresh state check rejected plan {plan}: {problem} "
                    f"(planned from {[round(v, 1) for v in state]}, arm now at {[round(v, 1) for v in fresh]})"
                )
            state = fresh

            chunk_start = time.perf_counter()
            done = 0
            for step, command in enumerate(commands):
                if end is not None and time.perf_counter() >= end:
                    break
                done += 1
                if self.execute:
                    # The plugin clips to the calibrated range and returns what it really sent.
                    sent = self.robot.send_action(dict(zip(KEYS, command, strict=True)))
                    self.last_command = [float(sent[key]) for key in KEYS]
                precise_sleep(max(0.0, chunk_start + (step + 1) / self.fps - time.perf_counter()))
                state = self.observe()
            rate = done / max(time.perf_counter() - chunk_start, 1e-9)
            mode = "sent" if self.execute else "dry-run"
            print(
                f"plan {plan}: {latency:.2f} s, {mode} at {rate:.1f} Hz, "
                f"first {[round(v, 1) for v in commands[0]]}",
                flush=True,
            )
        return "duration reached"


def load_follower(config_path: Path, port: str | None = None):
    """Build the follower from the `robot` section of a LeRobot YAML. Opens no hardware yet."""
    import draccus
    from draccus.cfgparsing import load_config
    from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401 (registers the camera type)
    from lerobot.robots import RobotConfig

    from lerobot_robot_nexarm import NexArmFollower
    from lerobot_robot_nexarm.calibration import load_calibration

    with config_path.open(encoding="utf-8") as stream:
        config = draccus.decode(RobotConfig, load_config(stream, file=config_path)["robot"])
    if port:
        config.port = port
    if config.calibration_dir is not None and not Path(config.calibration_dir).is_absolute():
        rel = Path(config.calibration_dir)
        if not (rel / f"{config.id}.json").is_file():
            for base in (config_path.resolve().parent.parent, config_path.resolve().parent):
                candidate = base / rel
                if (candidate / f"{config.id}.json").is_file():
                    config.calibration_dir = candidate
                    break
    missing = {"scene", "wrist"} - set(config.cameras)
    if missing:
        raise ValueError(f"{config_path}: robot.cameras must define 'scene' and 'wrist', missing {missing}")
    robot = NexArmFollower(config)
    # Fail here with a clear message; connect() would otherwise start the calibration dialog.
    load_calibration(robot.calibration_fpath)
    return robot


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--task", required=True, help="English instruction for the model")
    parser.add_argument("--config", type=Path, help="LeRobot YAML with the robot section")
    parser.add_argument("--port", help="override robot.port from --config, e.g. COM10")
    parser.add_argument("--fake-robot", action="store_true", help="no arm, no cameras")
    parser.add_argument("--sim", type=Path, help="MuJoCo scene.xml of the NexArm model (see cloud/sim.py)")
    parser.add_argument("--video", type=Path, help="with --sim: save scene and wrist view as MP4")
    parser.add_argument("--execute", action="store_true", help="really send commands to the arm")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds (default 30)")
    parser.add_argument("--timeout", type=float, default=5.0, help="seconds to wait for a plan (default 5)")
    parser.add_argument("--arm-jump", type=float, default=15.0, help="first-command limit in degrees (default 15)")
    parser.add_argument(
        "--gripper-jump", type=float, default=30.0, help="first-command gripper limit in percent points (default 30)"
    )
    parser.add_argument(
        "--step-arm-jump",
        type=float,
        default=10.0,
        help="max degrees between consecutive steps in a chunk, 0 disables (default 10)",
    )
    parser.add_argument(
        "--step-gripper-jump",
        type=float,
        default=25.0,
        help="max gripper delta between consecutive steps in a chunk, 0 disables (default 25)",
    )
    parser.add_argument(
        "--chunk-arm-span",
        type=float,
        default=45.0,
        help="max arm excursion from measured state across a chunk, 0 disables (default 45)",
    )
    parser.add_argument(
        "--chunk-gripper-span",
        type=float,
        default=60.0,
        help="max gripper excursion from measured state across a chunk, 0 disables (default 60)",
    )
    parser.add_argument("--log", type=Path, default=Path("outputs/cloud_client.jsonl"))
    parser.add_argument(
        "--record-dir",
        type=Path,
        help="where to save camera images, states and full plans (default outputs/runs/<time>_<mode>)",
    )
    parser.add_argument("--no-record", action="store_true", help="do not save camera images and plans")
    parser.add_argument(
        "--joint-limits",
        type=Path,
        default=Path("config/joint_limits.json"),
        help="training joint ranges for the range guard (create with cloud/make_joint_limits.py)",
    )
    parser.add_argument(
        "--range-margin",
        type=float,
        default=5.0,
        help="degrees a plan may go beyond the training range before the run stops (default 5)",
    )
    parser.add_argument("--no-range-guard", action="store_true", help="do not check plans against joint limits")
    args = parser.parse_args()
    if args.fake_robot and (args.config is not None or args.sim is not None):
        parser.error("--fake-robot cannot be combined with --config or --sim")
    if not args.fake_robot and args.config is None and args.sim is None:
        parser.error("give one of --config, --fake-robot or --sim (optional: --sim with --config)")
    joint_limits = None
    if not args.no_range_guard:
        if args.joint_limits.is_file():
            joint_limits = load_joint_limits(args.joint_limits)
        elif args.execute and not args.fake_robot and not args.sim:
            parser.error(
                f"{args.joint_limits} is missing, so plans cannot be checked against the training range. "
                "Create it with: python cloud/make_joint_limits.py <dataset> (or pass --no-range-guard)"
            )
        else:
            print(f"WARNING: {args.joint_limits} not found, range guard is off", flush=True)

    if args.sim:
        cloud_dir = str(Path(__file__).resolve().parent)
        if cloud_dir not in sys.path:
            sys.path.insert(0, cloud_dir)
        from sim import MujocoRobot  # needs mujoco: uv run --project plugin --with mujoco python cloud/client.py ...

        robot = MujocoRobot(args.sim, args.video, config_path=args.config)
    else:
        robot = FakeRobot() if args.fake_robot else load_follower(args.config, port=args.port)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    record_dir = None
    if not args.no_record:
        mode = "execute" if args.execute else "fake" if args.fake_robot else "sim" if args.sim else "dryrun"
        record_dir = args.record_dir or Path("outputs/runs") / f"{time.strftime('%Y%m%d_%H%M%S')}_{mode}"
        record_dir.mkdir(parents=True, exist_ok=True)
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        (record_dir / "run.json").write_text(
            json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, **settings}, indent=2),
            encoding="utf-8",
        )
    client = Client(
        robot,
        http_predict(args.url, args.timeout),
        args.task,
        execute=args.execute,
        arm_jump=args.arm_jump,
        gripper_jump=args.gripper_jump,
        step_arm_jump=args.step_arm_jump,
        step_gripper_jump=args.step_gripper_jump,
        chunk_arm_span=args.chunk_arm_span,
        chunk_gripper_span=args.chunk_gripper_span,
        log_path=args.log,
        record_dir=record_dir,
        joint_limits=joint_limits,
        range_margin=args.range_margin,
    )
    print(
        "EXECUTE: commands are sent to the arm." if args.execute else "Dry-run: nothing is sent to the arm."
    )
    if record_dir is not None:
        print(f"Recording camera images, states and plans to {record_dir}", flush=True)
    if joint_limits is not None:
        print(f"Range guard: {args.joint_limits} +-{args.range_margin:g} deg", flush=True)
    robot.connect()  # the real follower switches torque on and holds its position, also in dry-run
    try:
        print("Stopped:", client.run(args.duration))
    except KeyboardInterrupt:
        print("Stopped: Ctrl+C")
    finally:
        robot.disconnect()  # the arm keeps holding its position (disable_torque_on_disconnect: false)


if __name__ == "__main__":
    main()
