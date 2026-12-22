"""Control the NexArm with FLUX 3 Action running behind cloud/server.py. Runs on the laptop.

Adopted from mariorch22/lerobot-nexarm (cloud/client.py, Apache-2.0) and extended with
full-chunk step/excursion safety checks and --port override.

    python cloud/client.py --task "put the small box on top of the big box" --fake-robot
    python cloud/client.py --task "..." --config config/inference.yaml
    python cloud/client.py --task "..." --config config/inference.yaml --execute
    python cloud/client.py --task "..." --config config/inference.yaml --execute --home

Without --execute nothing is sent to the arm: plans are only requested, checked and logged.
--home first drives the arm slowly to the training start pose (start_pose in config/joint_limits.json,
or --home-pose) and checks that it got there; the model's history starts only after that move.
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
import http.client
import json
import math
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


def encode_image(rgb: np.ndarray, quality: int = 90, size: tuple[int, int] | None = (256, 256)) -> str:
    """Squash to `size` (default 256x256, what the model uses anyway; None = native) and encode as base64 JPEG."""
    small = rgb if size is None or tuple(rgb.shape[1::-1]) == tuple(size) else cv2.resize(
        rgb, tuple(size), interpolation=cv2.INTER_AREA
    )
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


def load_start_pose(path: Path) -> list[float] | None:
    """The training start pose written by cloud/make_joint_limits.py, in JOINT_NAMES order, if present."""
    pose = json.loads(path.read_text(encoding="utf-8")).get("start_pose")
    if not pose:
        return None
    return [float(pose[name]) for name in JOINT_NAMES]


def parse_pose(text: str) -> list[float]:
    """'a,b,c,d,e,f' -> six floats in JOINT_NAMES order (arm joints in degrees, gripper 0..100)."""
    values = [float(value) for value in text.replace(" ", "").split(",") if value]
    if len(values) != len(JOINT_NAMES):
        raise ValueError(f"expected {len(JOINT_NAMES)} comma-separated values ({', '.join(JOINT_NAMES)})")
    return values


def home_path(
    start: list[float],
    target: list[float],
    arm_speed: float = 15.0,
    gripper_speed: float = 30.0,
    fps: float = 30.0,
) -> list[list[float]]:
    """Commands at `fps` that move every joint from start to target and arrive together.

    The profile is a half cosine: it starts and ends at rest, and its peak speed (pi/2 times the mean)
    stays at or below arm_speed (degrees per second) and gripper_speed (percent points per second).
    The last command is exactly the target.
    """
    duration = 0.0
    for name, a, b in zip(JOINT_NAMES, start, target, strict=True):
        speed = gripper_speed if name == "gripper" else arm_speed
        duration = max(duration, abs(b - a) / speed * math.pi / 2)
    steps = max(1, math.ceil(duration * fps))
    path = []
    for step in range(1, steps + 1):
        weight = (1 - math.cos(math.pi * step / steps)) / 2
        path.append([a + (b - a) * weight for a, b in zip(start, target, strict=True)])
    path[-1] = list(target)
    return path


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


def server_health(url: str, timeout: float = 5.0) -> dict | None:
    """The server's /health answer (status, model, joint frame), or None if it does not answer."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as response:
            answer = json.load(response)
    except (OSError, ValueError, http.client.HTTPException):
        return None
    return answer if isinstance(answer, dict) else None


def describe_server(health: dict | None) -> str:
    if health is None:
        return "Server: no answer on /health yet"
    if "joint_map" not in health:
        frame = "unknown (this server.py predates joint-frame support and never converts)"
    else:
        frame = health["joint_map"] or "robot frame (no conversion)"
    return f"Server: {health.get('status')} on {health.get('model')}; joint frame: {frame}"


def frame_mismatch(limits_path: Path, health: dict | None) -> str | None:
    """Joint limits made from an SO-101-converted dataset need a server that converts; else a reason."""
    if health is None or not limits_path.is_file():
        return None
    converted = json.loads(limits_path.read_text(encoding="utf-8")).get("converted_from")
    if converted and not health.get("joint_map"):
        return (
            f"{limits_path} comes from an SO-101-converted dataset, but the server does not convert "
            "the joint frame, so the model would see shoulder_lift, elbow_flex and gripper mirrored. "
            "Serve the adapter trained on that dataset (galaxy.py up shows 'Joint frame: "
            "so101_mapping.json ...'), or use joint limits made from the dataset of the adapter you serve."
        )
    return None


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


class CameraGuard:
    """Notice a failed camera while the arm moves: a frozen image, or one camera showing the other's picture.

    On 2026-12-21 the wrist camera failed in two of 13 recorded runs (qk3_park_03, _13): it froze for ~0.5 s
    at a time and delivered the scene camera's picture or garbage, and the policy kept steering by it.
    Limits from those recordings: healthy runs repeat an image at most twice (0.08 s) and their wrist/scene
    correlation stays below 0.42; the failed ones reach 12 repeats and 1.0.
    """

    FROZEN_READS = 6      # identical images in a row ...
    FROZEN_S = 0.2        # ... over at least this long
    SAME_VIEW = 0.6       # correlation of the 32x24 gray images
    SAME_VIEW_READS = 2   # in a row, so that one broken USB frame does not stop a run

    def __init__(self):
        self.last: dict[str, tuple[np.ndarray, float, int]] = {}  # camera -> (image copy, first seen, repeats)
        self.same_view = 0

    @staticmethod
    def _small(image: np.ndarray) -> np.ndarray:
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (32, 24), interpolation=cv2.INTER_AREA).astype(float)
        return gray.ravel() - gray.mean()

    def update(self, images: dict[str, np.ndarray], now: float) -> str | None:
        """Check one tick's images; return what is wrong, or None."""
        for name, image in images.items():
            previous = self.last.get(name)
            if previous is None or not np.array_equal(previous[0], image):
                self.last[name] = (image.copy(), now, 0)
                continue
            reference, since, repeats = previous
            self.last[name] = (reference, since, repeats + 1)
            if repeats + 1 >= self.FROZEN_READS and now - since >= self.FROZEN_S:
                return f"{name} camera frozen: same image for {now - since:.2f} s ({repeats + 1} repeats)"
        a, b = self._small(images["scene"]), self._small(images["wrist"])
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        similarity = float(a @ b) / norm if norm > 0 else 0.0
        self.same_view = self.same_view + 1 if similarity > self.SAME_VIEW else 0
        if self.same_view >= self.SAME_VIEW_READS:
            return f"wrist and scene camera show the same picture (similarity {similarity:.2f})"
        return None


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
        scene_size: tuple[int, int] | None = (256, 256),
        history: int = HISTORY,
        log_path: Path | None = None,
        record_dir: Path | None = None,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        range_margin: float = 5.0,
        camera_guard: CameraGuard | None = None,
    ):
        self.camera_guard = camera_guard
        self.camera_problem: str | None = None  # set by observe(), ends the run
        self.joint_limits, self.range_margin = joint_limits, range_margin
        self.robot, self.predict, self.task, self.execute = robot, predict, task, execute
        self.fps, self.arm_jump, self.gripper_jump = fps, arm_jump, gripper_jump
        self.step_arm_jump, self.step_gripper_jump = step_arm_jump, step_gripper_jump
        self.chunk_arm_span, self.chunk_gripper_span = chunk_arm_span, chunk_gripper_span
        self.jpeg_quality = jpeg_quality
        self.scene_size = scene_size  # the 3-stage Queens Kiss server measures the King on native 640x480
        self.log_path = log_path
        self.frames = collections.deque(maxlen=history)  # the newest ticks, oldest first
        self.last_command = None  # what was really sent to the arm; stays None in dry-run
        # Optional run recording: every tick's camera images (exactly the JPEGs the model gets),
        # arm state and the full plans. Ticks are buffered in memory while the arm moves and only
        # written while waiting for the server, so the 30 Hz loop is not slowed down.
        self.record_dir = record_dir
        self.tick = 0
        self.plan = 0  # plan whose commands are being sent; 0 before the first plan
        self.frame_ticks = collections.deque(maxlen=history)  # tick numbers of self.frames
        self.pending_ticks: list[dict] = []
        self.previous_images: dict[str, str] = {}
        if record_dir is not None:
            (record_dir / "ticks").mkdir(parents=True, exist_ok=True)

    def observe(self) -> list[float]:
        """Read the arm and both cameras and remember this tick for the next plan."""
        observation = self.robot.get_observation()
        state = [float(observation[key]) for key in KEYS]
        if self.camera_guard is not None and self.camera_problem is None:
            images = {name: observation[name] for name in ("scene", "wrist")}
            self.camera_problem = self.camera_guard.update(images, time.perf_counter())
        frame = {
            "image_scene": encode_image(observation["scene"], self.jpeg_quality, self.scene_size),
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

    def read_state(self) -> list[float]:
        observation = self.robot.get_observation()
        return [float(observation[key]) for key in KEYS]

    def stable_state(
        self, reads: int = 3, tolerance: float = 2.0, attempts: int = 40, pause: float = 0.05
    ) -> list[float] | None:
        """The arm's position once `reads` consecutive reads agree within `tolerance`, else None.

        Right after connect the follower sometimes returns a garbled position reply whose values all
        lie in range (2026-12-10, and on 2026-12-17 as the start of a home move: shoulder_pan -87.0
        while the arm stood at 2.4). A single read cannot tell such a reply from the real pose.
        Replies the bus rejects outright (TimeoutError) are waited out for up to attempts * pause;
        without servo power every reply is rejected.
        """
        run: list[list[float]] = []
        for _ in range(attempts):
            try:
                current = self.read_state()
            except TimeoutError:
                run = []
                time.sleep(pause)
                continue
            if run and jump(current, run[-1], tolerance, tolerance) is not None:
                run = []
            run.append(current)
            if len(run) >= reads:
                return current
        return None

    def home(
        self,
        target: list[float],
        arm_speed: float = 15.0,
        gripper_speed: float = 30.0,
        settle: float = 1.0,
        arm_tolerance: float = 8.0,
        gripper_tolerance: float = 15.0,
    ) -> str | None:
        """Drive slowly to `target` before the first plan; return what went wrong, or None.

        The move talks to the robot directly: it is neither part of the model's history nor of the
        recorded ticks. Every tick checks that the arm follows (lag within arm_jump / gripper_jump). If
        it does not, for example because it is blocked, the arm is told to hold where it is and the move
        stops. A single garbled position reply must neither stop nor steer the arm, so a lag counts
        only when a second read confirms it. The path starts from a pose that several consecutive
        reads agree on; if they never agree the arm is not moved. In dry-run the move is only printed.
        """
        start = self.stable_state()
        if start is None:
            problem = (
                "home not started: no stable position from the arm "
                "(all replies garbled or disagreeing; is the servo power on?)"
            )
            entry = {"to": target, "executed": False, "problem": problem}
            self.record_plan(time=time.time(), home=entry)
            self.log(time=time.time(), home=entry)
            return problem
        path = home_path(start, target, arm_speed, gripper_speed, self.fps)
        seconds = len(path) / self.fps
        widest = max(
            (name for name in JOINT_NAMES if name != "gripper"),
            key=lambda name: abs(target[JOINT_NAMES.index(name)] - start[JOINT_NAMES.index(name)]),
        )
        index = JOINT_NAMES.index(widest)
        print(
            f"Home: {[round(v, 1) for v in start]} -> {[round(v, 1) for v in target]}, "
            f"{seconds:.1f} s (largest move {widest} {target[index] - start[index]:+.1f} deg)",
            flush=True,
        )
        entry = {"from": start, "to": target, "seconds": seconds, "executed": self.execute}
        if not self.execute:
            print("Home skipped in dry-run: the arm is not moved.", flush=True)
            self.record_plan(time=time.time(), home=entry)
            self.log(time=time.time(), home=entry)
            return None

        problem = None
        begin = time.perf_counter()
        for step, command in enumerate(path):
            sent = self.robot.send_action(dict(zip(KEYS, command, strict=True)))
            self.last_command = [float(sent[key]) for key in KEYS]
            precise_sleep(max(0.0, begin + (step + 1) / self.fps - time.perf_counter()))
            measured = self.read_state()
            if jump(measured, self.last_command, self.arm_jump, self.gripper_jump) is None:
                continue
            again = self.read_state()
            lag = jump(again, self.last_command, self.arm_jump, self.gripper_jump)
            if lag is None:
                continue  # the first reply was garbled
            if jump(again, measured, 2.0, 2.0) is None:  # two agreeing reads: the arm really is there
                held = self.robot.send_action(dict(zip(KEYS, again, strict=True)))
                self.last_command = [float(held[key]) for key in KEYS]
            problem = f"home stopped at step {step + 1} of {len(path)}, the arm does not follow: {lag}"
            break
        if problem is None:
            precise_sleep(settle)
            reached = self.read_state()
            entry["reached"] = reached
            for name, value, goal in zip(JOINT_NAMES, reached, target, strict=True):
                tolerance = gripper_tolerance if name == "gripper" else arm_tolerance
                if abs(value - goal) > tolerance:
                    problem = (
                        f"home not reached: {name} at {value:.1f}, target {goal:.1f} (tolerance {tolerance:g})"
                    )
                    break
            else:
                print(f"Home reached: {[round(v, 1) for v in reached]}", flush=True)
        entry["problem"] = problem
        self.record_plan(time=time.time(), home=entry)
        self.log(time=time.time(), home=entry)
        return problem

    def run(self, duration: float | None = None) -> str:
        """Plan and execute until something stops the loop; return the reason."""
        try:
            reason = self._run(duration)
        finally:
            self.flush_recording()  # also after Ctrl+C or an exception
        self.record_plan(time=time.time(), stopped=reason)
        return reason

    def _camera_stop(self) -> str:
        """No further command is sent, so the servos hold the last one."""
        self.log(time=time.time(), plan=self.plan, stopped="camera guard", problem=self.camera_problem)
        return f"camera guard: {self.camera_problem}. Arm holds its position; check the camera's USB cable"

    def _run(self, duration: float | None) -> str:
        end = None if duration is None else time.perf_counter() + duration
        state = self.observe()
        plan = 0
        while end is None or time.perf_counter() < end:
            if self.camera_problem:
                return self._camera_stop()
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
            if self.camera_problem:
                return self._camera_stop()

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
                if self.camera_problem:
                    return self._camera_stop()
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


def free_record_dir(path: Path) -> Path:
    """Create and return path, or path_2, path_3, ... if it already holds files.

    Tick images are numbered from 1 in every run, so reusing a directory would overwrite the
    images of the earlier run.
    """
    candidate, number = path, 1
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        number += 1
        candidate = path.with_name(f"{path.name}_{number}")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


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
    parser.add_argument(
        "--scene-size",
        default="256x256",
        help="WxH the scene image is sent at, or 'native' (the 3-stage Queens Kiss server needs 640x480)",
    )
    parser.add_argument(
        "--history",
        type=int,
        default=HISTORY,
        help=f"ticks sent per plan (default {HISTORY}); 2 is enough for the rl/ and Queens Kiss models",
    )
    parser.add_argument("--log", type=Path, default=Path("outputs/cloud_client.jsonl"))
    parser.add_argument(
        "--record-dir",
        type=Path,
        help="where to save camera images, states and full plans (default outputs/runs/<time>_<mode>); "
        "a directory that already holds files is kept and _2, _3, ... is appended",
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
    parser.add_argument(
        "--no-camera-guard",
        action="store_true",
        help="real arm: do not stop when a camera freezes or shows the other camera's picture",
    )
    parser.add_argument(
        "--home",
        action="store_true",
        help="before the first plan, drive slowly to start_pose from --joint-limits (dry-run: only print)",
    )
    parser.add_argument(
        "--home-pose",
        help="with --home: own start pose instead, 'pan,lift,elbow,wrist_flex,wrist_roll,gripper'",
    )
    parser.add_argument(
        "--home-speed", type=float, default=15.0, help="peak arm speed of --home in degrees/s (default 15)"
    )
    parser.add_argument(
        "--home-gripper-speed",
        type=float,
        default=30.0,
        help="peak gripper speed of --home in percent points/s (default 30)",
    )
    args = parser.parse_args()
    if args.scene_size == "native":
        scene_size = None
    else:
        try:
            scene_size = tuple(int(v) for v in args.scene_size.lower().split("x"))
        except ValueError:
            scene_size = ()
        if len(scene_size) != 2 or min(scene_size) <= 0:
            parser.error("--scene-size must be WxH (e.g. 640x480) or 'native'")
    if args.history < 1:
        parser.error("--history must be >= 1")
    if args.home_pose and not args.home:
        parser.error("--home-pose needs --home")
    if args.home_speed <= 0 or args.home_gripper_speed <= 0:
        parser.error("--home-speed and --home-gripper-speed must be positive")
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
    home_pose = None
    if args.home:
        if args.home_pose:
            try:
                home_pose = parse_pose(args.home_pose)
            except ValueError as exc:
                parser.error(f"--home-pose: {exc}")
        elif args.joint_limits.is_file():
            home_pose = load_start_pose(args.joint_limits)
        if home_pose is None:
            parser.error(
                f"--home needs start_pose in {args.joint_limits} "
                "(create it with: python cloud/make_joint_limits.py <dataset>) or --home-pose"
            )
        if joint_limits:
            problem = out_of_range([home_pose], joint_limits, 0.0)
            if problem:
                parser.error(f"the home pose lies outside the training range: {problem}")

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
        wanted, record_dir = record_dir, free_record_dir(record_dir)
        if record_dir != wanted:
            print(f"{wanted} already holds a run, not overwriting it: using {record_dir}", flush=True)
            args.record_dir = record_dir  # so that run.json names the directory really used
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
        scene_size=scene_size,
        history=args.history,
        log_path=args.log,
        record_dir=record_dir,
        joint_limits=joint_limits,
        range_margin=args.range_margin,
        # Simulated and fake cameras legitimately repeat images while nothing moves.
        camera_guard=None if args.no_camera_guard or args.fake_robot or args.sim else CameraGuard(),
    )
    print(
        "EXECUTE: commands are sent to the arm." if args.execute else "Dry-run: nothing is sent to the arm."
    )
    if record_dir is not None:
        print(f"Recording camera images, states and plans to {record_dir}", flush=True)
    if joint_limits is not None:
        print(f"Range guard: {args.joint_limits} +-{args.range_margin:g} deg", flush=True)
    # The client always works in the robot frame; an adapter trained on SO-101-converted data needs
    # the server to convert (cloud/server.py does that by itself). Show it before the arm moves.
    health = server_health(args.url)
    print(describe_server(health), flush=True)
    print(f"Task: {args.task}", flush=True)  # the launchers' banner shows only the default task
    mismatch = None if args.no_range_guard else frame_mismatch(args.joint_limits, health)
    if mismatch:
        if args.execute and not args.fake_robot and not args.sim:
            sys.exit(f"Not executing: {mismatch}")
        print(f"WARNING: {mismatch}", flush=True)
    robot.connect()  # the real follower switches torque on and holds its position, also in dry-run
    try:
        if home_pose is not None:
            problem = client.home(home_pose, args.home_speed, args.home_gripper_speed)
            if problem:
                client.record_plan(time=time.time(), stopped=problem)
                print("Stopped:", problem)
                return
        print("Stopped:", client.run(args.duration))
    except KeyboardInterrupt:
        print("Stopped: Ctrl+C")
    finally:
        robot.disconnect()  # the arm keeps holding its position (disable_torque_on_disconnect: false)


if __name__ == "__main__":
    main()
