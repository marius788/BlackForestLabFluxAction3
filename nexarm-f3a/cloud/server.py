# /// script
# requires-python = ">=3.12"
# dependencies = ["fastapi", "uvicorn", "pillow", "numpy"]
# ///
"""FLUX 3 Action inference server for the NexArm. Runs on the GPU instance.

Adopted from mariorch22/lerobot-nexarm (cloud/server.py, Apache-2.0).

    python server.py            real model, needs the LeRobot environment from setup_remote.sh
    python server.py --compile  same, with torch.compile (slower start, faster plans; compare warmup_s)
    uv run server.py --mock     no model: returns the measured state 32 times (local client tests)

    State-based RL policy from nexarm-f3a/rl (runs on the laptop CPU, no GPU, no images):
    uv run --project plugin --with mujoco --with fastapi --with uvicorn python cloud/server.py ^
        --rl-policy outputs/rl/sac/residual_seed0/policy.pt
    with the client: cloud/client.py --joint-limits config/joint_limits_rl.json (see rl/runtime.py)

    Queens Kiss vision policy (scene + wrist images, rl/qk_train.py), laptop CPU:
    uv run --project plugin --with mujoco --with fastapi --with uvicorn --with opencv-python-headless ^
        python cloud/server.py --qk-policy outputs/rl/qk_sac/seed0/policy.pt
    with the client: cloud/client.py --joint-limits config/joint_limits_qk.json (see rl/qk_runtime.py)

The server only listens on 127.0.0.1:8000 and is reached through an SSH tunnel.
It keeps no state between requests: every plan resets the policy and both processors. The one
exception is --rl-policy, which keeps its episode state (see RLStateModel).

After loading, the server answers a few dummy plans (--warmup-runs) before /health says "ready":
CUDA kernels, the cuDNN autotuner, the text embedding of --warmup-task and, with --compile, the
compiled graphs are then ready before the first real plan, which would otherwise hit the client's
timeout. /health reports how long each warmup plan took; the last one is the steady-state time.

Joint frame: the client always sends and receives the arm's own degrees. An adapter trained on a
dataset converted to SO-101 conventions (meta/so101_mapping.json, see joint_map.py) expects the
SO-101 frame, so the server converts states and commands at its boundary. It finds the mapping of
an adapter by itself (so101_mapping.json in the adapter directory, or the training dataset named in
its train_config.json) and refuses to start when it cannot tell. --joint-map FILE and --no-joint-map
decide explicitly, e.g. --joint-map for the base checkpoint on the NexArm. /health reports the frame.
"""

import argparse
import base64
import io
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))  # joint_map.py is uploaded next to this file
from joint_map import JointMap, find_for_adapter  # noqa: E402

MODELS = Path(__file__).resolve().parent / "lerobot" / "models"
POLICY_DIR = MODELS / "flux-3-action-so101"
ENCODERS_DIR = MODELS / "flux-3-action-base"
WARMUP_TASK = "move the white pawn two squares forward"
WARMUP_STATE = [-3.9, 21.6, -12.0, 61.7, -2.7, 36.4]  # a pose inside the chess training range
RL_WARMUP_TASK = "move the white pawn from e2 to e4"  # the rl/ policies only know these pawn tasks
QK_WARMUP_TASK = "Queens Kiss"
RL_DIR = Path(__file__).resolve().parents[1] / "rl"


class Frame(BaseModel):
    """One control tick. Arm joints in degrees, gripper 0..100, same order as the plugin."""

    image_scene: str  # base64 JPEG, fixed scene camera
    image_wrist: str  # base64 JPEG, wrist camera
    state: list[float] = Field(min_length=6, max_length=6)
    # Command that was sent to the arm right before this tick; None at episode start.
    last_command: list[float] | None = Field(default=None, min_length=6, max_length=6)


class PredictRequest(BaseModel):
    task: str
    # Oldest first, newest last. The checkpoint wants n_obs_steps (8) frames; if fewer
    # are sent (episode start), the oldest frame is repeated, like LeRobot's own runner does.
    frames: list[Frame] = Field(min_length=1)


class PredictResponse(BaseModel):
    commands: list[list[float]]  # n_action_steps (32) absolute commands, same units as state
    seconds: float


def decode_image(encoded: str) -> np.ndarray:
    """base64 JPEG -> float32 array (3, H, W) in [0, 1]. No resize; the model does that."""
    image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255


def pad_frames(frames: list[Frame], n: int) -> list[Frame]:
    """Keep the newest n frames; repeat the oldest one at the front if there are fewer."""
    frames = frames[-n:]
    return [frames[0]] * (n - len(frames)) + frames


def warmup_request(task: str = WARMUP_TASK, n_frames: int = 8) -> PredictRequest:
    """A plan request with grey 256x256 images, shaped exactly like the client's real requests."""
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), (128, 128, 128)).save(buffer, format="JPEG", quality=90)
    grey = base64.b64encode(buffer.getvalue()).decode()
    frame = Frame(image_scene=grey, image_wrist=grey, state=WARMUP_STATE, last_command=WARMUP_STATE)
    return PredictRequest(task=task, frames=[frame] * n_frames)


class MockModel:
    name = "mock"
    n_action_steps = 32

    def predict(self, request: PredictRequest) -> list[list[float]]:
        return [list(request.frames[-1].state)] * self.n_action_steps


class SweepModel(MockModel):
    """Mock with a visible test motion for the simulated arm. Never use it with the real arm.

    It moves slowly from the measured state towards one of two poses and switches the
    pose every five seconds.
    """

    name = "mock sweep"
    poses = ([35.0, 10.0, 35.0, 70.0, 0.0, 100.0], [-35.0, -10.0, 10.0, 45.0, 0.0, 0.0])
    step = [0.5, 0.5, 0.5, 0.5, 0.5, 3.0]  # per tick: 15 degrees per second, gripper 90 per second

    def predict(self, request: PredictRequest) -> list[list[float]]:
        target = self.poses[int(time.monotonic() / 5) % 2]
        position = list(request.frames[-1].state)
        commands = []
        for _ in range(self.n_action_steps):
            position = [
                p + max(-s, min(s, t - p)) for p, t, s in zip(position, target, self.step, strict=True)
            ]
            commands.append(position)
        return commands


class MappedModel:
    """Runs a model in its training joint frame while the client stays in the robot frame.

    States and past commands go through joint_map.to_model before the model sees them; the planned
    commands come back through joint_map.to_robot, clamped to the calibrated robot limits.
    """

    def __init__(self, model, joint_map: JointMap):
        self.model, self.joint_map = model, joint_map
        self.name = model.name
        self.joint_map_source = joint_map.describe()
        self.n_obs_steps = getattr(model, "n_obs_steps", 8)
        self.n_action_steps = getattr(model, "n_action_steps", 32)

    def predict(self, request: PredictRequest) -> list[list[float]]:
        to_model = self.joint_map.to_model
        frames = [
            Frame(
                image_scene=frame.image_scene,
                image_wrist=frame.image_wrist,
                state=to_model(frame.state),
                last_command=None if frame.last_command is None else to_model(frame.last_command),
            )
            for frame in request.frames
        ]
        commands = self.model.predict(PredictRequest(task=request.task, frames=frames))
        return [self.joint_map.to_robot(command) for command in commands]


class RLStateModel:
    """State-based pawn policy from nexarm-f3a/rl (BC, SAC or residual SAC), robot frame, CPU.

    It reads only the measured joints of the newest frame; the camera images are not used. Unlike
    the image models it keeps episode state between requests, as the simulator it was trained in did:
    step counter, commanded pose and, for a residual policy, the real demonstration its base
    controller follows. A request with a single frame (the client's first plan) or with a new task
    starts a new episode. Every plan is one 10 Hz policy step as three 30 Hz commands; after the
    training episode length the plan holds the last command.
    """

    n_obs_steps = 1  # the warmup plans then start an episode, like the client's first plan
    n_action_steps = 3

    def __init__(self, policy_path: Path):
        if str(RL_DIR) not in sys.path:
            sys.path.insert(0, str(RL_DIR))
        from runtime import PolicyRunner  # torch and the rl/ code are only needed for this model

        self.runner = PolicyRunner(policy_path)
        self.name = f"rl {self.runner.kind} policy {Path(policy_path).resolve().parent.name}/{Path(policy_path).name} (cpu)"
        self.task: str | None = None

    def predict(self, request: PredictRequest) -> list[list[float]]:
        state = request.frames[-1].state
        if len(request.frames) == 1 or request.task != self.task:
            try:
                self.runner.reset(request.task, state)
            except ValueError as exc:  # a task the policy does not know
                self.task = None
                raise HTTPException(422, str(exc)) from exc
            self.task = request.task
            print(f"rl episode: {self.runner.move}, start {[round(v, 1) for v in state]}", flush=True)
        return self.runner.step(state)


def decode_image_uint8(encoded: str) -> np.ndarray:
    """base64 JPEG -> uint8 HWC RGB (for the 84x84 vision policies of rl/qk_*)."""
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB"), dtype=np.uint8)


class QKVisionModel:
    """Queens Kiss vision policy from nexarm-f3a/rl/qk_train.py (Vision-BC, Vision-SAC or residual), CPU.

    Reads the newest frame only: scene + wrist image (resize_real_frame_84 -> (6, 84, 84) uint8) and the
    measured joints. Keeps episode state between requests like RLStateModel: a request with a single
    frame (the client's first plan) or with a new task starts a new episode. Every plan is one 10 Hz
    policy step as three 30 Hz commands; after the episode (qk_task.json horizon) the plan holds the last command.
    """

    n_obs_steps = 1
    n_action_steps = 3

    def __init__(self, policy_path: Path):
        if str(RL_DIR) not in sys.path:
            sys.path.insert(0, str(RL_DIR))
        from qk_runtime import QKVisionPolicyRunner  # torch, cv2 and rl/ code only for this model

        self.runner = QKVisionPolicyRunner(policy_path)
        self.name = f"qk {self.runner.kind} policy {Path(policy_path).resolve().parent.name}/{Path(policy_path).name} (cpu)"
        self.task: str | None = None

    def predict(self, request: PredictRequest) -> list[list[float]]:
        frame = request.frames[-1]
        if len(request.frames) == 1 or request.task != self.task:
            self.runner.reset(frame.state)
            self.task = request.task
            track = f", base track {self.runner.ctrl.track}" if self.runner.ctrl is not None else ""
            print(f"qk episode: start {[round(v, 1) for v in frame.state]}{track}", flush=True)
        try:
            return self.runner.step(
                frame.state, decode_image_uint8(frame.image_scene), decode_image_uint8(frame.image_wrist)
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


BASE_FRAME_HELP = (
    "the base SO-101 checkpoint needs an explicit joint frame: --joint-map so101_mapping.json "
    "(SO-101 frame, right for the NexArm with config/so101_mapping.json) or --no-joint-map (raw robot "
    "degrees; the SO-101 checkpoint then sees shoulder_lift, elbow_flex and gripper mirrored)"
)


def resolve_joint_map(
    adapter: Path | None, joint_map: Path | None = None, no_joint_map: bool = False
) -> tuple[JointMap | None, str]:
    """Decide the joint frame before the model loads; LookupError if an adapter's frame is unknown."""
    if joint_map is not None:
        return JointMap.load(joint_map), f"{joint_map} (--joint-map)"
    if no_joint_map:
        return None, "robot frame (--no-joint-map)"
    if adapter is None:
        return None, "robot frame (no adapter, no --joint-map)"
    path, reason = find_for_adapter(adapter)
    if path is None:
        return None, reason
    return JointMap.load(path), f"{path} ({reason})"


class Flux3Model:
    """The SO-101 checkpoint with its saved processors, loaded as in the LeRobot F3A docs."""

    def __init__(
        self, adapter: Path | None = None, text_encoder_on_cpu: bool = False, compile_model: bool = False
    ):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.flux3 import Flux3Config, Flux3Policy

        self.torch = torch
        config = Flux3Config.from_pretrained(str(POLICY_DIR))
        config.device = "cuda"
        # torch.compile of the video VAE and the text encoder (at load) and of the DiT forward (lazily,
        # on the first plan; the warmup in create_app pays for that before the server reports ready).
        config.compile_model = compile_model
        config.video_vae_id = str(ENCODERS_DIR / "video_vae.safetensors")
        config.text_encoder_id = str(ENCODERS_DIR / "text_encoder")
        # Load weights directly in bfloat16 so 15 GB RAM cloud VMs do not swap-thrash during startup.
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            self.policy = Flux3Policy.from_pretrained(str(POLICY_DIR), config=config).eval()
        finally:
            torch.set_default_dtype(prev_dtype)
        if adapter is not None:  # optional LoRA adapter trained on our own data
            from peft import PeftModel

            self.policy = PeftModel.from_pretrained(self.policy, str(adapter)).eval()
        # An adapter directory carries its own saved processors; otherwise use the base ones.
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=str(adapter or POLICY_DIR),
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        if text_encoder_on_cpu:  # saves about 8 GiB of VRAM
            self.policy.frozen.text_encoder.cpu()
        self.name = torch.cuda.get_device_name(0) + (" (compiled)" if compile_model else "")
        self.n_obs_steps = config.n_obs_steps
        self.n_action_steps = config.n_action_steps

    def predict(self, request: PredictRequest) -> list[list[float]]:
        torch = self.torch
        frames = pad_frames(request.frames, self.n_obs_steps)
        # History inputs need an explicit batch dimension: (1, T, ...).
        batch = {
            "observation.state": torch.tensor([f.state for f in frames])[None],
            # Anchor for integrating the predicted deltas into absolute commands.
            "observation.command_history": torch.tensor([f.last_command or f.state for f in frames])[None],
            "observation.images.scene": torch.from_numpy(
                np.stack([decode_image(f.image_scene) for f in frames])
            )[None],
            "observation.images.wrist": torch.from_numpy(
                np.stack([decode_image(f.image_wrist) for f in frames])
            )[None],
            "task": [request.task],
        }
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocessor(batch))  # normalized, (1, 42, 6)
            commands = self.postprocessor(chunk)  # absolute degrees / gripper percent
        return commands[0, : self.n_action_steps].float().cpu().tolist()


def create_app(
    load_model, warmup_runs: int = 2, warmup_task: str = WARMUP_TASK, joint_frame: str | None = None
) -> FastAPI:
    """joint_frame: the mapping description reported by /health from the start (None = robot frame)."""
    app = FastAPI(title="NexArm F3A inference")
    state = {"status": "loading", "model": None, "error": None, "warmup_s": []}
    lock = threading.Lock()  # one GPU, one robot: one prediction at a time

    def load():
        try:
            model = load_model()
            state["model"], state["status"] = model, "warmup"
            request = warmup_request(warmup_task, getattr(model, "n_obs_steps", 8))
            for run in range(warmup_runs):
                start = time.perf_counter()
                with lock:
                    model.predict(request)
                state["warmup_s"].append(round(time.perf_counter() - start, 3))
                print(f"warmup plan {run + 1}/{warmup_runs}: {state['warmup_s'][-1]:.2f} s", flush=True)
            state["status"] = "ready"
        except Exception as exc:
            state["status"], state["error"] = "error", f"{type(exc).__name__}: {exc}"
            raise

    # Load in the background so /health answers while the weights are loading (about 80 s) and
    # while the warmup plans run (with --compile a few minutes for the first one).
    threading.Thread(target=load, daemon=True).start()

    @app.get("/health")
    def health():
        model = state["model"]
        return {
            "status": state["status"],
            "model": model.name if model else None,
            "error": state["error"],
            "warmup_s": state["warmup_s"],
            # None: commands and states are in the robot frame; otherwise the mapping in use.
            # Known before the model has loaded, so a client asking early gets the right frame.
            "joint_map": joint_frame
            if joint_frame is not None
            else (getattr(model, "joint_map_source", None) if model else None),
        }

    @app.post("/predict")
    def predict(request: PredictRequest) -> PredictResponse:
        if state["status"] != "ready":
            raise HTTPException(503, f"model is {state['status']}")
        start = time.perf_counter()
        with lock:
            commands = state["model"].predict(request)
        return PredictResponse(commands=commands, seconds=time.perf_counter() - start)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="no model, repeat the state 32 times")
    parser.add_argument(
        "--mock-sweep", action="store_true", help="no model, slow test motion (simulation only!)"
    )
    parser.add_argument("--adapter", type=Path, help="LoRA adapter directory (optional)")
    parser.add_argument(
        "--rl-policy",
        type=Path,
        help="state-based policy from rl/ (.pt; BC, SAC or residual SAC), robot frame, CPU, no images",
    )
    parser.add_argument(
        "--qk-policy",
        type=Path,
        help="Queens Kiss vision policy from rl/qk_train.py (.pt), robot frame, CPU, scene + wrist images",
    )
    parser.add_argument("--text-encoder-on-cpu", action="store_true")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile VAE, text encoder and DiT (paid for in the warmup)",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=2,
        help="dummy plans before /health says ready (default 2, 0 = none)",
    )
    parser.add_argument(
        "--warmup-task", default=WARMUP_TASK, help="task text of the warmup plans (gets cached)"
    )
    parser.add_argument("--port", type=int, default=8000)
    frame = parser.add_mutually_exclusive_group()
    frame.add_argument(
        "--joint-map",
        type=Path,
        help="so101_mapping.json: the model works in that frame, the client keeps the robot frame",
    )
    frame.add_argument(
        "--no-joint-map", action="store_true", help="the model works in the robot frame (no conversion)"
    )
    args = parser.parse_args()
    if args.compile and args.text_encoder_on_cpu:
        # The compiled text encoder would be recompiled for the CPU, which needs a C++ toolchain; with the
        # per-task text cache it runs once per task anyway, so there is nothing to gain.
        parser.error("--compile cannot be combined with --text-encoder-on-cpu")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be >= 0")
    if args.rl_policy is not None and args.qk_policy is not None:
        parser.error("--rl-policy and --qk-policy are mutually exclusive")
    for flag, path in (("--rl-policy", args.rl_policy), ("--qk-policy", args.qk_policy)):
        if path is None:
            continue
        if args.mock or args.mock_sweep or args.adapter or args.joint_map or args.compile:
            parser.error(f"{flag} cannot be combined with --mock, --mock-sweep, --adapter, --joint-map or --compile")
        if not path.is_file():
            parser.error(f"{flag}: {path} not found")
        if args.warmup_task == WARMUP_TASK:
            args.warmup_task = RL_WARMUP_TASK if flag == "--rl-policy" else QK_WARMUP_TASK
    # Decided before the 80 s model load, so a wrong or unknown frame stops the start right away.
    mock = args.mock or args.mock_sweep
    try:
        if args.rl_policy is not None or args.qk_policy is not None:  # trained in the robot frame
            joint_map, frame_note = None, "robot frame (rl policy, trained in the robot frame)"
        else:
            if not mock and args.adapter is None and args.joint_map is None and not args.no_joint_map:
                raise LookupError(BASE_FRAME_HELP)
            joint_map, frame_note = resolve_joint_map(
                None if mock else args.adapter, args.joint_map, args.no_joint_map
            )
    except (LookupError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"joint frame: {frame_note}", flush=True)
    import uvicorn

    def base_model():
        if args.rl_policy is not None:
            return RLStateModel(args.rl_policy)
        if args.qk_policy is not None:
            return QKVisionModel(args.qk_policy)
        if args.mock_sweep:
            return SweepModel()
        if args.mock:
            return MockModel()
        return Flux3Model(args.adapter, args.text_encoder_on_cpu, args.compile)

    def load_model():
        model = base_model()
        return MappedModel(model, joint_map) if joint_map is not None else model

    app = create_app(
        load_model,
        warmup_runs=args.warmup_runs,
        warmup_task=args.warmup_task,
        joint_frame=joint_map.describe() if joint_map is not None else None,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
