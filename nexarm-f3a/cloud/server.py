# /// script
# requires-python = ">=3.12"
# dependencies = ["fastapi", "uvicorn", "pillow", "numpy"]
# ///
"""FLUX 3 Action inference server for the NexArm. Runs on the GPU instance.

Adopted from mariorch22/lerobot-nexarm (cloud/server.py, Apache-2.0).

    python server.py            real model, needs the LeRobot environment from setup_remote.sh
    python server.py --compile  same, with torch.compile (slower start, faster plans; compare warmup_s)
    uv run server.py --mock     no model: returns the measured state 32 times (local client tests)

The server only listens on 127.0.0.1:8000 and is reached through an SSH tunnel.
It keeps no state between requests: every plan resets the policy and both processors.

After loading, the server answers a few dummy plans (--warmup-runs) before /health says "ready":
CUDA kernels, the cuDNN autotuner, the text embedding of --warmup-task and, with --compile, the
compiled graphs are then ready before the first real plan, which would otherwise hit the client's
timeout. /health reports how long each warmup plan took; the last one is the steady-state time.
"""

import argparse
import base64
import io
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

MODELS = Path(__file__).resolve().parent / "lerobot" / "models"
POLICY_DIR = MODELS / "flux-3-action-so101"
ENCODERS_DIR = MODELS / "flux-3-action-base"
WARMUP_TASK = "move the white pawn two squares forward"
WARMUP_STATE = [-3.9, 21.6, -12.0, 61.7, -2.7, 36.4]  # a pose inside the chess training range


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


def create_app(load_model, warmup_runs: int = 2, warmup_task: str = WARMUP_TASK) -> FastAPI:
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
    args = parser.parse_args()
    if args.compile and args.text_encoder_on_cpu:
        # The compiled text encoder would be recompiled for the CPU, which needs a C++ toolchain; with the
        # per-task text cache it runs once per task anyway, so there is nothing to gain.
        parser.error("--compile cannot be combined with --text-encoder-on-cpu")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be >= 0")
    import uvicorn

    if args.mock or args.mock_sweep:
        load_model = SweepModel if args.mock_sweep else MockModel
    else:

        def load_model():
            return Flux3Model(args.adapter, args.text_encoder_on_cpu, args.compile)

    app = create_app(load_model, warmup_runs=args.warmup_runs, warmup_task=args.warmup_task)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
