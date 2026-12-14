"""Tests for cloud/server.py: warmup before ready, --compile flag checks. Needs FastAPI and httpx only.

The plugin environment has no FastAPI; run these in a throwaway environment instead:

    uv run --no-project --with pytest --with fastapi --with httpx --with uvicorn --with pillow --with numpy ^
        python -m pytest tests/test_server.py -q
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

SERVER = Path(__file__).resolve().parents[1] / "cloud" / "server.py"


def load_server():
    spec = importlib.util.spec_from_file_location("f3a_cloud_server_only", SERVER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


server = load_server()


def wait_for(http: TestClient, status: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while (health := http.get("/health").json())["status"] != status:
        assert time.monotonic() < deadline, f"server stayed {health['status']}, expected {status}"
        time.sleep(0.01)
    return health


def test_warmup_request_looks_like_a_client_request():
    request = server.warmup_request("pawn", 8)
    assert request.task == "pawn" and len(request.frames) == 8
    assert server.decode_image(request.frames[0].image_scene).shape == (3, 256, 256)
    assert request.frames[0].last_command == request.frames[0].state  # an arm holding still


def test_server_is_ready_only_after_the_warmup_plans():
    release = threading.Event()
    seen = []

    class Slow(server.MockModel):
        name = "slow mock"
        n_obs_steps = 8

        def predict(self, request):
            seen.append(request)
            release.wait(5)
            return super().predict(request)

    with TestClient(server.create_app(Slow, warmup_runs=2, warmup_task="pawn")) as http:
        wait_for(http, "warmup")
        frame = {"image_scene": "x", "image_wrist": "y", "state": [0, 0, 0, 0, 0, 50]}
        refused = http.post("/predict", json={"task": "pawn", "frames": [frame]})
        assert refused.status_code == 503 and "warmup" in refused.json()["detail"]

        release.set()
        health = wait_for(http, "ready")
        assert health["model"] == "slow mock" and len(health["warmup_s"]) == 2
        assert [request.task for request in seen] == ["pawn", "pawn"]
        assert all(len(request.frames) == 8 for request in seen)

        answer = http.post("/predict", json={"task": "pawn", "frames": [frame]})
        assert answer.status_code == 200 and len(answer.json()["commands"]) == 32


def test_no_warmup_runs_means_ready_right_after_loading():
    with TestClient(server.create_app(server.MockModel, warmup_runs=0)) as http:
        assert wait_for(http, "ready")["warmup_s"] == []


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_failing_warmup_reports_the_error():
    class Broken(server.MockModel):
        def predict(self, request):
            raise RuntimeError("inductor failed")

    with TestClient(server.create_app(Broken, warmup_runs=1)) as http:
        health = wait_for(http, "error")
        assert health["error"] == "RuntimeError: inductor failed"


def test_compile_cannot_be_combined_with_text_encoder_on_cpu(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["server.py", "--compile", "--text-encoder-on-cpu"])
    with pytest.raises(SystemExit):
        server.main()
    assert "--compile cannot be combined with --text-encoder-on-cpu" in capsys.readouterr().err


# --- joint frame: the client stays in the robot frame, the model works in the SO-101 frame -------------

MAPPING = SERVER.parents[1] / "config" / "so101_mapping.json"
HOME = [-2.4, 52.0, -35.9, 13.4, 0.5, 41.4]  # robot frame
HOME_SO101 = [-1.3, -56.7, 42.9, 13.4, -2.5, 58.6]


def test_mapped_model_converts_states_in_and_commands_out():
    seen = []

    class Spy(server.MockModel):
        name = "spy"

        def predict(self, request):
            seen.append(request)
            return super().predict(request)  # repeats the newest state 32 times

    model = server.MappedModel(Spy(), server.JointMap.load(MAPPING))
    frame = server.Frame(image_scene="x", image_wrist="y", state=HOME, last_command=HOME)
    first = server.Frame(image_scene="x", image_wrist="y", state=HOME, last_command=None)
    commands = model.predict(server.PredictRequest(task="pawn", frames=[first, frame]))
    assert seen[0].frames[-1].state == pytest.approx(HOME_SO101)  # the model sees SO-101 values
    assert seen[0].frames[-1].last_command == pytest.approx(HOME_SO101)
    assert seen[0].frames[0].last_command is None  # episode start stays "no command yet"
    assert seen[0].task == "pawn"
    assert len(commands) == 32 and commands[0] == pytest.approx(HOME)  # the client gets robot values
    assert model.name == "spy" and "sign flipped" in model.joint_map_source


def test_resolve_joint_map_follows_the_adapter_or_refuses(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    assert server.resolve_joint_map(None)[0] is None  # base checkpoint: robot frame unless asked
    assert server.resolve_joint_map(None, joint_map=MAPPING)[0] is not None
    with pytest.raises(LookupError):  # an adapter whose frame cannot be told
        server.resolve_joint_map(adapter)
    assert server.resolve_joint_map(adapter, no_joint_map=True)[0] is None
    (adapter / "so101_mapping.json").write_text(MAPPING.read_text(encoding="utf-8"), encoding="utf-8")
    joint_map, note = server.resolve_joint_map(adapter)
    assert joint_map is not None and "adapter directory" in note
    assert server.resolve_joint_map(adapter, no_joint_map=True)[0] is None  # an explicit flag wins


def test_base_checkpoint_needs_an_explicit_frame(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["server.py"])  # no adapter, no --joint-map / --no-joint-map
    with pytest.raises(SystemExit):
        server.main()
    assert "needs an explicit joint frame" in capsys.readouterr().err


def test_health_reports_the_frame_while_the_model_loads():
    release = threading.Event()

    def slow():
        release.wait(5)
        return server.MockModel()

    frame = server.JointMap.load(MAPPING).describe()
    with TestClient(server.create_app(slow, warmup_runs=0, joint_frame=frame)) as http:
        health = wait_for(http, "loading")
        assert health["joint_map"] == frame  # known before the model is there
        release.set()
        assert wait_for(http, "ready")["joint_map"] == frame


def test_health_reports_the_joint_frame():
    joint_map = server.JointMap.load(MAPPING)
    with TestClient(server.create_app(lambda: server.MappedModel(server.MockModel(), joint_map), 0)) as http:
        assert "so101_mapping.json" in wait_for(http, "ready")["joint_map"]
        frame = {"image_scene": "x", "image_wrist": "y", "state": HOME}
        answer = http.post("/predict", json={"task": "pawn", "frames": [frame]})
        assert answer.json()["commands"][0] == pytest.approx(HOME)
    with TestClient(server.create_app(server.MockModel, warmup_runs=0)) as http:
        assert wait_for(http, "ready")["joint_map"] is None


def test_server_refuses_an_adapter_of_unknown_frame_before_loading(tmp_path, monkeypatch, capsys):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "train_config.json").write_text('{"dataset": {"root": "/root/flux3/data/elsewhere"}}')
    monkeypatch.setattr(sys, "argv", ["server.py", "--adapter", str(adapter)])
    with pytest.raises(SystemExit):
        server.main()
    assert "cannot tell the joint frame" in capsys.readouterr().err
