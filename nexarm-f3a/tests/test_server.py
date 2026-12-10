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
