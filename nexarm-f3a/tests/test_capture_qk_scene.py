"""Offline checks for the Queens Kiss camera-only capture flow."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import capture_qk_scene as scene  # noqa: E402


def test_camera_unavailable_exits_and_releases(monkeypatch):
    cap = Mock()
    cap.isOpened.return_value = False
    camera = Mock(return_value=cap)
    monkeypatch.setattr(scene.cv2, "VideoCapture", camera)
    with pytest.raises(RuntimeError, match="Kamera 7"):
        scene.run(scene.camera_settings(7))
    camera.assert_called_once_with(7, cv2.CAP_DSHOW)
    cap.release.assert_called_once()


def test_reference_retries_are_separate_lossless_images(tmp_path, monkeypatch):
    clock = Mock()
    clock.now.return_value = scene.datetime.now()
    monkeypatch.setattr(scene, "datetime", clock)
    camera = scene.camera_settings(None)
    session = scene.new_session(camera, tmp_path)
    assert scene.new_session(camera, tmp_path) != session
    assert "port" not in json.loads((session / "session.json").read_text(encoding="utf-8"))["scene"]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[100:130, 50:200] = (41, 85, 241)
    first = scene.Take(session, 0, "Schwarz", False)
    assert first.save(frame, first.start + 0.02)
    second = scene.Take(session, 0, "Weiß", True)
    assert second.save(255 - frame, second.start + 0.02)
    assert first.path != second.path
    original = np.frombuffer((first.path / "0000.png").read_bytes(), np.uint8)
    np.testing.assert_array_equal(cv2.imdecode(original, cv2.IMREAD_COLOR), frame)
    assert json.loads((second.path / "take.json").read_text(encoding="utf-8")) == {
        "step": "referenz",
        "target": "Weiß",
        "marked": True,
    }


def test_roll_saves_time_series_for_five_seconds(tmp_path):
    step = next(i for i, (key, _) in enumerate(scene.STEPS) if key == "rollen_01")
    take = scene.Take(tmp_path, step, "Schwarz", False)
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    assert not take.save(frame, take.start + 0.001)
    assert not take.save(frame, take.start + 4.96)
    assert take.save(frame, take.start + 5.02)
    rows = [json.loads(line) for line in (take.path / "frames.jsonl").read_text().splitlines()]
    assert [row["t_s"] for row in rows] == [0.001, 4.96, 5.02]
    assert [row["file"] for row in rows] == ["0000.jpg", "0001.jpg", "0002.jpg"]
    for row in rows:
        buf = np.frombuffer((take.path / row["file"]).read_bytes(), np.uint8)
        assert cv2.imdecode(buf, cv2.IMREAD_COLOR).shape == frame.shape
