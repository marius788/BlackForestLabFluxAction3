"""Geometry and rejection cases for the offline camera sketch. No robot or camera required."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import qk_scene_probe as probe  # noqa: E402


def test_local_cross_section_ignores_wide_base():
    contour = np.int32([[10, 15], [22, 15], [22, 21], [70, 21], [70, 29], [22, 29], [22, 49], [10, 49]])
    result = probe.estimate(contour)
    assert result["box_center_px"] == [40.0, 32.0]
    assert result["shaft_guess_px"] == [40.0, 25.0]
    assert result["image_angle_deg"] == pytest.approx(0.0)
    rotated = probe.estimate(contour[:, ::-1].copy())
    assert rotated["shaft_guess_px"] == [25.0, 40.0]
    assert abs(rotated["image_angle_deg"]) == pytest.approx(90.0)


def test_reference_and_board_filter_with_multiple_dark_objects():
    ref = np.full((150, 200), 175, np.uint8)
    ref[50:80, 80:100] = 18
    mask = np.zeros_like(ref)
    mask[10:140, 10:160] = 255
    assert probe.candidates(ref, ref, mask) == []
    photo = ref.copy()
    photo[20:40, 170:190] = 12
    assert probe.candidates(ref, photo, mask) == []
    photo[20:34, 38:96] = 20
    photo[95:110, 67:119] = 20
    hits = probe.candidates(ref, photo, mask)
    assert len(hits) == 2 and not any(hit["near_edge"] for hit in hits)
    photo[50:68, 132:180] = 20
    assert sum(hit["near_edge"] for hit in probe.candidates(ref, photo, mask)) == 1


def test_no_reference_is_not_a_valid_session(tmp_path):
    with pytest.raises(ValueError, match="Referenzfoto"):
        probe.inspect_session(tmp_path)


def test_motion_window_handles_a_half_turn_and_short_history():
    samples = [
        (i * 0.08, {"shaft_guess_px": [200 + (i % 2), 260], "image_angle_deg": (-1) ** i * 89})
        for i in range(5)
    ]
    assert probe.motion_window(samples[:4]) is None
    assert probe.motion_window(samples) == {
        "frames": 5,
        "span_s": 0.32,
        "median_px": [200.0, 260.0],
        "max_distance_px": 1.0,
        "max_angle_change_deg": 2.0,
    }


def test_stability_expires_on_stale_frames_and_resets_on_ambiguity():
    hit = {"shaft_guess_px": [100, 100], "image_angle_deg": 45, "near_edge": False}
    samples = []
    for i in range(6):
        probe.update_history(samples, i * 0.08, [hit], duplicate=False)
    assert probe.motion_window(samples)["frames"] == 6
    probe.update_history(samples, 0.45, [hit], duplicate=True)
    assert len(samples) == 6
    probe.update_history(samples, 0.56, [hit], duplicate=True)
    assert not samples
    probe.update_history(samples, 0.62, [hit], duplicate=False)
    probe.update_history(samples, 0.83, [hit], duplicate=False)
    assert len(samples) == 1
    probe.update_history(samples, 0.9, [hit, hit], duplicate=False)
    assert not samples


def test_frozen_camera_and_lost_target_cannot_give_a_stable_window(tmp_path, monkeypatch):
    rows = [json.dumps({"t_s": i * 0.08, "file": f"{i}.jpg"}) for i in range(7)]
    (tmp_path / "frames.jsonl").write_text("\n".join(rows), encoding="utf-8")
    ref = np.full((100, 100), 180, np.uint8)
    mask = np.full_like(ref, 255)
    image = ref.copy()
    image[20:32, 20:73] = 15
    monkeypatch.setattr(probe, "load_gray", lambda _: image)
    assert probe.inspect_roll(tmp_path, ref, mask)["last_window"] is None

    def frame(path):
        value = int(path.stem)
        return ref if value == 6 else image + value

    monkeypatch.setattr(probe, "load_gray", frame)
    assert probe.inspect_roll(tmp_path, ref, mask)["last_window"] is None
    monkeypatch.setattr(probe, "load_gray", lambda p: image + int(p.stem))
    assert probe.inspect_roll(tmp_path, ref, mask)["last_window"]["max_distance_px"] == 0.0
