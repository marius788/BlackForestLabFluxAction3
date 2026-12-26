import json

import numpy as np
import pytest
import torch

from vision.data import records
from vision.evaluate import score, summarize
from vision.geometry import HEIGHT, LOCAL, SceneCamera, params
from vision.inference import Stability, geometry
from vision.models import Detection, KingNet, decode, loss
from vision.real import window


def point(angle=0.0, offset=0.0, state="lying"):
    theta = np.deg2rad(angle)
    pts = np.c_[
        0.04 + offset + np.cos(theta) * (LOCAL - LOCAL[1]),
        -0.28 + np.sin(theta) * (LOCAL - LOCAL[1]),
        0.022 + HEIGHT,
    ]
    cam = SceneCamera(params())
    return geometry(
        Detection(state, tuple(map(tuple, cam.project(pts))), (0.99,) * 3, 0.99, (1.0,) * 3, 0.99), cam
    )


def test_gate():
    gate = Stability()
    for k in range(4):
        out = gate.update(point(179 if k % 2 else 1), k / 10.0)
        assert out.valid == (k == 3)
    p, axis = out.measurement()
    assert np.isclose(p[2], 0.0337) and np.isclose(np.linalg.norm(axis), 1.0)
    assert not gate.update(point(), 0.4, duplicate=True).valid
    with pytest.raises(ValueError):
        gate.update(point(), 0.5, False).measurement()
    for state in ("standing", "absent", "unknown"):
        assert not gate.update(point(state=state), 0.6).valid
    for k in range(4):
        out = gate.update(point(offset=0.002 * k), 1 + k / 10.0)
    assert out.rejection_reason == "moving"
    assert not gate.update(point(), 3.0).valid


def test_splits_and_provenance(tmp_path):
    row = {"group": "a", "source": "real", "image": "a.png", "split": "test", "frame": 4}
    manifest = tmp_path / "frames.jsonl"
    manifest.write_text(json.dumps(row))
    assert not list(records([tmp_path]))
    edits = tmp_path / "annotations.jsonl"
    edits.write_text(json.dumps({"image": "a.png", "origin": "assisted"}))
    with pytest.raises(ValueError):
        list(records([tmp_path]))
    edits.write_text(json.dumps({"image": "a.png", "origin": "manual"}))
    assert len(list(records([tmp_path]))) == 1
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, frame=5, split="val")))
    with pytest.raises(ValueError):
        list(records([tmp_path]))


def test_windows():
    actions = np.zeros((110, 6))
    actions[10:60, 5] = actions[90:100, 5] = 100.0
    assert window(actions, False, 30) == (48, 90, True)
    assert window(actions, True, 30) == (0, 10, True)


def test_decode():
    y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    heat = (-((x - 5.2) ** 2 + (y - 6.8) ** 2) / 2).expand(1, 3, 16, 16)
    r = decode((heat, torch.tensor([[0.0, 0.0, 10.0, 0.0]]), torch.ones(1, 3)))[0]
    np.testing.assert_allclose(r.uv[0], [22.3, 28.7], atol=0.15)
    assert r.state == "lying"


@pytest.mark.parametrize("arch", ["tiny", "multi48"])
def test_loss(arch):
    out = KingNet(arch)(torch.rand(2, 3, 64, 80))
    value = loss(out, torch.tensor([0, 2]), torch.zeros(2, 3, 2), torch.zeros(2, 3, dtype=torch.bool))
    assert torch.isfinite(value)
    value.backward()


def test_metrics():
    p = point()
    row = {"state": "lying", "visible": [True] * 3, "image": "a", "group": "a", "source": "real", "uv": p.uv}
    r = score(row, p, SceneCamera(params()), 3.0)
    stats = summarize([r])
    assert stats["position_mm"]["p50_p90_p95"][0] < 0.001 and r["metric_proxy"]
    assert stats["rejected"] == 1 and stats["free_recall"] == 1


def test_multichunk(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from vision.real import VIDEO, requests

    (tmp_path / "meta/episodes").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(
        json.dumps(
            {
                "total_episodes": 2,
                "fps": 30,
                "data_path": "{chunk_index}_{file_index}.parquet",
                "video_path": "{video_key}/{chunk_index}/{file_index}.mp4",
            }
        )
    )
    for i in range(2):
        row = {"episode_index": i, "length": 2, "dataset_from_index": i * 2, "dataset_to_index": i * 2 + 2}
        row.update(
            {
                "data/chunk_index": i,
                "data/file_index": 3,
                VIDEO + "from_timestamp": 12.0,
                VIDEO + "to_timestamp": 12.07,
                VIDEO + "file_index": 4,
                VIDEO + "chunk_index": i,
            }
        )
        pq.write_table(pa.Table.from_pylist([row]), tmp_path / f"meta/episodes/{i}.parquet")
        pq.write_table(
            pa.table(
                {
                    "episode_index": [i] * 2,
                    "frame_index": [0, 1],
                    "index": [2 * i, 2 * i + 1],
                    "timestamp": [0.0, 1 / 30],
                    "action": [[0.0] * 6] * 2,
                }
            ),
            tmp_path / f"{i}_3.parquet",
        )
    fps, files = requests(tmp_path, 1)
    assert fps == 30 and len(files) == 2
    for path, items in files.items():
        assert items[1]["timestamp"] == pytest.approx(12 + 1 / 30)
        assert int(path.parent.name) == items[1]["episode"]


def test_dino_adapter(monkeypatch):
    class TestFeatures(torch.nn.Module):
        def get_intermediate_layers(self, x, n, reshape):
            assert x.shape == (1, 3, 490, 644) and n == [11, 23] and reshape
            return [torch.zeros(1, 1024, 35, 46)] * 2

    monkeypatch.setenv("DINOV2_REPO", "test")
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kw: TestFeatures())
    with torch.inference_mode():
        out = KingNet("dino").eval()(torch.zeros(1, 3, 480, 640))
    assert out[0].shape == (1, 3, 120, 160)


def test_yolo_labels():
    from vision.yolo import line

    r = {
        "state": "lying",
        "visible": [True, False, True],
        "uv": [[12, 10], [20, 12], [45, 22]],
        "bbox": [5, 5, 55, 37],
    }
    a = np.fromstring(line(r), sep=" ")
    assert a.size == 14 and a[0] == 1 and list(a[7::3]) == [2, 0, 2]
    assert not line({"state": "absent"})


def test_raw_classical_never_releases():
    from vision.inference import RawOpenCV

    ref = np.full((480, 640, 3), 170, np.uint8)
    frame = ref.copy()
    frame[300:317, 258:320] = 0
    provider = RawOpenCV(ref)
    for i in range(6):
        frame[0, 0] = i
        estimate = provider(frame, i / 10, True)
        assert estimate.detected and not estimate.valid


def test_measurement_never_falls_back():
    from vision.handover import FramesProvider, MatchedBase

    b = object.__new__(MatchedBase)
    b.measured = None
    b.king_true = lambda: pytest.fail("unexpected ground truth")
    assert not b._king()[0].any()
    from types import SimpleNamespace

    assert FramesProvider(SimpleNamespace(), []).measure(b) is None
    assert b.abort_reason == "missing_frames"


def test_pseudo_labels_are_opt_in_and_train_only(tmp_path):
    row = {"source": "real", "origin": "pseudo", "image": "a.png", "group": "ep0", "frame": 3}
    manifest = tmp_path / "frames.jsonl"
    manifest.write_text(json.dumps(dict(row, split="train")))
    assert not list(records([tmp_path]))
    assert len(list(records([tmp_path], allow_pseudo=True))) == 1
    manifest.write_text(json.dumps(dict(row, split="test")))
    with pytest.raises(ValueError, match="training"):
        list(records([tmp_path], allow_pseudo=True))


def test_live_batch_counts_rejections_separately():
    from vision.live_trials import summary

    rows = [
        {"phase1": True, "measured": True, "lifted": True, "success": False, "abort": ""},
        {"phase1": True, "measured": False, "success": False, "abort": "uncertain"},
        {"phase1": False, "measured": False, "success": False, "abort": "phase1_failed"},
    ]
    assert summary(rows) == {
        "trials": 3,
        "phase1": 2,
        "released": 1,
        "lifted": 1,
        "success": 0,
        "rejections": {"uncertain": 1, "phase1_failed": 1},
    }


def test_retry_waits_then_aborts_or_plans_only_from_released_pose():
    from dataclasses import replace
    from types import SimpleNamespace

    from vision.pipeline_demo import CameraTrialBase

    base = object.__new__(CameraTrialBase)
    base.trace_enabled = False
    base.env = SimpleNamespace(t=14, cmd=np.zeros(6))
    base.render = SimpleNamespace(frame=lambda: np.zeros((2, 2, 3)))
    base.mode = "lift"
    base.frames = []
    base.measured = None
    base.retry_steps = 20
    base.SETTLE_MAX_STEPS = 12
    base._settle_t = 13
    base._plan_measured = lambda: pytest.fail("should not call IK without a released pose")
    base.provider = SimpleNamespace(observe=lambda *_: replace(point(), rejection_reason="settling"))
    base._sample_while_waiting()
    assert base.mode == "lift" and base.measured is None
    base._settle_t = 33
    base._sample_while_waiting()
    assert base.mode == "abort" and base.abort_reason == "settling"
    base.mode = "lift"
    base.provider.observe = lambda *_: replace(point(), valid=True, stable=True)
    base._plan_measured = lambda: base.measured is not None
    base._sample_while_waiting()
    assert base.mode == "pick" and base.measured is not None


def test_preview_does_not_advance_measurement_noise():
    from types import SimpleNamespace

    from vision.synthetic import Render

    class Sensor:
        rng = np.random.default_rng(123)

        def __call__(self, image):
            return self.rng.integers(0, 10_000)

    renderer = object.__new__(Render)
    renderer.cam = Sensor()
    renderer.r = SimpleNamespace(render=lambda: None)
    renderer.update = lambda: None
    renderer.frame(rng=np.random.default_rng(8))
    expected = np.random.default_rng(123).integers(0, 10_000)
    assert renderer.frame() == expected
