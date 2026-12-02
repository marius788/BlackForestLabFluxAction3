"""Unit and end-to-end tests for cloud/sim_record.py (LeRobot v3.0 MuJoCo dataset exporter)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.core.arrays.arrow.extension_types  # noqa: F401
import pyarrow.parquet as pq
import pytest

NEXARM_F3A = Path(__file__).resolve().parents[1]
CLOUD_DIR = NEXARM_F3A / "cloud"
REF_DATASET = NEXARM_F3A.parent / "local" / "V1SchachBauer_clean"
CHESS_SCENE = NEXARM_F3A.parent / "Schach" / "chess_scene.xml"


def _load_sim_record():
    if str(CLOUD_DIR) not in sys.path:
        sys.path.insert(0, str(CLOUD_DIR))
    import sim_record as mod

    return mod


sim_record = _load_sim_record()


def test_parse_episode_selection():
    avail = list(range(9))
    assert sim_record.parse_episode_selection(None, avail) == avail
    assert sim_record.parse_episode_selection(["4"], avail) == [4]
    assert sim_record.parse_episode_selection(["0,2", "5-7"], avail) == [0, 2, 5, 6, 7]
    assert sim_record.parse_episode_selection(["4", "4"], avail) == [4]

    with pytest.raises(ValueError, match="not in source"):
        sim_record.parse_episode_selection(["99"], avail)
    with pytest.raises(ValueError, match="start > end"):
        sim_record.parse_episode_selection(["5-2"], avail)


def test_build_output_path_requires_sim_in_name(tmp_path):
    p = sim_record.build_output_path(tmp_path, name_prefix="V1SchachBauer_sim")
    assert "sim" in p.name.lower()
    assert sim_record.provenance_path_for(p) == tmp_path / f"{p.name}_provenance.json"

    with pytest.raises(ValueError, match="must contain 'sim'"):
        sim_record.build_output_path(tmp_path, explicit_out=tmp_path / "V1SchachBauer_clean")


def test_resolve_default_out_dir(tmp_path, monkeypatch):
    fake_home = tmp_path / "lerobot_home"
    (fake_home / "local").mkdir(parents=True)
    monkeypatch.setenv("HF_LEROBOT_HOME", str(fake_home))
    assert sim_record.resolve_default_out_dir() == fake_home / "local"

    monkeypatch.delenv("HF_LEROBOT_HOME", raising=False)
    monkeypatch.setattr(sim_record, "GDRIVE_OUT_DIR", tmp_path / "nonexistent_gdrive")
    assert sim_record.resolve_default_out_dir() == sim_record.REPO_ROOT.parent / "local"


def test_build_rgb_encoder_config_matches_reference():
    if not (REF_DATASET / "meta" / "info.json").is_file():
        pytest.skip("Reference dataset V1SchachBauer_clean not present")
    ref_info = json.loads((REF_DATASET / "meta" / "info.json").read_text(encoding="utf-8"))
    enc = sim_record.build_rgb_encoder_config(ref_info)
    assert enc.vcodec == "libsvtav1"
    assert enc.pix_fmt == "yuv420p"
    assert enc.g == 2
    assert enc.crf == 30
    assert enc.preset == 12
    assert enc.fast_decode == 0
    assert enc.video_backend == "pyav"
    assert enc.extra_options == {}


def test_sim_record_end_to_end_export_and_parity(tmp_path):
    pytest.importorskip("mujoco")
    if not (REF_DATASET / "meta" / "info.json").is_file():
        pytest.skip("Reference dataset V1SchachBauer_clean not present")
    if not CHESS_SCENE.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    out_dir = tmp_path / "V1SchachBauer_sim_unit_test"
    target, prov_path = sim_record.replay_and_export(
        source=REF_DATASET,
        explicit_out=out_dir,
        episodes=[0, 4],
        seed=42,
        scene=CHESS_SCENE,
        camera_config=NEXARM_F3A / "config" / "sim_camera.json",
        config_path=NEXARM_F3A / "config" / "inference.yaml",
        encoder_threads=1,
        streaming_encoding=True,
        workers=1,
        max_frames=6,
    )

    assert target == out_dir
    assert prov_path == tmp_path / "V1SchachBauer_sim_unit_test_provenance.json"
    assert prov_path.is_file()
    # Provenance must NOT live inside meta/
    assert not list((target / "meta").glob("*provenance*"))

    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    for key in ("git_commit", "sim_camera_sha256", "seed", "source_dataset", "episodes", "command", "timestamp"):
        assert key in prov
    assert prov["seed"] == 42
    assert prov["episodes"] == [0, 4]
    assert prov["total_frames"] == 12
    assert prov["drive"] == "state"
    assert prov["camera_latency_frames"] == 2
    assert set(prov["detected_piece_layouts"].keys()) == {"0", "4"}

    # 1. Exact info.json §5A parity
    ref_info = json.loads((REF_DATASET / "meta" / "info.json").read_text(encoding="utf-8"))
    sim_info = json.loads((target / "meta" / "info.json").read_text(encoding="utf-8"))
    assert sim_record.compare_info_json(sim_info, ref_info) == []
    assert sim_info["total_episodes"] == 2
    assert sim_info["total_frames"] == 12
    assert sim_info["splits"] == {"train": "0:2"}

    # 2. Exact timestamps, frame counts, and actions vs reference; episode concatenation timestamps
    ep_meta = pq.read_table(target / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pandas()
    assert len(ep_meta) == 2
    assert ep_meta["length"].tolist() == [6, 6]
    assert ep_meta["videos/observation.images.scene/file_index"].tolist() == [0, 0]
    assert ep_meta["videos/observation.images.scene/from_timestamp"].tolist() == pytest.approx([0.0, 0.2], abs=1e-4)
    assert ep_meta["videos/observation.images.scene/to_timestamp"].tolist() == pytest.approx([0.2, 0.4], abs=1e-4)

    sim_data = pq.read_table(target / "data" / "chunk-000" / "file-000.parquet").to_pandas()
    ref_data = pq.read_table(REF_DATASET / "data" / "chunk-000" / "file-000.parquet").to_pandas()
    assert len(sim_data) == 12
    for new_ep, src_ep in enumerate((0, 4)):
        s_ep = sim_data[sim_data["episode_index"] == new_ep].sort_values("frame_index")
        r_ep = ref_data[ref_data["episode_index"] == src_ep].sort_values("frame_index").iloc[:6]
        np.testing.assert_array_equal(s_ep["timestamp"].to_numpy(), r_ep["timestamp"].to_numpy())
        np.testing.assert_array_equal(
            np.stack(s_ep["action"].to_numpy()),
            np.stack(r_ep["action"].to_numpy()),
        )

    # 3. Exact PyAV stream properties (§2)
    for cam in ("scene", "wrist"):
        mp4 = target / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
        assert mp4.is_file()
        props = sim_record.inspect_video_stream(mp4)
        assert props["codec"] in ("av1", "libdav1d")
        assert props["profile"] == "Main"
        assert props["width"] == 640
        assert props["height"] == 480
        assert props["pix_fmt"] == "yuv420p"
        assert props["average_rate"] == "30"
        assert props["base_rate"] == "30"
        assert props["time_base"] == "1/90000"
        assert props["frames"] == 12
        assert props["color_range"] == 1
        assert props["colorspace"] == 2
        assert props["color_primaries"] == 2
        assert props["color_trc"] == 2
        assert set(props["keyframe_intervals"]).issubset({1, 2})

    # 4. tools/check_f3a_dataset.py reports OK
    proc = subprocess.run(
        [sys.executable, str(NEXARM_F3A / "tools" / "check_f3a_dataset.py"), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout

    # 5. LeRobotDataset batch keys, shapes, and dtypes match V1SchachBauer_clean
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ref_ds = LeRobotDataset(repo_id="local/V1SchachBauer_clean", root=REF_DATASET, episodes=[0])
    sim_ds = LeRobotDataset(repo_id=f"local/{target.name}", root=target)
    ref_item = ref_ds[0]
    sim_item = sim_ds[0]
    assert set(sim_item.keys()) == set(ref_item.keys())
    for k in ref_item:
        rv, sv = ref_item[k], sim_item[k]
        assert type(sv) is type(rv), f"type mismatch on {k}: {type(sv)} vs {type(rv)}"
        if hasattr(rv, "shape"):
            assert sv.shape == rv.shape, f"shape mismatch on {k}: {sv.shape} vs {rv.shape}"
            assert sv.dtype == rv.dtype, f"dtype mismatch on {k}: {sv.dtype} vs {rv.dtype}"


def test_sim_record_parallel_workers_determinism(tmp_path):
    """Confirm --workers 1 vs --workers 2 produces bit-identical states, actions, timestamps, and decoded frames."""
    pytest.importorskip("mujoco")
    if not (REF_DATASET / "meta" / "info.json").is_file():
        pytest.skip("Reference dataset V1SchachBauer_clean not present")
    if not CHESS_SCENE.is_file():
        pytest.skip("Schach/chess_scene.xml not present")

    import av

    common = dict(
        source=REF_DATASET,
        episodes=[0, 4],
        seed=42,
        scene=CHESS_SCENE,
        camera_config=NEXARM_F3A / "config" / "sim_camera.json",
        config_path=NEXARM_F3A / "config" / "inference.yaml",
        encoder_threads=1,
        streaming_encoding=False,
        max_frames=4,
    )
    out1, prov1 = sim_record.replay_and_export(explicit_out=tmp_path / "V1SchachBauer_sim_w1", workers=1, **common)
    out2, prov2 = sim_record.replay_and_export(explicit_out=tmp_path / "V1SchachBauer_sim_w2", workers=2, **common)

    assert json.loads(prov1.read_text(encoding="utf-8"))["workers"] == 1
    assert json.loads(prov2.read_text(encoding="utf-8"))["workers"] == 2
    assert not (out2 / "_sim_shards_tmp").exists()

    df1 = pq.read_table(out1 / "data" / "chunk-000" / "file-000.parquet").to_pandas()
    df2 = pq.read_table(out2 / "data" / "chunk-000" / "file-000.parquet").to_pandas()
    np.testing.assert_array_equal(df1["timestamp"].to_numpy(), df2["timestamp"].to_numpy())
    np.testing.assert_array_equal(np.stack(df1["action"].to_numpy()), np.stack(df2["action"].to_numpy()))
    np.testing.assert_array_equal(
        np.stack(df1["observation.state"].to_numpy()),
        np.stack(df2["observation.state"].to_numpy()),
    )

    for cam in ("scene", "wrist"):
        p1 = out1 / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
        p2 = out2 / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
        with av.open(str(p1)) as c1, av.open(str(p2)) as c2:
            f1 = [fr.to_ndarray(format="rgb24") for fr in c1.decode(c1.streams.video[0])]
            f2 = [fr.to_ndarray(format="rgb24") for fr in c2.decode(c2.streams.video[0])]
        assert len(f1) == len(f2) == 8
        for a, b in zip(f1, f2, strict=True):
            np.testing.assert_array_equal(a, b)

