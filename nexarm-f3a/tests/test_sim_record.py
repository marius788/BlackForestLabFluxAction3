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
DETAIL = NEXARM_F3A / "config" / "sim_camera_detail.json"


def _load_sim_record():
    if str(CLOUD_DIR) not in sys.path:
        sys.path.insert(0, str(CLOUD_DIR))
    import sim_record as mod

    return mod


sim_record = _load_sim_record()


def test_v2_profile_is_scoped_to_recording_session(tmp_path):
    import mujoco
    from sim import MujocoRobot

    cfg = sim_record.replay_camera_config(tmp_path / "nexarm_chess_v2_so101")
    old = sim_record.replay_camera_config(tmp_path / "V1SchachBauer_clean")
    assert old["lighting"]["shadowsize"] == 2048
    assert cfg["lighting"]["shadowsize"] == 4096
    assert old["board"]["center_xy"] == [0.041, -0.2415]
    assert cfg["board"]["center_xy"] == [0.03025, -0.2395]
    assert cfg["board"]["surface_z"] == 0.054
    assert old["board"]["surface_z"] == 0.056
    assert not old["board"].get("round_pawn_head")
    for camera in ("scene", "wrist"):
        assert cfg[camera]["pos"] != old[camera]["pos"]
    assert cfg["wrist"]["lut"] == old["wrist"]["lut"]
    assert cfg["scene"]["lut"] != old["scene"]["lut"]
    assert "view_lighting" not in cfg["wrist"] and "view_lighting" not in old["scene"]
    robot = MujocoRobot(CHESS_SCENE, camera_config=cfg)
    assert robot.model.vis.quality.shadowsize == 4096
    foot = robot.model.geom("w_pawn_e2_foot")
    stem = robot.model.geom("w_pawn_e2_body")
    assert foot.size[0] > stem.size[0]
    assert foot.pos[2] == pytest.approx(foot.size[1])
    assert stem.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert foot.pos[2] + foot.size[1] == pytest.approx(stem.pos[2] - stem.size[1] - stem.size[0])
    assert stem.pos[2] + stem.size[1] == pytest.approx(0.0256)
    assert stem.size[0] == pytest.approx(0.0052)
    assert robot.model.body("w_pawn_e2").mass[0] == pytest.approx(0.012)


def test_detail_contacts_free_fall_and_finer_solver(tmp_path):
    import mujoco
    from sim import MujocoRobot

    source = tmp_path / "nexarm_chess_v2_so101"
    cfg = sim_record.replay_camera_config(source, DETAIL)
    assert cfg["board"] == sim_record.replay_camera_config(source)["board"]
    cfg["physics"].update(max_step_ms=1, board_friction=0.6)
    cfg["physics"]["mass_g"]["king"] = 17
    robot = MujocoRobot(CHESS_SCENE, camera_config=cfg)
    model, data = robot.model, robot.data
    assert robot.steps == 34
    assert robot.settle_steps == 1000
    assert robot.steps * model.opt.timestep == pytest.approx(1 / 30)
    assert model.geom("chessboard_slab").friction[0] == pytest.approx(0.6)
    assert model.geom("link_6_gripper_base_collision_1").size[0] < 0.015
    pieces = [model.body(i) for i in range(model.nbody) if model.body(i).name.startswith(("w_", "b_"))]
    assert len(pieces) == 32
    for piece in pieces:
        assert piece.mass[0] == pytest.approx(0.017 if "_king_" in piece.name else 0.012)
        assert piece.ipos[2] > 0 and np.all(piece.inertia > 0)
        foot = model.geom(piece.name + "_foot")
        assert foot.pos[2] == pytest.approx(foot.size[1])
    assert model.body("w_king_e1").ipos[2] > model.body("w_pawn_e2").ipos[2]
    assert model.geom("w_pawn_e2_head").type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
    robot.reset()
    # Lift a pawn off the slab. Only gravity should accelerate the free joint.
    pawn = data.joint("w_pawn_e2_joint")
    pawn.qpos[2] += 0.020
    pawn.qvel[:] = 0
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(pawn.qacc[:3], model.opt.gravity, atol=1e-7)
    mujoco.mj_step(model, data, robot.steps * 12)
    assert pawn.qpos[2] == pytest.approx(cfg["board"]["surface_z"], abs=0.0001)


def test_motor_fit_is_only_applied_to_v2_commands(tmp_path):
    from sim import MujocoRobot

    source = tmp_path / "nexarm_chess_v2_so101"
    state = sim_record.replay_camera_config(source)
    action = sim_record.replay_camera_config(source, drive="action")
    assert "servo_kv_scale" not in state["physics"]
    assert "physics" not in sim_record.replay_camera_config(tmp_path / "V1SchachBauer_clean", drive="action")
    original = MujocoRobot(CHESS_SCENE, camera_config=state)
    fitted = MujocoRobot(CHESS_SCENE, camera_config=action)
    assert original.steps == fitted.steps == 17
    np.testing.assert_allclose(fitted.model.actuator_biasprm[:, 2],
                               original.model.actuator_biasprm[:, 2] * action["physics"]["servo_kv_scale"])


def test_v2_board_is_fixed_relative_to_pan_axis_and_all_64_labels():
    from sim import JOINTS, MujocoRobot, square_to_world_xyz
    from sim_camera import load_config

    cfg = load_config(dataset="nexarm_chess_v2_so101")
    robot = MujocoRobot(CHESS_SCENE, camera_config=cfg)
    robot.reset()
    for pan in (0, 12, -12):
        robot.set_initial_pose([pan, -15, -15, 45, 0, 0])
        origin = robot.data.joint(JOINTS[0]).xanchor
        slab = robot.data.geom("chessboard_slab")
        assert np.allclose(slab.xpos[:2] - origin[:2], cfg["board"]["center_xy"], atol=1e-7)
        for file in "abcdefgh":
            for rank in "12345678":
                square = file + rank
                pos = square_to_world_xyz(square, cfg["board"])
                tile = robot.data.geom("chess_square_" + square)
                assert np.allclose(tile.xpos[:2], pos[:2], atol=1e-8)
                assert slab.xpos[2] + robot.model.geom(slab.id).size[2] == pytest.approx(pos[2])


def test_fisheye_board_edge_reconstruction():
    from types import SimpleNamespace
    from check_board_alignment import edge_pose
    from sim_camera import load_config
    from sim_metrics import project_world_to_fisheye

    optics = load_config(dataset="nexarm_chess_v2_so101")["wrist"]
    camera = SimpleNamespace(xpos=np.array([0.05, -0.23, 0.2]), xmat=np.eye(3))
    mid = np.array([0.03, -0.18, 0.0547])
    angle = np.deg2rad(2)
    vector = 0.0355 * np.array([np.cos(angle), np.sin(angle), 0])
    endpoints = np.array([mid + vector / 2, mid - vector / 2])
    uv = project_world_to_fisheye(endpoints, camera.xpos, camera.xmat, optics)
    recovered, yaw = edge_pose(uv, camera, optics, 0.0355)
    assert np.allclose(recovered, mid, atol=1e-8)
    assert yaw == pytest.approx(2)


@pytest.mark.parametrize("preset", [None, DETAIL])
def test_v2_studio_demo_grasps_and_releases_without_moving_neighbors(preset):
    pytest.importorskip("fastapi")
    from check_pawn_replays import screen_move
    from sim import MujocoRobot
    from sim_camera import load_config
    from sim_web import make_demo_stack_chunk

    robot = MujocoRobot(CHESS_SCENE, config_path=sim_record.DEFAULT_CONFIG,
                        camera_config=load_config(preset, dataset="nexarm_chess_v2_so101"))
    robot.reset()

    def commands():
        phase = 0
        for _ in range(20):
            state = np.round(robot.from_sim(robot.data.qpos[robot.qpos]), 3).tolist()
            chunk, phase = make_demo_stack_chunk(state, phase, v2=True)
            yield from np.asarray(chunk)
            if phase == 0:
                return
        pytest.fail("Studio demo did not finish")

    result = screen_move(robot, "move the white pawn from e2 to e4", commands())
    assert result["passed"], result


@pytest.mark.parametrize("part", ["link_6_left_jaw_collision_0", "link_6_gripper_base_collision_0"])
def test_pawn_screen_rejects_transient_contact_even_if_neighbor_recovers(monkeypatch, part):
    from check_pawn_replays import screen_move
    from sim import MujocoRobot, square_to_world_xyz

    robot = MujocoRobot(CHESS_SCENE)
    robot.reset()
    model, data = robot.model, robot.data
    target = data.body("w_pawn_f2")
    neighbor = data.body("w_pawn_g2")
    initial = neighbor.xpos.copy()
    goal = square_to_world_xyz("f4", robot.camera_cfg["board"])

    def transient_step(action, *, on_substep):
        assert data.ncon >= 2
        g = model.geom("w_pawn_g2_body").id
        data.contact.geom[0] = [g, model.geom(part).id]
        data.contact.geom[1] = [model.geom("chessboard_slab").id, g]
        data.contact.dist[1] = -0.012
        target.xpos[2] += 0.03
        neighbor.xpos[2] -= 0.012
        on_substep()
        neighbor.xpos[:] = initial
        target.xpos[:] = goal
        data.contact.geom[:2] = [g, model.geom("chessboard_slab").id]
        data.contact.dist[:2] = 0
        on_substep()

    monkeypatch.setattr(robot, "send_action", transient_step)
    result = screen_move(robot, "move the white pawn from f2 to f4", np.zeros((1, 6)))
    assert result["other_shift_mm"] == 0
    assert result["max_other_shift_mm"] == 12
    assert result["max_penetration_mm"] == 12
    assert result["touched_others"] == "w_pawn_g2"
    assert result["contact_parts"] == part
    assert result["first_contact_frame"] == 0
    assert {"grasp", "release", "unintended_contact"} <= set(result["failed_checks"].split())
    assert not result["passed"]


def test_pawn_variants_preserve_endpoints_and_approach_only():
    from pawn_variants import vary_path

    states = np.zeros((101, 6))
    states[:, 3] = np.arange(101)
    states[50:, 5] = 80
    np.testing.assert_array_equal(vary_path(states, 1, 0), states)
    for speed, length in [(1.1, 92), (0.9, 112)]:
        path = vary_path(states, speed, 0)
        assert len(path) == length
        np.testing.assert_array_equal(path[[0, -1]], states[[0, -1]])
        assert np.all(np.diff(path[:, 3]) > 0)
    for angle in (-3, 3):
        path = vary_path(states, 1, angle)
        assert path[20, 0] == pytest.approx(angle)
        np.testing.assert_allclose(path[40:], states[40:], atol=1e-10)
        np.testing.assert_array_equal(path[:, 1:], states[:, 1:])
    with pytest.raises(ValueError, match="approach"):
        vary_path(np.zeros_like(states), 1, 3)


@pytest.mark.parametrize("speed", (0.9, 1.0, 1.1))
def test_v2_replay_modes_align_state_and_command_clocks(speed):
    from gripper_replay import MODES, prepare_replay
    from joint_map import JointMap

    mapping = JointMap.load(NEXARM_F3A / "config/so101_mapping.json")
    states = np.zeros((101, 6))
    states[:, 0] = np.linspace(-8, 12, len(states))
    states[50:, 5] = 86
    actions = states + 1
    actions[:50, 5] = 10
    actions[50:, 5] = 92
    frame = pd.DataFrame({"observation.state": list(map(mapping.to_model, states)),
                          "action": list(map(mapping.to_model, actions))})
    paths = {mode: prepare_replay(frame, mapping, mode, speed) for mode in MODES}
    baseline = paths["state"]
    assert len(baseline.commands) == round(100 / speed) + 1
    for path in paths.values():
        np.testing.assert_array_equal(path.source_frames, baseline.source_frames)
        np.testing.assert_array_equal(path.state, baseline.state)
        np.testing.assert_array_equal(path.state[[0, -1]], states[[0, -1]])
        np.testing.assert_allclose(path.action, actions[np.floor(path.source_frames).astype(int)])
    np.testing.assert_array_equal(baseline.commands, baseline.state)
    np.testing.assert_array_equal(paths["action"].commands, paths["calibrated"].commands)
    np.testing.assert_array_equal(paths["hybrid"].commands[:, :5], baseline.commands[:, :5])
    np.testing.assert_array_equal(paths["hybrid"].commands[:, 5], paths["action"].commands[:, 5])
    np.testing.assert_array_equal(paths["hybrid"].commands, paths["hybrid-calibrated"].commands)


def test_v2_replay_servo_calibration_is_opt_in(tmp_path):
    from gripper_replay import MODES, camera_config

    source = tmp_path / "nexarm_chess_v2_so101"
    baseline = camera_config(source, "state")
    for mode in MODES:
        config = camera_config(source, mode)
        assert config["board"] == baseline["board"]
        assert config["scene"] == baseline["scene"]
        assert config["wrist"] == baseline["wrist"]
        if mode == "calibrated":
            assert config["physics"]["servo_kv_scale"] == config["action_dynamics"]["servo_kv_scale"]
        elif mode == "hybrid-calibrated":
            assert config["physics"]["servo_kv_scale"] == [1] * 5 + [config["action_dynamics"]["servo_kv_scale"][-1]]
        else:
            assert config["physics"] == baseline["physics"]


def test_variant_export_keeps_pre_command_state_and_applied_so101_action(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from joint_map import JointMap
    from pawn_variants import export_candidates

    mapping = JointMap.load(NEXARM_F3A / "config/so101_mapping.json")
    args = SimpleNamespace(out=tmp_path, source=tmp_path, camera_config=DETAIL)
    saved, events = [], []
    pose = np.zeros(6)
    actual = np.array([0, 0, 0, 0, 0, 88])

    def set_pose(first):
        pose[:] = first

    def render(camera):
        events.append(camera)
        return np.full((2, 3, 3), pose[-1], dtype=np.uint8)

    def send(command):
        events.append("action")
        pose[:] = actual
        return dict(zip(sim_record.KEYS, pose, strict=True))

    robot = SimpleNamespace(connect=lambda: None, disconnect=lambda: None, reset=lambda: None,
                            set_initial_pose=set_pose, camera_cfg={"board": {}}, camera_latency_frames=2,
                            render_delayed=render, send_action=send)
    dataset = SimpleNamespace(add_frame=saved.append, save_episode=lambda: None, finalize=lambda: None)
    (tmp_path / "sim_variants/meta").mkdir(parents=True)
    monkeypatch.setattr(sim_record.LeRobotDataset, "create", lambda **options: dataset)
    monkeypatch.setattr(sim_record, "measured_state", lambda *_: np.array(mapping.to_model(pose)))
    info = dict(fps=30, robot_type="nexarm_follower", features={})
    commands = np.repeat([[0, 0, 0, 0, 0, 95]], 2, axis=0)
    first = np.array([0, 0, 0, 0, 0, 10])
    export_candidates(args, info, mapping, robot, [(46, "fast", "task", commands, None)],
                      initial_states={46: first}, provenance={"replay_mode": "calibrated"})
    assert events == ["scene", "wrist", "action"] * 2
    assert [row["observation.state"][-1] for row in saved] == [90, 12]
    assert [row["action"][-1] for row in saved] == [12, 12]
    assert [row["observation.images.scene"][0, 0, 0] for row in saved] == [10, 88]


def test_drive50_training_split_and_replacement(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    import sim_drive50 as drive

    plan = drive.schedule()
    source_ids = [idx for idx, _ in plan]
    assert len(set(source_ids)) == len(plan) == 66
    assert set(source_ids) <= {*range(40), *range(46, 70), *range(76, 83)}
    assert Counter(v for _, v in plan) == {"fast": 33, "slow": 33}
    episodes = pd.DataFrame({"episode_index": source_ids})
    states = np.zeros((31, 6))
    states[20:, 5] = 80
    data = pd.DataFrame({"observation.state": list(states), "task_index": 0})
    monkeypatch.setattr(drive.record, "load_episode_dataframe", lambda *args: data)
    monkeypatch.setattr(drive.record, "_apply_initial_episode_state", lambda *args: None)
    checks = iter([False, True] + [True] * 64)
    monkeypatch.setattr(drive, "screen_move", lambda *args: {"passed": next(checks), "failed_checks": ""})
    args = SimpleNamespace(source=None)
    chosen = drive.screen(args, {}, episodes, {0: "task"}, None, None, None)
    assert len({c[0] for c in chosen}) == len(chosen) == 50
    assert source_ids[0] not in {c[0] for c in chosen}
    assert Counter(c[1] for c in chosen) == {"fast": 25, "slow": 25}
    monkeypatch.setattr(drive, "screen_move", lambda *args: {"passed": False, "failed_checks": "grasp"})
    with pytest.raises(RuntimeError, match="Insufficient"):
        drive.screen(args, {}, episodes, {0: "task"}, None, None, None)


def test_drive50_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import sim_drive50 as drive

    features = {key: dict(dtype="float32", shape=(6,), names=list(sim_record.KEYS))
                for key in ("observation.state", "action")}
    features.update({f"observation.images.{key}": dict(dtype="video", shape=(96, 128, 3),
                                                      names=["height", "width", "channels"])
                     for key in ("scene", "wrist")})
    info = dict(fps=30, robot_type="so101", features=features)
    args = SimpleNamespace(out=tmp_path, source=tmp_path, camera_config=DETAIL)
    rendered = []
    robot = SimpleNamespace(connect=lambda: None, disconnect=lambda: None, reset=lambda: None,
                            set_initial_pose=lambda q: None, camera_cfg={"board": {}}, camera_latency_frames=2,
                            render_delayed=lambda camera: np.zeros((96, 128, 3), dtype=np.uint8),
                            send_action=lambda q: rendered.append(q) or q)
    monkeypatch.setattr(sim_record, "measured_state", lambda *args: np.zeros(6, dtype=np.float32))
    candidates = [(28, "fast", "task", np.zeros((5, 6)), None),
                  (8, "slow", "task", np.ones((7, 6)), None)]
    target = tmp_path / "sim_variants"
    drive.export_candidates(args, info, None, robot, candidates[:1], video_files_size_in_mb=1)
    assert drive.resume_plan(target, candidates) == (1, [])
    with pytest.raises(RuntimeError, match="screen.csv"):
        drive.resume_plan(target, candidates[::-1])
    (tmp_path / "_tmp").mkdir()
    clip = next((target / "videos/observation.images.wrist").rglob("*.mp4"))
    clip.write_bytes(b"")
    start, repairs = drive.resume_plan(target, candidates)
    assert start == 1 and repairs == [(0, "wrist", clip)]
    drive.repair_video(target, candidates, robot, None, *repairs[0])
    assert drive.resume_plan(target, candidates) == (1, [])
    rendered.clear()
    drive.export_candidates(args, info, None, robot, candidates, resume_from=1)
    assert len(rendered) == 7
    assert drive.resume_plan(target, candidates) == (2, [])
    manifest = json.loads(sim_record.provenance_path_for(target).read_text())["variants"]
    assert [item["source_episode"] for item in manifest] == [28, 8]


def test_replay_preserves_dataset_frame(tmp_path):
    from types import SimpleNamespace

    source = tmp_path / "v2_so101"
    meta = source / "meta"
    meta.mkdir(parents=True)
    info = {"features": {key: {"names": sim_record.KEYS} for key in ("observation.state", "action")}}
    with pytest.raises(ValueError, match="missing meta"):
        sim_record.replay_mapping(source, info)
    path = NEXARM_F3A / "config" / "so101_mapping.json"
    (meta / path.name).write_bytes(path.read_bytes())
    mapping = sim_record.replay_mapping(source, info)
    labels = np.array([[1.1, -24.7, 37, 45, 7, 15]], dtype=np.float32)
    commands = sim_record.robot_values(labels, mapping)
    np.testing.assert_allclose(commands[0], [0, 20, -30, 45, 10, 85], atol=1e-5)
    robot = SimpleNamespace(data=SimpleNamespace(qpos=commands), qpos=0, from_sim=lambda x: x)
    np.testing.assert_array_equal(sim_record.measured_state(robot, mapping), labels[0])
    assert labels[0, 5] == 15
    info["features"]["action"]["names"] = sim_record.KEYS[::-1]
    with pytest.raises(ValueError, match="joint order"):
        sim_record.replay_mapping(source, info)


def test_native_replay_stays_in_nexarm_frame(tmp_path):
    mapping = sim_record.replay_mapping(tmp_path / "native", {})
    states = np.zeros((3, 6), dtype=np.float32)
    assert sim_record.robot_values(states, mapping) is states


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
