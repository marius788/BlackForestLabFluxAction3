"""Unit tests for cloud/sim_scene.py (Staunton meshes, group-3 colliders, clean workcell, lab layout)."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

NEXARM_F3A = Path(__file__).resolve().parents[1]
CLOUD_DIR = NEXARM_F3A / "cloud"
SCENE_XML = NEXARM_F3A.parent / "Schach" / "chess_scene.xml"

if str(CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(CLOUD_DIR))

import sim  # noqa: E402
import sim_camera  # noqa: E402
import sim_scene  # noqa: E402


def test_v2_overview_lighting_is_local_to_one_render():
    from sim_lighting import CameraLighting

    cfg = sim_camera.load_config(dataset="nexarm_chess_v2_so101")
    model = sim.build_model(SCENE_XML, appearance=cfg)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lighting = CameraLighting(model, cfg["scene"]["view_lighting"])
    scene = mujoco.MjvScene(model, maxgeom=2000)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    arm = model.geom("link_2_visual").id

    def update(name):
        cam.fixedcamid = model.camera(name).id
        mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, cam,
                               mujoco.mjtCatBit.mjCAT_ALL, scene)
        return next(g for g in scene.geoms[:scene.ngeom]
                    if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == arm)

    wrist_rgb = update("wrist").rgba.copy()
    wrist_dir = scene.lights[scene.nlight - 1].dir.copy()
    overview = update("scene")
    lighting.apply(scene)
    assert overview.rgba[0] > wrist_rgb[0]
    assert not np.allclose(scene.lights[scene.nlight - 1].dir, wrist_dir)
    np.testing.assert_array_equal(update("wrist").rgba, wrist_rgb)
    np.testing.assert_array_equal(scene.lights[scene.nlight - 1].dir, wrist_dir)


def test_staunton_meshes_and_group3_colliders():
    cfg = sim_camera.load_config()
    model = sim.build_model(SCENE_XML, appearance=cfg)

    # All 6 authentic Staunton visual meshes registered with non-trivial geometry
    for kind in sim_scene.PIECE_KINDS:
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"staunton_{kind}")
        assert mid >= 0, f"Missing Staunton mesh staunton_{kind}"
        assert int(model.mesh_vertnum[mid]) >= 100
        assert int(model.mesh_facenum[mid]) >= 150

    # All 32 chess pieces have group=2 visual mesh (non-colliding) and group=3 slim physics collider
    vis_count = 0
    col_count = 0
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if (gname.startswith("w_") or gname.startswith("b_")) and gname.endswith("_vis_mesh"):
            vis_count += 1
            assert int(model.geom_group[gid]) == 2
            assert int(model.geom_contype[gid]) == 0
            assert int(model.geom_conaffinity[gid]) == 0
            assert int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH)
        elif (gname.startswith("w_") or gname.startswith("b_")) and gname.endswith("_body"):
            col_count += 1
            assert int(model.geom_group[gid]) == 3
            assert int(model.geom_contype[gid]) == 2
            assert int(model.geom_conaffinity[gid]) == 3
            assert int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)

    assert vis_count == 32
    assert col_count == 32


def test_workcell_artifacts_deleted_and_lab_layout():
    cfg = sim_camera.load_config()
    model = sim.build_model(SCENE_XML, appearance=cfg)
    geom_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        for gid in range(model.ngeom)
    }

    # Unused workcell enclosure & panel geoms are deleted cleanly (no alpha=0 ghost shadow casters)
    assert not any(n.startswith("workcell_panel_") for n in geom_names)
    assert not any(n.startswith("workcell_enclosure_") for n in geom_names)
    assert not any(n.startswith("workcell_rail_left") for n in geom_names)
    assert "workcell_plate_base_12x16_8_right_follower" in geom_names

    # Open left lab layout (no pos_y cardboard wall blocking the bright lab room)
    assert "lab_box_wall_pos_y" not in geom_names
    for expected in (
        "lab_cardboard_tray",
        "lab_white_table",
        "lab_box_wall_pos_x",
        "lab_box_wall_neg_x",
        "lab_box_wall_neg_y",
        "lab_wall_backdrop",
    ):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, expected)
        assert gid >= 0, f"Missing lab geom {expected}"
        assert int(model.geom_contype[gid]) == 0
        assert int(model.geom_conaffinity[gid]) == 0

    # Floor collision remains intact in group=3 so it does not occlude the distant left wall
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert floor_id >= 0
    assert int(model.geom_group[floor_id]) == 3
    assert int(model.geom_contype[floor_id]) == 2


def test_procedural_textures_and_backdrop_decode():
    cb = np.frombuffer(sim_scene._make_cardboard_rgb(128, 128), dtype=np.uint8).reshape(128, 128, 3)
    tbl = np.frombuffer(sim_scene._make_table_rgb(128, 128), dtype=np.uint8).reshape(128, 128, 3)
    bm = np.frombuffer(sim_scene._make_board_micro_rgb(128, 128), dtype=np.uint8).reshape(128, 128, 3)

    assert cb.std() > 8.0
    assert tbl.mean() > 210.0 and tbl.std() > 2.0
    assert bm.mean() > 235.0 and bm.std() > 3.0

    decoded = sim_scene._decode_lab_backdrop_rgb()
    assert decoded is not None
    w, h, raw = decoded
    assert w > 0 and h > 0 and len(raw) == w * h * 3


def test_camera_extrinsics_applied_and_render_clean():
    cfg = sim_camera.load_config()
    cfg["wrist"]["pos"] = [0.54351, -0.193, 0.37812]
    cfg["wrist"]["xyaxes"] = [-0.999848, -0.002023, 0.017315, 0.015964, -0.505204, 0.862852]
    robot = sim.MujocoRobot(SCENE_XML, camera_config=cfg, raw_render=True)
    robot.connect()
    try:
        wid = robot.model.camera("wrist").id
        np.testing.assert_allclose(robot.model.cam_pos[wid], cfg["wrist"]["pos"], atol=1e-5)
        img_s = robot.cameras["scene"].geometry(robot.render_source("scene"))
        img_w = robot.cameras["wrist"].geometry(robot.render_source("wrist"))
        assert img_s.shape == (480, 640, 3) and img_s.dtype == np.uint8
        assert img_w.shape == (480, 640, 3) and img_w.dtype == np.uint8
        assert img_s.std() > 20.0 and img_w.std() > 20.0
    finally:
        robot.disconnect()
