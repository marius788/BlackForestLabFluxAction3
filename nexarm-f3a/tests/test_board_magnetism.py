"""Unit and physics tests for V3 board magnetism, hinge-tent slope, fold crease, and rim lip."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

NEXARM_F3A = Path(__file__).resolve().parents[1]
for p in (NEXARM_F3A, NEXARM_F3A / "cloud", NEXARM_F3A / "rl"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim import DEFAULT_CONFIG, MujocoRobot  # noqa: E402
from sim_camera import load_config  # noqa: E402
from sim_physics import BoardMagnetism  # noqa: E402
from sim_v3.build_scene import QUEENS_KISS_LAYOUT, build as build_v3  # noqa: E402

DETAIL_CFG = NEXARM_F3A / "config" / "sim_camera_detail.json"
SCENE_XML = NEXARM_F3A.parent / "Schach" / "chess_scene.xml"


def test_v2_remains_non_magnetic():
    cfg = load_config(dataset="nexarm_chess_v2_so101")
    robot = MujocoRobot(SCENE_XML, config_path=DEFAULT_CONFIG, camera_config=cfg)
    assert robot.magnet is None


def test_v3_fold_crease_and_piece_only_rim_lip():
    model, cfg = build_v3(camera_config=DETAIL_CFG, piece_layout=QUEENS_KISS_LAYOUT)
    assert cfg["board"]["hinge_tent_deg"] == pytest.approx(0.35)
    # Visual fold crease runs along Y between File d and File e (local x = 0)
    crease = model.geom("chessboard_fold_crease")
    assert crease.size[1] > 0.10 and crease.size[0] < 0.003

    # Piece-only (contype=4, conaffinity=2) 2 mm rim lip along outer board frame
    for edge in ("west", "east", "south", "north"):
        rim = model.geom(f"chessboard_rim_{edge}")
        assert int(rim.group[0]) == 3
        assert int(rim.contype[0]) == 4
        assert int(rim.conaffinity[0]) == 2
        assert float(rim.size[2]) == pytest.approx(0.001, abs=1e-5)  # half-height = 1 mm -> 2 mm tall


def test_v3_magnet_force_law_cutoffs_and_mj_applyFT_equivalence():
    model, cfg = build_v3(camera_config=DETAIL_CFG, piece_layout=QUEENS_KISS_LAYOUT)
    assert "magnet" in cfg["board"]
    mag = BoardMagnetism.from_config(model, cfg)
    assert mag is not None
    assert mag.force_n > 0.0
    assert mag.hinge_tent_deg > 0.0

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    king_id = model.body("b_king_e8").id
    king_jid = int(model.body_jntadr[king_id])
    king_qadr = int(model.jnt_qposadr[king_jid])
    king_dadr = int(model.jnt_dofadr[king_jid])

    # 1. Pure magnetism (hinge_tent_deg=0): upright full pull at foot, zero torque
    mag.hinge_tent_deg = 0.0
    mag.apply(model, data)
    qfrc = data.qfrc_applied[king_dadr : king_dadr + 6].copy()
    assert qfrc[2] == pytest.approx(-mag.force_n, rel=1e-6)
    assert abs(qfrc[0]) < 1e-12 and abs(qfrc[1]) < 1e-12
    assert np.linalg.norm(qfrc[3:6]) < 1e-12

    # 2. Lifted by 1 decay length: force drops by 1 / 2^3 = 1/8
    data.qpos[king_qadr + 2] += mag.decay_m
    mujoco.mj_forward(model, data)
    mag.apply(model, data)
    assert data.qfrc_applied[king_dadr + 2] == pytest.approx(-mag.force_n / 8.0, rel=1e-6)

    # 3. Lifted beyond max_gap_m and TENT_MAX_LOCAL_Z_M: zero force (even with tent active)
    mag.hinge_tent_deg = mag.nominal_hinge_tent_deg
    data.qpos[king_qadr + 2] += max(mag.max_gap_m, mag.TENT_MAX_LOCAL_Z_M) + 0.01
    mujoco.mj_forward(model, data)
    mag.apply(model, data)
    np.testing.assert_allclose(data.qfrc_applied[king_dadr : king_dadr + 6], 0.0, atol=1e-12)

    # 4. Lying on its side (90 deg tilt) with tent=0: cos(theta)==0 -> zero magnetic force
    mag.hinge_tent_deg = 0.0
    mujoco.mj_resetData(model, data)
    data.qpos[king_qadr + 3 : king_qadr + 7] = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]
    mujoco.mj_forward(model, data)
    mag.apply(model, data)
    np.testing.assert_allclose(data.qfrc_applied[king_dadr : king_dadr + 6], 0.0, atol=1e-12)

    # 5. Outside board playing area (over red collection box): zero force (magnet + tent)
    mag.hinge_tent_deg = mag.nominal_hinge_tent_deg
    mujoco.mj_resetData(model, data)
    data.qpos[king_qadr : king_qadr + 2] = [-0.294, -0.365]
    mujoco.mj_forward(model, data)
    mag.apply(model, data)
    np.testing.assert_allclose(data.qfrc_applied[king_dadr : king_dadr + 6], 0.0, atol=1e-12)

    # 6. Machine-precision equivalence of direct qfrc_applied vs mujoco.mj_applyFT (tilted, mag + tent!)
    mujoco.mj_resetData(model, data)
    qn = np.array([0.85, -0.30, 0.25, 0.35], dtype=float)
    qn /= np.linalg.norm(qn)
    data.qpos[king_qadr + 2] += 0.002
    data.qpos[king_qadr + 3 : king_qadr + 7] = qn
    mujoco.mj_forward(model, data)
    mag.apply(model, data)
    qfrc_direct = data.qfrc_applied[king_dadr : king_dadr + 6].copy()

    # Reconstruct exact same two wrenches via mujoco.mj_applyFT
    qfrc_ref = np.zeros(model.nv, dtype=np.float64)
    zero_t = np.zeros(3, dtype=np.float64)
    bmat = data.xmat[model.body("chessboard").id].reshape(3, 3)
    bnorm = bmat[:, 2]
    b_x = bmat[:, 0]
    pmat = data.xmat[king_id].reshape(3, 3)
    gap = float(np.dot(data.xpos[king_id] - data.xpos[model.body("chessboard").id], bnorm))
    cos_th = float(np.dot(pmat[:, 2], bnorm))
    f_mag = mag.force_n * cos_th / ((1.0 + max(0.0, gap) / mag.decay_m) ** 3)
    mujoco.mj_applyFT(model, data, -f_mag * bnorm, zero_t, data.xpos[king_id], king_id, qfrc_ref)
    g_n = -float(np.dot(model.opt.gravity, bnorm))
    f_tent = float(model.body_mass[king_id]) * g_n * math.sin(math.radians(mag.hinge_tent_deg))
    mujoco.mj_applyFT(model, data, f_tent * b_x, zero_t, data.xipos[king_id], king_id, qfrc_ref)
    np.testing.assert_allclose(qfrc_direct, qfrc_ref[king_dadr : king_dadr + 6], rtol=1e-12, atol=1e-12)


def test_v3_hinge_tent_direction_and_tilt_hold():
    model, cfg = build_v3(camera_config=DETAIL_CFG, piece_layout=QUEENS_KISS_LAYOUT)
    robot = MujocoRobot(model, fps=30, config_path=DEFAULT_CONFIG, camera_config=cfg)
    assert robot.magnet is not None
    robot.reset()

    # 1. Hinge tent pushes e5 King toward -X (h-file) and d5 Queen toward +X (a-file)
    robot.magnet.apply(model, robot.data)
    king_dadr = int(model.jnt_dofadr[model.body("b_king_e8").jntadr[0]])
    queen_dadr = int(model.jnt_dofadr[model.body("w_queen_d1").jntadr[0]])
    assert robot.data.qfrc_applied[king_dadr] < 0.0    # -X world (toward h-file)
    assert robot.data.qfrc_applied[queen_dadr] > 0.0   # +X world (toward a-file)

    # 2. Restoring angular acceleration when slightly tilted around +X (contact-free, zero gravity)
    king_id = model.body("b_king_e8").id
    king_jid = int(model.body_jntadr[king_id])
    king_qadr = int(model.jnt_qposadr[king_jid])
    half = math.radians(5.0) / 2.0
    model.opt.gravity[:] = [0.0, 0.0, 0.0]
    robot.data.qpos[king_qadr + 2] += 0.002
    robot.data.qpos[king_qadr + 3 : king_qadr + 7] = [math.cos(half), math.sin(half), 0.0, 0.0]
    robot.data.qvel[:] = 0.0
    mujoco.mj_step1(model, robot.data)
    robot.magnet.apply(model, robot.data)
    mujoco.mj_fwdAcceleration(model, robot.data)
    assert robot.data.qacc_smooth[king_dadr + 3] < -1.0
    model.opt.gravity[:] = [0.0, 0.0, -9.81]

    # 3. Pieces hold firmly at 45 deg with nominal 0.18 N, and at 90 deg with 0.32 N
    robot.reset()
    init_pos = {name: robot.data.body(name).xpos.copy() for name in QUEENS_KISS_LAYOUT}
    rad45 = math.radians(45.0)
    model.opt.gravity[:] = [9.81 * math.sin(rad45), 0.0, -9.81 * math.cos(rad45)]
    robot.step_physics(300)
    for name in QUEENS_KISS_LAYOUT:
        disp_mm = float(np.linalg.norm(robot.data.body(name).xpos - init_pos[name])) * 1000.0
        assert disp_mm < 2.0, f"{name} moved {disp_mm:.1f} mm at 45 deg tilt"

    model.opt.gravity[:] = [0.0, 0.0, -9.81]
    robot.reset()
    robot.magnet.force_n = 0.32
    init_pos = {name: robot.data.body(name).xpos.copy() for name in QUEENS_KISS_LAYOUT}
    model.opt.gravity[:] = [9.81, 0.0, 0.0]
    robot.step_physics(300)
    for name in QUEENS_KISS_LAYOUT:
        disp_mm = float(np.linalg.norm(robot.data.body(name).xpos - init_pos[name])) * 1000.0
        assert disp_mm < 2.0, f"{name} moved {disp_mm:.1f} mm at 90 deg tilt (0.32 N)"


def test_qk_env_magnetism_and_hinge_tent_dr():
    pytest.importorskip("cv2")
    from qk_env import DEFAULT_QK_DR, QK_TASK_FILE, QueensKissEnv

    if not QK_TASK_FILE.is_file():
        pytest.skip("qk_task.json missing")
    env = QueensKissEnv(randomize=False, render_images=False, seed=0)
    try:
        assert env.robot.magnet is not None
        nom_f = env.robot.magnet.nominal_force_n
        nom_t = env.robot.magnet.nominal_hinge_tent_deg
        assert env.episode_params["magnet_force_n"] == pytest.approx(nom_f)
        assert env.episode_params["hinge_tent_deg"] == pytest.approx(nom_t)

        lo_f, hi_f = DEFAULT_QK_DR["magnet_force_n"]
        lo_t, hi_t = DEFAULT_QK_DR["hinge_tent_deg"]
        env.randomize = True
        f_samples, t_samples = [], []
        for _ in range(5):
            env.reset()
            f = env.episode_params["magnet_force_n"]
            t = env.episode_params["hinge_tent_deg"]
            assert lo_f <= f <= hi_f and env.robot.magnet.force_n == pytest.approx(f)
            assert lo_t <= t <= hi_t and env.robot.magnet.hinge_tent_deg == pytest.approx(t)
            f_samples.append(f)
            t_samples.append(t)
        assert len(set(f_samples)) > 1 and len(set(t_samples)) > 1

        env.randomize = False
        env.reset()
        assert env.episode_params["magnet_force_n"] == pytest.approx(nom_f)
        assert env.episode_params["hinge_tent_deg"] == pytest.approx(nom_t)
    finally:
        env.close()
