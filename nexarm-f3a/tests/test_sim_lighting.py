"""Unit tests for cloud/sim_lighting.py (A4 Lighting, Soft Shadows & Materials)."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
SCENE_XML = REPO_DIR.parent / "Schach" / "chess_scene.xml"
sys.path.insert(0, str(REPO_DIR / "cloud"))

from sim import MujocoRobot, resolve_scene_path  # noqa: E402
from sim_camera import load_config  # noqa: E402
from sim_lighting import apply_lighting  # noqa: E402
from sim_metrics import white_piece_tint_br  # noqa: E402


def test_haze_and_skybox_neutralized() -> None:
    spec = mujoco.MjSpec.from_file(str(resolve_scene_path(SCENE_XML)))
    cfg = load_config()
    apply_lighting(spec, cfg)

    assert np.allclose(spec.visual.rgba.haze, [0.0, 0.0, 0.0, 0.0])
    assert float(spec.visual.map.haze) == 0.0

    skyboxes = [t for t in spec.textures if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    assert skyboxes, "Expected skybox texture in chess_scene.xml"
    for tex in skyboxes:
        # Neutral/warm indoor skybox: blue channel must NOT exceed red channel
        assert tex.rgb1[2] <= tex.rgb1[0], f"Blue skybox rgb1 not neutralized: {list(tex.rgb1)}"
        assert tex.rgb2[2] <= tex.rgb2[0], f"Blue skybox rgb2 not neutralized: {list(tex.rgb2)}"


def test_soft_lights_and_shadow_quality() -> None:
    spec = mujoco.MjSpec.from_file(str(resolve_scene_path(SCENE_XML)))
    cfg = load_config()
    apply_lighting(spec, cfg)

    assert spec.visual.quality.shadowsize >= 2048
    assert spec.visual.quality.offsamples >= 4

    shadow_lights = [l for l in spec.lights if l.castshadow]
    assert len(shadow_lights) >= 1, "At least one shadow-casting lab light must be configured"
    for l in shadow_lights:
        assert l.bulbradius > 0.0, f"Light {l.name} must have bulbradius > 0"
        # Light ray should point downward (-z) and toward -y (from arm side across board)
        assert l.dir[2] < -0.4
        assert l.dir[1] < -0.3

    # Compiles cleanly into MjModel
    model = spec.compile()
    assert model.nlight == len(spec.lights)


def test_raw_render_white_piece_br_tint_clean() -> None:
    cfg = load_config()
    robot = MujocoRobot(SCENE_XML, video=None, fps=30, camera_config=cfg)
    robot.connect()
    try:
        scene_raw = robot.cameras["scene"].geometry(robot.render_source("scene"))
        wrist_raw = robot.cameras["wrist"].geometry(robot.render_source("wrist"))
    finally:
        robot.disconnect()

    br_scene = white_piece_tint_br([scene_raw])
    br_wrist = white_piece_tint_br([wrist_raw])
    assert br_scene <= 5.0, f"Blue cast detected in raw scene render: B-R p95 = {br_scene}"
    assert br_wrist <= 5.0, f"Blue cast detected in raw wrist render: B-R p95 = {br_wrist}"
