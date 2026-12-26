"""Generate independent V3 frames. Only this label path reads object transforms."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .geometry import LOCAL, PARTS, ROOT, SceneCamera, params

sys.path.insert(0, str(ROOT / "rl"))
import common  # noqa: F401  headless plugin and simulation paths
from qk_env import KING_BODY, QueensKissEnv
from qk_expert import QKScriptedExpert
from sim_camera import CameraModel
from sim_lighting import CameraLighting


class Render:
    def __init__(self, robot, seed=42):
        self.robot = robot
        m = robot.model
        p = robot.camera_cfg["scene"]
        self.cam = c = CameraModel(p, seed)
        self.view = CameraLighting(m, p.get("view_lighting", {}))
        m.cam_fovy[m.camera("scene").id] = c.src_fovy
        self.r = mj.Renderer(m, c.src_h, c.src_w)

    def update(self):
        model = self.robot.model
        model.cam_fovy[model.camera("scene").id] = self.cam.src_fovy
        self.r.update_scene(self.robot.data, camera="scene")
        self.view.apply(self.r.scene)

    def frame(self, *, rng=None):
        self.update()
        source = self.r.render()
        if rng is None:
            return self.cam(source)
        previous = self.cam.rng
        self.cam.rng = rng
        try:
            return self.cam(source)
        finally:
            self.cam.rng = previous

    def mask(self, ids):
        self.r.enable_segmentation_rendering()
        try:
            seg = self.r.render()
            binary = np.isin(seg[..., 0], ids) & (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM)
            buf = cv2.remap(binary.astype("uint8"), self.cam.map_x, self.cam.map_y, cv2.INTER_NEAREST)
            # Isolated ID artefacts along antialiased edges can inflate the box.
            _, labels, stats, _ = cv2.connectedComponentsWithStats(buf)
            keep = stats[:, cv2.CC_STAT_AREA] >= 4
            keep[0] = False
            return keep[labels]
        finally:
            self.r.disable_segmentation_rendering()

    def sample(self, rng, absent):
        self.update()
        m, scene = self.robot.model, self.r.scene
        ids = set(np.flatnonzero(m.geom_bodyid == m.body(KING_BODY).id))
        geoms = scene.geoms[: scene.ngeom]
        is_king = [g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid in ids for g in geoms]
        gain = rng.uniform(0.8, 1.2)
        for light in scene.lights[: scene.nlight]:
            light.diffuse[:] *= gain
            light.dir[:2] += rng.uniform(-0.09, 0.09, 2)
            light.castshadow = bool(rng.random() < 0.75)
        material_gain = rng.uniform(0.78, 1.25)
        for g, king in zip(geoms, is_king):
            if king:
                if absent:
                    g.pos[2] -= 5
                g.rgba[:3] *= material_gain
                g.specular = rng.uniform(0.06, 0.6)
            elif g.objtype == mj.mjtObj.mjOBJ_GEOM and m.geom_matid[g.objid] >= 0:
                mat = m.material(m.geom_matid[g.objid]).name
                if mat in ("chess_light", "chess_dark"):
                    g.rgba[:3] *= rng.uniform(0.93, 1.07)
        rgb = self.cam(self.r.render())
        visible = self.mask(list(ids))
        for g, king in zip(geoms, is_king):
            if not king:
                g.pos[2] -= 5
        full = self.mask(list(ids))
        # Thin foreground cable frequently seen across the real board.
        if rng.random() < 0.35:
            cable = np.zeros(visible.shape, np.uint8)
            cv2.line(
                cable,
                (int(rng.integers(190, 430)), 210),
                (int(rng.integers(60, 335)), 480),
                1,
                int(rng.integers(1, 5)),
            )
            rgb[cable > 0] = rng.integers(12, 53)
            visible[cable > 0] = False
        # Sensor noise and lens blur already come from CameraModel.
        rgb = np.clip(
            (rgb.astype(float) - 110) * rng.uniform(0.86, 1.15) + 110 + rng.uniform(-12, 12), 0, 255
        )
        rgb = np.clip(rgb * rng.uniform(0.93, 1.07, 3), 0, 255).astype("uint8")
        if rng.random() < 0.35:
            rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(0.4, 1.5))
        if rng.random() < 0.18:
            kernel = np.zeros((5, 5), np.float32)
            kernel[2] = 0.2
            rgb = cv2.filter2D(rgb, -1, kernel.T if rng.random() < 0.5 else kernel)
        return rgb, visible, full, gain


def place(env, rng, mode):
    env.reset()
    robot = env.robot
    m, d = robot.model, robot.data
    body = m.body(KING_BODY)
    j = body.jntadr[0]
    q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    theta = rng.uniform(-np.pi, np.pi)
    direction = np.array([np.cos(theta), np.sin(theta)])
    xy = rng.uniform([-0.09, -0.35], [0.10, -0.155])
    z = 0.022
    if mode == "table":
        x = rng.choice([-0.206, 0.22])
        xy, z = [x, rng.uniform(-0.35, -0.30 if x < 0 else -0.16)], 0
        direction = np.array([0.0, rng.choice([-1.0, 1.0])])
    elif mode == "edge":
        xy[0] = rng.choice([-0.122, 0.133])
        direction = np.array([0.0, 1.0])
    elif mode == "queen":
        xy = np.array([0.023, -0.274]) + 0.041 * np.array([0.8, -0.6])
        direction = np.array([0.6, 0.8])
    elif mode == "arm":
        track = QKScriptedExpert(env).tracks
        i = rng.integers(len(track))
        env._set_arm(track.command(i, track.release[i]))
        xy = np.array([-0.034, -0.266]) + rng.uniform(-0.02, 0.02, 2)
    if mode in ("standing", "topple"):
        d.qpos[q : q + 3] = [*xy, z + 0.0005]
        if mode == "topple":
            d.qvel[v + 3 : v + 5] = direction * rng.uniform(20, 35)
    else:
        d.qpos[q : q + 3] = [*(xy - direction * LOCAL[1]), z + 0.015]
        d.qpos[q + 3 : q + 7] = np.r_[1, -direction[1], direction[0], 0] / np.sqrt(2)
    mj.mj_forward(m, d)
    if any(c.dist < -0.0008 and body.id in m.geom_bodyid[c.geom] for c in d.contact):
        return False
    robot.step_physics(int((rng.uniform(0.08, 0.65) if mode == "topple" else 0.28) / m.opt.timestep))
    mj.mj_forward(m, d)
    if not env.physics_stable():
        return False
    h = d.geom(KING_BODY + "_body").xpos[2] - z
    if mode == "topple":
        return 0.006 < h < 0.05
    if mode == "standing":
        return abs(h - LOCAL[1]) < 0.002
    return 0.008 < h < 0.016


def label(env, expert, mask, full, absent):
    d = env.robot.data
    point, axis = expert._king()
    xyz = np.stack([d.geom(KING_BODY + "_" + k).xpos for k in PARTS])
    np.testing.assert_allclose(xyz[1], point, atol=1e-10)
    np.testing.assert_allclose((xyz - point) @ axis, LOCAL - LOCAL[1], atol=1e-8)
    camera = d.camera("scene")
    p = dict(params(), pos=camera.xpos.tolist(), xyaxes=camera.xmat.reshape(3, 3).T[:2].flatten().tolist())
    uv = SceneCamera(p).project(xyz)
    state = "standing" if axis[2] > 0.94 else "lying" if abs(axis[2]) < 0.25 else "unknown"
    y, x = np.nonzero(mask)
    bbox = [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)] if len(x) else None

    def seen(u, v):
        return bool(
            0 <= u < 640 and 0 <= v < 480 and mask[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3].mean() >= 0.5
        )

    return {
        "state": "absent" if absent else state,
        "camera": p,
        "bbox": bbox,
        "visible": [seen(*a) for a in np.rint(uv).astype(int)] if not absent else [False] * 3,
        "occlusion": None if absent else float(np.clip(1 - mask.sum() / max(1, full.sum()), 0, 1)),
        "uv": None if absent else uv.tolist(),
        "xyz": None if absent else xyz.tolist(),
        "axis": None if absent else axis.tolist(),
        "angle_deg": None if absent else float(np.degrees(np.arctan2(axis[1], axis[0])) % 180),
    }


def replay(env, expert, rng, track):
    """Physical queen strike via the recorded joint track. Stop before the scripted king pick."""
    env.reset(start_state=expert.tracks.tracks[track][0])
    expert.reset(track)
    release = expert.tracks.release[track] + expert.RELEASE_HOLD + 1
    for _ in range(release):
        _, _, done, info = env.step(expert.action(0.03))
        if done or not info["physics_stable"]:
            return False
    expert.mode = "lift"
    expert._plan_lift()
    wp = expert.plan[0]
    for _ in range(int(rng.integers(3, 18))):
        _, _, done, info = env.step(expert._step_to(wp.q, wp.grip, wp.speed))
        if done or not info["physics_stable"]:
            return False
    mj.mj_forward(env.robot.model, env.robot.data)
    return True


def generate(out, count, seed, start=0, calibration=None, handover=False):
    out.mkdir(parents=True, exist_ok=False)
    env = QueensKissEnv(render_images=False, seed=seed + start)
    expert = QKScriptedExpert(env)
    render = Render(env.robot, seed + start)
    camera = env.robot.model.camera("scene")
    pos0, quat0 = camera.pos.copy(), camera.quat.copy()
    if calibration:
        profile = json.loads(calibration.read_text())
        if not profile["accepted"]:
            raise ValueError("unverified calibration")
        calibrated = SceneCamera(profile["camera"])
        pos0 = calibrated.pos
        mj.mju_mat2Quat(quat0, calibrated.R.ravel())
    modes = [
        "placed",
        "standing",
        "absent",
        "table",
        "edge",
        "queen",
        "arm",
        "topple",
        "placed",
        "placed",
        "placed",
        "placed",
    ]
    try:
        with (out / "frames.jsonl").open("x", encoding="utf8") as f:
            for i in range(start, start + count):
                mode = modes[i % len(modes)]
                track = i % len(expert.tracks)
                rng = np.random.default_rng([seed, i])
                env.rng = rng
                render.cam.rng = rng
                camera.pos[:] = pos0 + rng.normal(0, 0.001, 3)
                camera.quat[:] = quat0
                mj.mju_quatIntegrate(camera.quat, rng.normal(0, 0.003, 3), 1.0)
                for _ in range(32):
                    ready = replay(env, expert, rng, track) if handover else place(env, rng, mode)
                    if ready:
                        break
                else:
                    raise RuntimeError(f"No plausible placement for {mode} at {i}")
                if handover:
                    mode = "handover"
                rgb, mask, full, gain = render.sample(rng, mode == "absent")
                row = label(env, expert, mask, full, mode == "absent")
                name = f"{i:07d}"
                row.update(
                    image=name + ".jpg",
                    mask=name + ".png",
                    mode=mode,
                    light=gain,
                    source="sim",
                    group=f"sim-{seed}-{i}",
                    split=("val" if i % 17 == 1 else "test" if i % 17 == 2 else "train"),
                )
                bgr = rgb[:, :, ::-1].copy()
                if handover:
                    episode = int(expert.tracks.episodes[track])
                    row.update(
                        track=track,
                        episode=episode,
                        group=f"replay-{episode}",
                        phase1_ok=bool(env.checker.phase1_done()),
                        frame=seed * 1000000 + i,
                        split="test" if episode >= 50 else "val" if episode % 5 == 0 else "train",
                    )
                if not cv2.imwrite(
                    str(out / row["image"]), bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(78, 99))]
                ):
                    raise OSError("RGB write failed")
                if not cv2.imwrite(str(out / row["mask"]), mask.astype("uint8") * 255):
                    raise OSError("mask write failed")
                if i - start < 16:
                    bgr[mask, 1] = 140
                    for xy, color in zip(row["uv"] or [], [(255, 80, 0), (0, 255, 255), (0, 0, 255)]):
                        cv2.drawMarker(bgr, tuple(np.rint(xy).astype(int)), color, cv2.MARKER_CROSS, 9)
                    cv2.imwrite(str(out / (name + "_check.jpg")), bgr)
                print(json.dumps(row), file=f, flush=True)
    finally:
        render.r.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--handover", action="store_true")
    p.add_argument("--seed", type=int, default=47)
    a = p.parse_args()
    generate(a.out, a.count, a.seed, a.start, a.calibration, a.handover)
