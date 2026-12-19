import cv2
import numpy as np

from vision.geometry import BOARD, GRID, SceneCamera, angle_error, params, support


def test_lens():
    camera = SceneCamera(params())
    uv = camera.project(GRID)
    np.testing.assert_allclose(camera.backproject(uv, BOARD["surface_z"]), GRID, atol=1e-9)
    assert angle_error(179, 1) == 2
    assert angle_error(-1, 179) == 0
    from cloud.sim_camera import CameraModel

    isp = CameraModel(params())
    # Independent check against inverse remap used by the production renderer.
    x, y = np.rint(uv).astype(int).T
    pts = (camera.backproject(np.c_[x, y], 0.022) - camera.pos) @ camera.R
    pin = pts[:, :2] / (-pts[:, 2:]) * [isp.f_pin, -isp.f_pin]
    pin += [isp.src_w / 2 - 0.5, isp.src_h / 2 - 0.5]
    np.testing.assert_allclose(np.c_[isp.map_x[y, x], isp.map_y[y, x]], pin, atol=0.002)


def test_surfaces():
    from vision.geometry import HEIGHT

    cam = SceneCamera(params())
    for x, name, z in ((0.06, "board", 0.022), (0.215, "table", 0)):
        xyz = np.c_[np.full(3, x), [-0.22, -0.242, -0.275], HEIGHT + z]
        actual, pts = support(cam, cam.project(xyz))
        assert actual == name
        np.testing.assert_allclose(pts, xyz, atol=1e-9)


def test_rendered_projection(tmp_path):
    import json

    from vision.synthetic import generate

    generate(tmp_path / "samples", 4, 47)
    rows = [json.loads(x) for x in (tmp_path / "samples/frames.jsonl").read_text().splitlines()]
    for i, row in enumerate(rows):
        mask = cv2.imread(str(tmp_path / "samples" / row["mask"]), 0)
        if i == 2:
            assert not mask.any() and row["uv"] is None
            continue
        uv = SceneCamera(row["camera"]).project(row["xyz"])
        np.testing.assert_allclose(uv, row["uv"])
        x, y = np.rint(uv[1]).astype(int)
        assert mask[y, x] and row["visible"][1]
        if i in [0, 3]:
            h = row["xyz"][1][2] - (0.022 if i == 0 else 0.0)
            assert abs(h - 0.0117) < 0.001
