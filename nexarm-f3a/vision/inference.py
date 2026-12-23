"""Image-only perception and time gate. No simulator dependency."""

from collections import deque
from dataclasses import dataclass, replace
from typing import Literal

import cv2
import numpy as np

from .geometry import BOARD, GRID, HEIGHT, LOCAL, SceneCamera, angle_error, params, support
from .models import Detection, Predictor


@dataclass(frozen=True)
class KingPoseEstimate:
    detected: bool
    state: Literal["absent", "standing", "lying", "unknown"]
    uv: tuple[tuple[float, float], ...]
    visibility: tuple[float, ...]
    confidence: float
    presence: float
    grasp_xyz_m: tuple[float, float, float] | None = None
    axis_xy: tuple[float, float] | None = None
    angle_deg: float | None = None
    position_uncertainty_mm: float | None = None
    angle_uncertainty_deg: float | None = None
    surface: str | None = None
    stable: bool = False
    valid: bool = False
    rejection_reason: str | None = None

    @property
    def lying(self):
        return self.state == "lying"

    def measurement(self):
        if not (self.valid and self.stable and self.lying and self.grasp_xyz_m and self.axis_xy):
            raise ValueError(self.rejection_reason or "invalid")
        point = np.asarray(self.grasp_xyz_m)
        axis = np.r_[self.axis_xy, 0.0]
        if not np.isfinite(point).all() or not np.isclose(np.linalg.norm(axis), 1.0):
            raise ValueError("invalid geometry")
        return point, axis


def geometry(det, cam):
    result = KingPoseEstimate(
        det.state != "absent", det.state, det.uv, det.visibility, det.confidence, det.presence
    )
    if det.state != "lying":
        return replace(result, rejection_reason=det.state)
    uv = np.asarray(det.uv)
    if (
        uv.shape != (3, 2)
        or not np.isfinite(uv).all()
        or np.any(uv < 0)
        or np.any(uv >= [640, 480])
        or not np.isfinite([*det.visibility, *det.sigma_px, det.confidence]).all()
    ):
        return replace(result, rejection_reason="invalid_pixels")
    name, xyz = support(cam, uv)
    if name is None:
        # A King lying across the rim fits neither support cleanly. Go by its middle instead of giving up:
        # on the 324 mm board it rests on the board surface, further out on the table (up to ~2 cm error).
        board = cam.backproject(uv, BOARD["surface_z"] + HEIGHT)
        on_board = np.max(abs(board[1, :2] - BOARD["center_xy"])) < 0.162
        name, xyz = ("board", board) if on_board else ("table", cam.backproject(uv, HEIGHT))
        if not np.isfinite(xyz).all():
            return replace(result, rejection_reason="ambiguous_support")
    diff = xyz[2, :2] - xyz[0, :2]
    length = np.linalg.norm(diff)
    if length < 0.001:
        return replace(result, rejection_reason="degenerate")
    axis = diff / length
    theta = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180)
    # Numerical local pixel-to-world Jacobian, propagated to centre and direction.
    derivatives = np.stack(
        [cam.backproject(uv + delta, xyz[:, 2])[:, :2] - xyz[:, :2] for delta in np.eye(2)], 2
    )
    cov = derivatives @ derivatives.transpose(0, 2, 1) * np.square(det.sigma_px)[:, None, None]
    normal = np.array([-axis[1], axis[0]])
    pos = float(np.sqrt(np.trace(cov[1]) * 1e6 + 1.5**2))
    ang = float(np.degrees(np.sqrt(normal @ (cov[0] + cov[2]) @ normal) / length))
    middle = xyz[0, :2] + diff * (LOCAL[1] - LOCAL[0]) / (LOCAL[2] - LOCAL[0])
    reason = None
    if det.confidence < 0.35:
        reason = "low_confidence"
    elif min(det.visibility) < 0.4:
        reason = "occluded"
    elif abs(length - (LOCAL[2] - LOCAL[0])) > 0.013 or np.linalg.norm(middle - xyz[1, :2]) > 0.008:
        reason = "shape"
    elif pos > 18 or ang > 30:  # dark King far on the rim: up to 16 mm and 29 deg
        reason = "uncertain"
    elif np.linalg.norm(xyz[1, :2]) > 0.47:
        reason = "out_of_reach"
    return replace(
        result,
        grasp_xyz_m=tuple(xyz[1].tolist()),
        axis_xy=tuple(axis.tolist()),
        angle_deg=theta,
        position_uncertainty_mm=pos,
        angle_uncertainty_deg=ang,
        surface=name,
        rejection_reason=reason,
    )


class Stability:
    def __init__(self):
        self.history = deque()

    def update(self, p, t, calibration_ok=True, duplicate=False):
        q = self.history
        if p.rejection_reason or not calibration_ok or duplicate or not np.isfinite(t):
            q.clear()
            return replace(
                p,
                stable=False,
                valid=False,
                rejection_reason=p.rejection_reason
                or ("calibration" if not calibration_ok else "duplicate_or_timestamp"),
            )
        if q and (not 0 < t - q[-1][0] <= 0.16 or q[-1][1].surface != p.surface):
            q.clear()
        q.append((t, p))
        while t - q[0][0] > 0.45:
            q.popleft()
        if len(q) < 4 or t - q[0][0] < 0.29999:
            return replace(p, rejection_reason="settling")
        pts = np.array([r.grasp_xyz_m for _, r in q])
        if (
            np.linalg.norm(pts[:, None] - pts, axis=2).max() > 0.003
            or max(angle_error(a.angle_deg, b.angle_deg) for _, a in q for _, b in q) > 7
        ):
            return replace(p, rejection_reason="moving")
        return replace(p, stable=True, valid=True)


class ImageProvider:
    def __init__(self, cam=None):
        self.cam = cam or SceneCamera(params())
        self.gate = Stability()
        self.last = None

    def __call__(self, rgb, t, calibration_ok):
        if rgb.shape != (480, 640, 3):
            raise ValueError("expected 640x480 RGB")
        return self.check_prediction(self.predict(rgb), rgb, t, calibration_ok)

    def check_prediction(self, pose, rgb, t, calibration_ok):
        """Apply the time gate in capture order, even when predictions were computed ahead."""
        duplicate = self.last is not None and np.array_equal(rgb, self.last)
        self.last = rgb.copy()
        return self.gate.update(pose, t, calibration_ok, duplicate)


class NeuralPoseProvider(ImageProvider):
    def __init__(self, weights, cam=None):
        super().__init__(cam)
        self.net = Predictor(weights)

    def predict(self, rgb):
        return geometry(self.net(rgb), self.cam)


class OpenCVPoseProvider(ImageProvider):
    """Existing contour/shaft detector. Endpoints are geometric proxies, not semantic estimates."""

    def __init__(self, reference, cam=None):
        from tools.qk_king_measure import board_polygon_mask
        from tools.qk_scene_probe import candidates

        super().__init__(cam)
        self.candidates = candidates
        self.ref = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
        self.mask = board_polygon_mask(self.ref.shape, self.cam, BOARD)

    def predict(self, rgb):
        hits = self.candidates(self.ref, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.mask)
        if len(hits) != 1 or hits[0]["shaft_guess_px"] is None:
            return KingPoseEstimate(
                bool(hits),
                "unknown" if hits else "absent",
                (),
                (),
                0.0,
                float(bool(hits)),
                rejection_reason="ambiguous" if hits else "absent",
            )
        h = hits[0]
        length, width = h["size_px"]
        a = np.radians(h["image_angle_deg"])
        point = np.array(h["shaft_guess_px"])
        vec = np.array([np.cos(a), np.sin(a)]) * length / 0.07566
        uv = point + (LOCAL - LOCAL[1])[:, None] * vec
        state = "lying" if length / max(width, 1.0) > 1.65 else "unknown"
        p = geometry(
            Detection(state, tuple(map(tuple, uv.tolist())), (1.0,) * 3, 0.7, (3.0,) * 3, 1.0), self.cam
        )
        return replace(p, rejection_reason="edge") if h["near_edge"] else p


class RawOpenCV(OpenCVPoseProvider):
    """qk_king_measure's largest contour and 13 mm plane. Offline scoring only."""

    def predict(self, rgb):
        hits = self.candidates(self.ref, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.mask)
        if not hits:
            return KingPoseEstimate(False, "absent", (), (), 0.0, 0.0, rejection_reason="absent")
        h = max(hits, key=lambda x: np.prod(x["size_px"]))
        if h["shaft_guess_px"] is None:
            return KingPoseEstimate(True, "unknown", (), (), 0.0, 1.0, rejection_reason="no_shaft")
        a = np.radians(h["image_angle_deg"])
        u = np.asarray(h["shaft_guess_px"])
        d = np.array([np.cos(a), np.sin(a)]) * 12
        uv = np.stack([u - d, u, u + d])
        w = self.cam.backproject(uv, BOARD["surface_z"] + 0.013)
        v = w[2, :2] - w[0, :2]
        v /= np.linalg.norm(v)
        return KingPoseEstimate(
            True,
            "unknown",
            tuple(map(tuple, uv.tolist())),
            (0.0, 1.0, 0.0),
            0.0,
            1.0,
            tuple(w[1].tolist()),
            tuple(v.tolist()),
            float(np.degrees(np.arctan2(v[1], v[0])) % 180),
            rejection_reason="offline_only",
        )


def grid_residual(rgb, cam):
    """Independent strong corners close to expected grid. Never count missing corners as zero error."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, 700, 0.014, 6, blockSize=5)
    if corners is None:
        return float("inf")
    found = cv2.cornerSubPix(gray, corners, (4, 4), (-1, -1), (3, 20, 0.02))[:, 0]
    distance = np.linalg.norm(cam.project(GRID)[:, None] - found, axis=2).min(1)
    return float(np.median(distance))
