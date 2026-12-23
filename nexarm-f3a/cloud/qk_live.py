"""Read-only snapshots of the three-stage Queens Kiss inference server."""

import base64
import io
import math
import threading
import time
from itertools import count

from PIL import Image


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


class QKLiveMonitor:
    def __init__(self):
        self.snapshot = None
        self._pending = None
        self._changed = threading.Condition()
        self._revisions = count(1)
        self.session = time.time_ns()
        self.requests = count(1)

    def _publish(self, view):
        # Wake every viewer. A slow viewer always picks up the latest snapshot.
        with self._changed:
            self.snapshot = {
                **view,
                "revision": f"{self.session}:{next(self._revisions)}",
                "_updated": time.monotonic(),
            }
            self._changed.notify_all()

    def begin(self, episode, runner, frame):
        previous = self.snapshot
        new_episode = previous is None or previous["episode"] != episode
        # A regular camera frame and its policy output become visible together in finish().
        self._pending = {
            "measurement": None if new_episode else previous["measurement"],
            "_rgb": None if new_episode else previous["_rgb"],
            "action": None,
            "target": None,
            "seconds": None,
            "episode": episode,
            "stage": runner.stage,
            "step": runner.t,
            "split": runner.split,
            "horizon": runner.horizon,
            "track": runner.track if runner.track >= 0 else None,
            "max_bursts": runner.max_bursts,
            "grid_limit_px": runner.grid_max_px,
            "measured": [finite(v) for v in frame.state],
            "reason": runner.abort_reason,
            "busy": True,
            "_input": frame,
            "_request": next(self.requests),
        }

    def measurement_frame(self, rgb, pose, burst, index, total, grid, calibration_ok):
        view = self._pending
        if view is None:
            return
        measurement = {
            "id": f"{self.session}:m:{view['episode']}:{burst}:{index}",
            "burst": burst,
            "index": index,
            "total": total,
            "state": pose.state,
            "confidence": finite(pose.confidence),
            "presence": finite(pose.presence),
            "uv": [[finite(x), finite(y)] for x, y in pose.uv] if pose.detected else [],
            "visibility": [finite(v) for v in pose.visibility],
            "xyz_mm": [finite(v * 1000) for v in pose.grasp_xyz_m] if pose.grasp_xyz_m is not None else None,
            "angle_deg": finite(pose.angle_deg),
            "sigma_mm": finite(pose.position_uncertainty_mm),
            "sigma_deg": finite(pose.angle_uncertainty_deg),
            "surface": pose.surface,
            "valid": pose.valid,
            "reason": pose.rejection_reason,
            "grid_px": finite(grid),
            "calibration_ok": calibration_ok,
        }
        view.update(measurement=measurement, _rgb=rgb)
        self._publish(view)

    def finish(self, runner, commands, seconds, error):
        view = self._pending
        self._pending = None
        action = None
        if commands is not None and runner.t > view["step"]:
            if runner.stage == "model1":
                model, base, output = "model1", runner.m1.last_base_step, runner.m1.last_policy_action
                waypoint = None
            else:
                model, base, output = "model2", runner.last_base_step, runner.last_residual
                waypoint = runner.base.stage()
            action = {
                "model": model,
                "waypoint": waypoint,
                "base": None if base is None else base.tolist(),
                "output": output.tolist(),
            }
        self._publish({
            **view,
            "stage": runner.stage,
            "step": runner.t,
            "target": commands[-1] if commands else None,
            "action": action,
            "seconds": seconds,
            "reason": error or runner.abort_reason,
            "busy": False,
        })

    def read(self, camera, frame_id, after=""):
        with self._changed:
            if after:
                # A heartbeat lets the UI detect a stalled client even when no new plan arrives.
                self._changed.wait_for(
                    lambda: self.snapshot is not None and self.snapshot["revision"] != after, timeout=0.8
                )
            view = self.snapshot
        if view is None:
            return {"status": "waiting"}
        measurement, frame = view["measurement"], view["_input"]
        if camera == "auto":
            show_measurement = measurement and view["stage"] in {"measure", "park_back", "abort", "done"}
            camera = "measurement" if show_measurement else "scene"
        image = None
        if camera != "measurement" or measurement:
            identifier = (measurement["id"] if camera == "measurement"
                          else f"{self.session}:{camera}:{view['_request']}")
            image = {"id": identifier, "source": camera}
            if identifier != frame_id:
                if camera == "measurement":
                    buffer = io.BytesIO()
                    Image.fromarray(view["_rgb"]).save(buffer, format="JPEG", quality=88)
                    jpeg = base64.b64encode(buffer.getvalue()).decode("ascii")
                else:
                    jpeg = frame.image_scene if camera == "scene" else frame.image_wrist
                image["jpeg"] = jpeg
        return {
            **{key: value for key, value in view.items() if not key.startswith("_")},
            "status": "run",
            "age_s": time.monotonic() - view["_updated"],
            "image": image,
        }
