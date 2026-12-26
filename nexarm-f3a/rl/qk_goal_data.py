"""Measure the Queens Kiss demos on other squares: grasp, push and placement per episode.

Input (never changed): outputs/datasets/jonathan_alternative_board_positions/raw_recordings, seven LeRobot v3
sessions of 2026-12-24 (30 fps, 6 joints, scene + wrist camera). Output: rl/qk_goal_demos.json with

* cameras:  pose of the board camera per session, fitted on the visible inner board corners;
* episodes: squares, times, pinch points and success of every episode. Units: mm, degrees, seconds.

The squares and the outcome in SESSIONS were read off the videos (squares drawn into the first and last frame,
push and release frames), the numbers come from the recorded joints through the V3 kinematics. The task text of
the data says "white pawn"; the gripped piece is the white Queen.

Points are pinch positions of the gripper, height above the board surface. "off" is relative to the centre of
the square (x, y of the V3 world: -y points away from the arm). The push is given along the line from the pan
axis through the King ("radial", + = away from the arm), sideways ("lateral") and in height.

    uv run --offline --no-sync --project plugin --with mujoco python rl/qk_goal_data.py            # write the JSON
    uv run --offline --no-sync --project plugin --with mujoco python rl/qk_goal_data.py --sheet x.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common
import cv2
import numpy as np

RAW = common.REPO / "outputs/datasets/jonathan_alternative_board_positions/raw_recordings"
DEMOS_FILE = common.RL_DIR / "qk_goal_demos.json"
FPS = 30
PAN_XY = np.array([-6.0, 0.0])      # pan axis of the arm, mm (sim_v3/measurements.toml)
GRIP_TO_FOOT = 50.0                 # mm from the pinch point down to the Queen's foot when she is gripped

BY_HAND = "pictures only, pieces moved by hand"
# use: tune = repeated pairs (track parameters are fitted on these), test = single runs (never used for fitting)
SESSIONS: dict[str, dict] = {
    "182036": {"use": "none", "pairs": {}, "excluded": {0: BY_HAND}},
    "182348": {"use": "tune", "pairs": dict.fromkeys((0, 2, 3, 4, 5, 6, 7, 8, 9, 10), "c5e5"), "excluded": {1: BY_HAND},
               "notes": {10: "Queen gripped twice"}},
    "184024": {"use": "tune", "pairs": dict.fromkeys((0, 1, *range(3, 12)), "d4e5"), "excluded": {2: BY_HAND},
               "notes": {11: "gripper dragged the Queen towards e6 after the release: placement not usable"}},
    "184919": {"use": "tune", "pairs": dict.fromkeys((0, 1, *range(3, 13)), "d5f5"), "excluded": {2: BY_HAND}},
    "185717": {"use": "tune", "pairs": {0: "c5f5"}, "excluded": {}},
    "190821": {"use": "tune", "pairs": dict.fromkeys(range(12), "c5f5"), "excluded": {},
               "notes": {11: "arm moved the whole board after the release; Queen measured before that",
                         **dict.fromkeys(range(3, 11), "white king on g1 lies on its side")}},
    "191539": {"use": "test", "pairs": dict(enumerate(
        ("b8e5", "c3c5", "c5a5", "a4c6", "c6c4", "c4a1", "d6f4", "b4d4", "d4f6", "c6c4", "c2c4", "d3e4", "d6b4",
         "d7c6", "d4c5"), start=1)),
        "excluded": {0: "roles swapped: the arm grips the black King on b8 and knocks the Queen on e5 over",
                     16: BY_HAND},
        "notes": {5: "Queen gripped twice"}},
}
NOT_PLACED = {("184024", 11)}                       # Queen ends more than half a square off
QUEEN_FRAME = {("190821", 11): 45}                  # measure the Queen this many frames after the release


# ------------------------------------------------------------------------------------------ recordings
class Session:
    """Joint data and random access to the videos (AV1, a key frame every 2 frames) of one recording session."""

    def __init__(self, name: str, root: Path = RAW):
        import pandas as pd

        self.dir = next(root.glob(f"*_{name}"))
        files = sorted(self.dir.glob("meta/episodes/*/*.parquet"))
        self.meta = pd.concat([pd.read_parquet(f) for f in files]).set_index("episode_index").sort_index()
        self.data = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"])
                               for f in sorted(self.dir.glob("data/*/*.parquet"))])
        self._video: dict = {}

    def joints(self, episode: int) -> tuple[np.ndarray, np.ndarray]:
        g = self.data[self.data.episode_index == episode].sort_values("frame_index")
        return np.stack(g["observation.state"]).astype(float), np.stack(g["action"]).astype(float)

    def frames(self, episode: int, index, camera: str = "scene") -> list[np.ndarray]:
        """RGB frames (480, 640, 3); index counts from the start of the episode, negative from its end."""
        import av

        if camera not in self._video:
            self._video[camera] = av.open(str(self.dir / f"videos/observation.images.{camera}/chunk-000/file-000.mp4"))
        box = self._video[camera]
        stream, n = box.streams.video[0], int(self.meta.loc[episode, "length"])
        start = float(self.meta.loc[episode, f"videos/observation.images.{camera}/from_timestamp"])
        out = []
        for i in index:
            t = start + float(np.clip(i if i >= 0 else n + i, 0, n - 1)) / FPS
            box.seek(int(max(0.0, t - 0.04) / stream.time_base), stream=stream, backward=True)
            out.append(next(f for f in box.decode(stream) if float(f.pts * stream.time_base) >= t - 1 / 90)
                       .to_ndarray(format="rgb24"))
        return out


# ------------------------------------------------------------------------------------------ camera pose
def _saddles(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0)
    s = cv2.Sobel(g, cv2.CV_32F, 1, 1) ** 2 - cv2.Sobel(g, cv2.CV_32F, 2, 0) * cv2.Sobel(g, cv2.CV_32F, 0, 2)
    y, x = np.nonzero((s == cv2.dilate(s, np.ones((9, 9)))) & (s > 0.10 * np.percentile(s, 99.8)))
    points = np.c_[x, y].astype(np.float32)[:, None]
    return cv2.cornerSubPix(gray, points.copy(), (4, 4), (-1, -1), (3, 30, 0.01))[:, 0]


def fit_camera(images: list[np.ndarray], start: dict) -> tuple[dict, dict]:
    """Camera pose from all inner board corners that are visible in the images (pieces may hide some)."""
    from vision.geometry import BOARD, GRID, SceneCamera

    first, points, x = SceneCamera(start), [_saddles(im) for im in images], np.zeros(6)

    def profile(x):
        rot = first.R @ cv2.Rodrigues(x[:3])[0]
        return {**start, "pos": (first.pos + x[3:]).tolist(), "xyaxes": np.r_[rot[:, 0], rot[:, 1]].tolist()}

    def match(x, tol):
        uv = SceneCamera(profile(x)).project(GRID)
        out = []
        for p in points:
            d = np.linalg.norm(uv[:, None] - p[None], axis=2)
            i = np.flatnonzero(d.min(1) < tol)
            out.append((i, p[d.argmin(1)[i]]))
        return out

    for tol in (28, 18, 12, 8, 5, 3.5, 3, 3):
        pairs = match(x, tol)

        def residual(x, pairs=pairs):
            uv = SceneCamera(profile(x)).project(GRID)
            return np.concatenate([(uv[i] - q).ravel() for i, q in pairs])

        for _ in range(6):
            r = residual(x)
            jac = np.stack([(residual(x + 1e-4 * e) - r) / 1e-4 for e in np.eye(6)], 1)
            w = 1 / np.sqrt(1 + (r / 1.5) ** 2)
            step = np.linalg.lstsq(jac * w[:, None], r * w, rcond=None)[0]
            x = x - step
            if np.abs(step).max() < 1e-6:
                break
    camera = profile(x)
    cam, pairs = SceneCamera(camera), match(x, 3)
    mm = np.concatenate([1000 * np.linalg.norm(cam.backproject(q, BOARD["surface_z"]) - GRID[i], axis=1)
                         for i, q in pairs])
    corners = len(set(np.concatenate([i for i, _ in pairs]).tolist()))
    return camera, {"corners": corners, "error_mm_median": round(float(np.median(mm)), 2),
                    "error_mm_p95": round(float(np.percentile(mm, 95)), 2)}


def session_camera(session: Session, episodes: list[int]) -> dict:
    """Start from the best single image with a full 7x7 grid, then refine on the first image of every episode."""
    from vision.geometry import calibrate

    images = [session.frames(e, [0])[0] for e in episodes]
    full = []
    for im in images[:6]:
        try:
            full.append(calibrate(im))
        except ValueError:          # a piece hides a corner
            continue
    if full:
        start = min(full, key=lambda r: r["holdout_mm"][1])["camera"]
    else:
        start = json.loads((common.REPO / "vision/configs/scene_20261224_live2.json").read_text("utf-8"))["camera"]
    camera, quality = fit_camera(images, start)
    return {"camera": camera, **quality}


# ------------------------------------------------------------------------------------------ Queen in the image
def queen_offset(rgb: np.ndarray, cam, centre: np.ndarray) -> tuple[np.ndarray, float]:
    """Foot of the white Queen relative to the square centre (mm, about +-3) and the edge score.

    The board plane at the height of the foot rim is rectified, then a bright disc is matched on the side that
    faces the camera (the Queen's own body hides the other side).
    """
    half, px = 40, 4
    n = 2 * half * px + 1
    axis = half - np.arange(n) / px
    gx, gy = np.meshgrid(centre[0] + axis, centre[1] + axis)
    uv = cam.project(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 25.0)] / 1000).astype(np.float32).reshape(n, n, 2)
    flat = cv2.remap(rgb, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    to_cam = cam.pos[:2] * 1000 - centre
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.c_[np.cos(a), np.sin(a)]
    ring = ring[ring @ (to_cam / np.linalg.norm(to_cam)) > -0.2]
    dy, dx = np.mgrid[-20:20.01:0.5, -20:20.01:0.5].reshape(2, -1)

    def value(radius):
        u = ((half - dx[:, None] - radius * ring[:, 0]) * px).astype(np.float32)
        v = ((half - dy[:, None] - radius * ring[:, 1]) * px).astype(np.float32)
        return cv2.remap(gray, u, v, cv2.INTER_LINEAR)

    best = (-np.inf, 0)
    for radius in (12.5, 13.5, 14.5):
        inside, outside = value(radius - 1.5), value(radius + 1.5)
        score = (np.clip(inside - outside, -10, 60) + 0.15 * (inside - 200)).mean(1) - 0.2 * np.hypot(dx, dy)
        k = int(np.argmax(score))
        best = max(best, (float(score[k]), k))
    return np.array([dx[best[1]], dy[best[1]]]), best[0]


# ------------------------------------------------------------------------------------------ motion
class Kinematics:
    """Pinch point, jaw axis and gripper up axis of the V3 arm for recorded joint angles."""

    def __init__(self):
        import mujoco
        from qk_env import QueensKissEnv

        self.mj, self.env = mujoco, QueensKissEnv(randomize=False, render_images=False, seed=0)
        self.data = mujoco.MjData(self.env.robot.model)
        self.data.qpos[:] = self.env.robot.data.qpos
        self.board = self.env.board

    def square(self, name: str) -> np.ndarray:
        from sim import square_to_world_xyz

        return np.array(square_to_world_xyz(name, self.board)[:2]) * 1000

    def __call__(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> pinch (mm, z above the board), jaw axis, up axis for every row of joints."""
        e, d, rows = self.env, self.data, []
        for q in np.atleast_2d(joints):
            d.qpos[e._arm_qadr] = e.robot.to_sim([*q[:5].tolist(), 0.0])[:5]
            self.mj.mj_kinematics(e.robot.model, d)
            rot = d.xmat[e._link6].reshape(3, 3)
            rows.append(np.r_[d.site_xpos[e._pinch], rot[:, 0], rot[:, 1]])
        rows = np.array(rows)
        return rows[:, :3] * 1000 - [0, 0, self.board["surface_z"] * 1000], rows[:, 3:6], rows[:, 6:9]


def radial(point: np.ndarray) -> np.ndarray:
    """Unit vector from the pan axis to a point on the board."""
    v = np.asarray(point, dtype=float) - PAN_XY
    return v / np.linalg.norm(v)


def find_events(pinch: np.ndarray, state: np.ndarray, action: np.ndarray, queen: np.ndarray, king: np.ndarray) -> dict:
    """Frames of grasp, push and release.

    Holding the Queen the jaws stall near 88 while the command stays higher. The release is often only a partial
    opening, so it is found as the first drop below the holding level, not by a fixed gripper value.
    """
    grip, command, n = state[:, 5], action[:, 5], len(state)
    holding = (grip > 60) & (grip < 94) & (command > grip + 3)
    edges = np.flatnonzero(np.diff(np.r_[0, holding.astype(int), 0]))
    hold = next((a for a, b in zip(edges[::2], edges[1::2])
                 if b - a >= FPS and np.linalg.norm(pinch[a, :2] - queen) < 25 and pinch[a, 2] < 80), None)
    if hold is None:
        raise ValueError("no grasp on the Queen's square")
    level = float(np.median(grip[hold + 5:hold + 30]))
    release = next(i for i in range(hold + 10, n) if grip[i] <= level - 5)
    close = hold
    while close > 0 and grip[close - 1] < grip[close] - 0.5:
        close -= 1
    out = np.gradient(pinch[:, :2], axis=0) @ radial(king) * FPS               # outward speed, mm/s
    near = [i for i in range(hold, release) if np.linalg.norm(pinch[i, :2] - king) < 40 and pinch[i, 2] > 70]
    fastest = max(near, key=lambda i: out[i])
    a = b = fastest
    while a > hold and out[a - 1] > 40:
        a -= 1
    while b < release and out[b + 1] > 40:
        b += 1
    along = (pinch[:, :2] - king) @ radial(king)
    cross = min(range(a, b + 1), key=lambda i: abs(along[i]))
    return {"close": close, "hold": hold, "push_start": a, "push_cross": cross, "push_end": b, "release": release,
            "speed": float(out[a:b + 1].max()), "level": level}


def pose_of(i: int, pinch, jaw, up, state, centre) -> dict:
    lean = float(np.degrees(np.arctan2(up[i, :2] @ radial(pinch[i, :2]), up[i, 2])))
    turn = (np.degrees(np.arctan2(jaw[i, 1], jaw[i, 0])) + 90) % 180 - 90
    return {"off_mm": np.round(pinch[i, :2] - centre, 1).tolist(), "height_mm": round(float(pinch[i, 2]), 1),
            "lean_deg": round(lean, 1),            # gripper axis against the vertical, + = tips towards the arm
            "jaw_deg": round(float(turn), 1),      # jaw opening direction against world x
            "joints": np.round(state[i], 2).tolist()}


def motion(state: np.ndarray, action: np.ndarray, pair: str, kin: Kinematics) -> tuple[dict, dict]:
    """Times, grasp, push and placement of one run from the joints alone (30 Hz), also used for simulated runs."""
    pinch, jaw, up = kin(state)
    queen, king = kin.square(pair[:2]), kin.square(pair[2:])
    ev = find_events(pinch, state, action, queen, king)
    ray = radial(king)
    side = np.array([-ray[1], ray[0]])

    def at(i):
        rel = pinch[i, :2] - king
        return np.round([rel @ ray, rel @ side, pinch[i, 2]], 1).tolist()

    sec = {k: round(ev[k] / FPS, 2) for k in ("close", "hold", "push_start", "push_cross", "push_end", "release")}
    move = pinch[ev["push_end"], :2] - pinch[ev["push_start"], :2]
    return {
        "seconds": round(len(state) / FPS, 2), "times_s": sec,
        "grasp": pose_of(ev["close"], pinch, jaw, up, state, queen),
        "carry_max_height_mm": round(float(pinch[ev["hold"]:ev["push_start"] + 1, 2].max()), 1),
        "push": {"start": at(ev["push_start"]), "cross": at(ev["push_cross"]), "end": at(ev["push_end"]),
                 "direction_deg": round(float(np.degrees(np.arctan2(move[1], move[0]))), 1),
                 "speed_mm_s": round(ev["speed"]),
                 "joints_start": np.round(state[ev["push_start"]], 2).tolist(),
                 "joints_end": np.round(state[ev["push_end"]], 2).tolist()},
        "place": pose_of(ev["release"], pinch, jaw, up, state, king),
    }, ev


def measure(session: str, ep: int, pair: str, rec: Session, kin: Kinematics, cam) -> dict:
    numbers, ev = motion(*rec.joints(ep), pair, kin)
    last = ev["release"] + QUEEN_FRAME[(session, ep)] if (session, ep) in QUEEN_FRAME else -1
    first_im, last_im = rec.frames(ep, [0, last])
    start = queen_offset(first_im, cam, kin.square(pair[:2]))
    end = queen_offset(last_im, cam, kin.square(pair[2:]))
    placed = (session, ep) not in NOT_PLACED
    return {
        "queen": pair[:2], "king": pair[2:], "use": SESSIONS[session]["use"],
        "king_falls": True, "queen_on_square": placed, "king_in_box": True, "success": placed,
        "note": SESSIONS[session].get("notes", {}).get(ep, ""), **numbers,
        "queen_image_mm": {"start": start[0].tolist(), "end": end[0].tolist()},
    }


def build(sheet: Path | None = None) -> dict:
    from vision.geometry import SceneCamera

    kin, cameras, episodes, tiles = Kinematics(), {}, {}, []
    for name, info in SESSIONS.items():
        rec = Session(name)
        for ep, why in info["excluded"].items():
            episodes[f"{name}/{ep}"] = {"use": "none", "note": why}
        if not info["pairs"]:
            continue
        cameras[name] = session_camera(rec, sorted(info["pairs"]))
        cam = SceneCamera(cameras[name]["camera"])
        for ep, pair in info["pairs"].items():
            row = episodes[f"{name}/{ep}"] = measure(name, ep, pair, rec, kin, cam)
            if sheet is not None:
                last = (round(row["times_s"]["release"] * FPS) + QUEEN_FRAME[(name, ep)]) if (name, ep) in QUEEN_FRAME else -1
                pics = rec.frames(ep, [0, last])
                tiles.append(np.hstack([_tile(im, cam, kin.square(sq), row["queen_image_mm"][k], f"{name}/{ep} {sq}")
                                        for im, sq, k in zip(pics, (pair[:2], pair[2:]), ("start", "end"))]))
        print(f"{name}: {len(info['pairs'])} episodes, camera error {cameras[name]['error_mm_median']} mm", flush=True)
    if sheet is not None:
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])[:, :, ::-1])
    order = sorted(episodes, key=lambda k: (k.split("/")[0], int(k.split("/")[1])))
    return {"source": RAW.parent.name, "units": "mm, degrees, seconds; heights above the board surface",
            "cameras": cameras, "episodes": {k: episodes[k] for k in order}}


def _tile(rgb, cam, centre, offset, text, half=34, size=150) -> np.ndarray:
    uv = cam.project(np.r_[centre, 22.0][None] / 1000)[0]
    a = np.linspace(0, 2 * np.pi, 40)
    ring = np.c_[centre[0] + offset[0] + 13.5 * np.cos(a), centre[1] + offset[1] + 13.5 * np.sin(a), np.full(40, 25.0)]
    im = rgb.copy()
    cv2.polylines(im, [np.round(cam.project(ring / 1000)).astype(int)], True, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.drawMarker(im, tuple(np.round(uv).astype(int).tolist()), (255, 0, 0), cv2.MARKER_CROSS, 8, 1)
    im = cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT)
    u, v = np.round(uv).astype(int) + half
    im = cv2.resize(im[v - half:v + half, u - half:u + half], (size, size), interpolation=cv2.INTER_CUBIC)
    cv2.putText(im, text, (3, 11), 0, 0.36, (255, 0, 255), 1, cv2.LINE_AA)
    return im


def one_line_each(result: dict) -> str:
    """JSON with one line per camera and per episode, so that changes stay readable in git."""
    parts = [f' "{k}": {json.dumps(v)}' if not isinstance(v, dict) else
             f' "{k}": {{\n' + ",\n".join(f'  "{n}": {json.dumps(x)}' for n, x in v.items()) + "\n }"
             for k, v in result.items()]
    return "{\n" + ",\n".join(parts) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEMOS_FILE)
    parser.add_argument("--sheet", type=Path, help="also draw the measured Queen positions into one picture")
    args = parser.parse_args()
    result = build(args.sheet)
    args.out.write_text(one_line_each(result), encoding="utf-8", newline="\n")
    good = [e for e in result["episodes"].values() if e.get("success")]
    print(f"{len(result['episodes'])} episodes, {len(good)} complete, "
          f"{sum(e['use'] == 'tune' for e in good)} to tune and {sum(e['use'] == 'test' for e in good)} to test -> {args.out}")


if __name__ == "__main__":
    main()
