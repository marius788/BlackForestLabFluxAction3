"""Put board and board camera back to the setup of a reference run (default: 2026-12-17).

Two steps, in this order:
  1. BOARD (wrist camera): with the arm in the start pose the wrist camera always looks from the same
     place, so any offset in its picture is the board having moved relative to the arm.
  2. CAMERA (board camera): then turn / tilt / roll the camera until its picture matches.

The window shows the live picture, the target outline (green), the current outline (red) and one
instruction at a time. The arm is not moved: it has to stand in the start pose (where it rests after a
real run). No other program may hold the cameras (a running inference server is fine).

Usage, from nexarm-f3a:
    plugin\\.venv\\Scripts\\python.exe tools\\align_setup.py
    plugin\\.venv\\Scripts\\python.exe tools\\align_setup.py --check-scene a.jpg --check-wrist b.jpg

The window starts with the board camera (step 2). Keys or buttons: 1 = board, 2 = camera, space = show the reference as a ghost, q = quit.
"""

from __future__ import annotations

import argparse
import collections
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REFERENCE = Path(__file__).with_name("reference_2026-12-17")
SIZE = (640, 480)
MATCH = 256  # the reference frames were recorded squashed to 256x256
GREEN, RED, WHITE = (60, 220, 60), (40, 40, 255), (255, 255, 255)
STEPS = {
    # outline: points on the board in the reference picture; shift / rotation / scale: what counts as matching
    "wrist": dict(title="Schritt 1: BRETT verschieben", outline=[(12, 345), (76, 6), (505, 6), (603, 335)],
                  shift=9.0, rotation=1.0, scale=0.02),
    "scene": dict(title="Schritt 2: KAMERA ausrichten", outline=[(135, 325), (315, 218), (488, 338), (320, 476)],
                  shift=7.0, rotation=1.0, scale=0.025),
}
CAMERA_CM, FOCAL_PX = 44, 389  # board camera: distance to the board, focal length at 640x480
MM_PER_PX = 0.45  # wrist picture around the middle of the board, start pose (36 mm squares, about 80 px)


class Matcher:
    def __init__(self, name: str, reference: np.ndarray):
        self.name = name
        self.reference = cv2.resize(reference, SIZE, interpolation=cv2.INTER_CUBIC)
        self.outline = np.float32(STEPS[name]["outline"])
        # The wrist gripper is fixed in its own picture and would always report "no offset".
        self.mask = None
        if name == "wrist":
            self.mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
            self.mask[: int(SIZE[1] * 0.64)] = 255
        if self.mask is not None:
            self.mask = cv2.resize(self.mask, (MATCH, MATCH), interpolation=cv2.INTER_NEAREST)
        self.sift = cv2.SIFT_create(2000, contrastThreshold=0.02)
        self.points, self.features = self._detect(self.reference)

    def _detect(self, bgr):
        # Matching happens at the size the reference was recorded in; at 640x480 the board camera's
        # sharp live picture does not match the stretched reference.
        small = cv2.resize(bgr, (MATCH, MATCH), interpolation=cv2.INTER_AREA)
        return self.sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), self.mask)

    def measure(self, bgr):
        """Where the reference outline sits in the live picture: dict(now, dx, dy, rotation, scale) or None."""
        points, features = self._detect(bgr)
        if features is None or len(points) < 8:
            return None
        pairs = cv2.BFMatcher().knnMatch(self.features, features, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.85 * p[1].distance]
        if len(good) < 12:
            return None
        ref = np.float32([self.points[m.queryIdx].pt for m in good])
        live = np.float32([points[m.trainIdx].pt for m in good])
        matrix, inliers = cv2.estimateAffine2D(ref, live, ransacReprojThreshold=2.5)  # full: 4:3 squashed to square
        if matrix is None or inliers.sum() < 12:
            return None
        stretch = np.float32(SIZE) / MATCH
        now = ((self.outline / stretch) @ matrix[:, :2].T + matrix[:, 2]) * stretch
        # Rotation and size in the 4:3 picture, not in the squashed one.
        shape, _ = cv2.estimateAffinePartial2D(self.outline, np.float32(now))
        if shape is None:
            return None
        rotation = float(np.degrees(np.arctan2(shape[1, 0], shape[0, 0])))
        scale = float(np.hypot(shape[0, 0], shape[1, 0]))
        if not 0.8 < scale < 1.25 or abs(rotation) > 30:
            return None  # a wrong match on the repeating squares
        dx, dy = (now - self.outline).mean(axis=0)
        return dict(now=now, dx=float(dx), dy=float(dy), rotation=rotation, scale=scale)


def instructions(name: str, m) -> tuple[bool, list[str]]:
    """What to do, most important first. Directions follow from how the picture reacts to a movement."""
    if m is None:
        return False, ["Kein Vergleich möglich", "Arm in Startpose? Brett frei sichtbar? Weit daneben?"]
    limit = STEPS[name]
    todo = []  # (how far beyond the limit, text)
    mm = lambda px: f"  (ca. {abs(px) * MM_PER_PX:.0f} mm)" if name == "wrist" else ""
    deg = lambda px: f"  (ca. {np.degrees(abs(px) / FOCAL_PX):.0f}°)"
    half = limit["shift"] * 0.6  # per axis, so both axes together stay within the limit
    if np.hypot(m["dx"], m["dy"]) > limit["shift"]:
        if abs(m["dx"]) > half:
            text = (f"BRETT nach {'LINKS' if m['dx'] > 0 else 'RECHTS'} schieben{mm(m['dx'])}" if name == "wrist"
                    else f"KAMERA nach {'RECHTS' if m['dx'] > 0 else 'LINKS'} drehen{deg(m['dx'])}")
            todo.append((abs(m["dx"]) / limit["shift"], text))
        if abs(m["dy"]) > half:
            text = (f"BRETT {'vom Roboter WEG schieben' if m['dy'] > 0 else 'ZUM Roboter ziehen'}{mm(m['dy'])}"
                    if name == "wrist" else f"KAMERA nach {'UNTEN' if m['dy'] > 0 else 'OBEN'} neigen{deg(m['dy'])}")
            todo.append((abs(m["dy"]) / limit["shift"], text))
    if abs(m["rotation"]) > limit["rotation"]:
        clockwise = m["rotation"] > 0  # the picture content is turned clockwise against the reference
        text = (f"BRETT {'GEGEN den' if clockwise else 'IM'} Uhrzeigersinn drehen (von oben)" if name == "wrist"
                else f"KAMERA {'IM' if clockwise else 'GEGEN den'} Uhrzeigersinn rollen (von hinten)")
        todo.append((abs(m["rotation"]) / limit["rotation"] * 0.8, f"{text}  {abs(m['rotation']):.0f}°"))
    if abs(m["scale"] - 1) > limit["scale"] and name == "scene":
        cm = max(1, round(abs(m['scale'] - 1) * CAMERA_CM))
        text = f"KAMERA ca. {cm} cm {'WEG vom Brett' if m['scale'] > 1 else 'NÄHER ans Brett'} schieben"
        todo.append((abs(m["scale"] - 1) / limit["scale"] * 0.5, text))
    if not todo:
        return True, ["PASST", "Fertig mit q" if name == "wrist" else "Jetzt festziehen, dann q"]
    return False, [text for _, text in sorted(todo, reverse=True)]


def draw(frame: np.ndarray, matcher: Matcher, m, ghost: bool) -> np.ndarray:
    picture = cv2.resize(frame, SIZE)
    if ghost:
        picture = cv2.addWeighted(picture, 0.5, matcher.reference, 0.5, 0)
    target = matcher.outline.astype(int)
    cv2.polylines(picture, [target], True, GREEN, 3, cv2.LINE_AA)
    if m is not None:
        now = m["now"].astype(int)
        cv2.polylines(picture, [now], True, RED, 2, cv2.LINE_AA)
        for a, b in zip(now, target):
            a, b = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
            cv2.circle(picture, b, 9, GREEN, 2, cv2.LINE_AA)
            cv2.circle(picture, a, 5, RED, -1, cv2.LINE_AA)
            if np.hypot(a[0] - b[0], a[1] - b[1]) > 8:
                cv2.arrowedLine(picture, a, b, WHITE, 2, cv2.LINE_AA, tipLength=0.3)
    return picture


class Measurement(threading.Thread):
    """Matching runs beside the display, so the picture stays fluid. Median of the last results."""

    def __init__(self, matchers, readers, state):
        super().__init__(daemon=True)
        self.matchers, self.readers, self.state = matchers, readers, state
        self.results = {name: collections.deque(maxlen=5) for name in matchers}
        self.running = True

    def run(self):
        while self.running:
            name = self.state["name"]
            frame = self.readers[name].latest()
            if frame is not None:
                self.results[name].append(self.matchers[name].measure(frame))
            time.sleep(0.02)

    def value(self, name):
        found = [r for r in list(self.results[name]) if r is not None]
        if len(found) < 2:
            return None
        return {key: np.median(np.stack([r[key] for r in found]), axis=0) for key in found[0]}


def run_live(matchers, indices) -> None:
    import tkinter as tk

    from PIL import Image, ImageTk

    from check_cameras import CameraReader

    readers = {name: CameraReader(index, *SIZE, 30) for name, index in indices.items()}
    for reader in readers.values():
        reader.start()
    root = tk.Tk()
    root.title("Aufbau ausrichten")
    state = {"name": "scene", "ghost": False, "history": collections.deque(maxlen=30)}

    def choose(name):
        state["name"] = name
        state["history"].clear()
        measurement.results[name].clear()

    bar = tk.Frame(root)
    bar.pack()
    for text, name in (("1  Brett", "wrist"), ("2  Kamera", "scene")):
        tk.Button(bar, text=text, font=("Segoe UI", 12), command=lambda n=name: choose(n)).pack(side="left", padx=6)
    tk.Button(bar, text="Geisterbild (Leertaste)", font=("Segoe UI", 12),
              command=lambda: state.update(ghost=not state["ghost"])).pack(side="left", padx=6)
    title = tk.Label(root, font=("Segoe UI", 12))
    title.pack()
    main_text = tk.Label(root, font=("Segoe UI", 20, "bold"))
    main_text.pack()
    sub_text = tk.Label(root, font=("Segoe UI", 12))
    sub_text.pack()
    picture = tk.Label(root)
    picture.pack()
    tk.Label(root, text="Grün = Ziel (Donnerstag)   Rot = jetzt   Die Pfeile zeigen, wohin Rot wandern muss",
             font=("Segoe UI", 10)).pack()

    measurement = Measurement(matchers, readers, state)
    measurement.start()
    for key, name in (("1", "wrist"), ("2", "scene")):
        root.bind(key, lambda _, n=name: choose(n))
    root.bind("<space>", lambda _: state.update(ghost=not state["ghost"]))
    root.bind("q", lambda _: root.destroy())

    def update():
        name = state["name"]
        frame = readers[name].latest()
        m = measurement.value(name)
        ok, lines = instructions(name, m)
        if frame is not None:
            shown = cv2.cvtColor(draw(frame, matchers[name], m, state["ghost"]), cv2.COLOR_BGR2RGB)
            picture.image = ImageTk.PhotoImage(Image.fromarray(shown))
            picture.config(image=picture.image)
        trend = ""
        if m is not None:
            off = float(np.hypot(m["dx"], m["dy"]))
            history = state["history"]
            history.append(off)
            if len(history) == history.maxlen and abs(off - history[0]) > 2:
                trend = "   besser" if off < history[0] else "   SCHLECHTER"
            trend = f"noch {off:.0f} px (Ziel unter {STEPS[name]['shift']:.0f}){trend}"
        title.config(text=STEPS[name]["title"])
        main_text.config(text=lines[0], fg="#0a7d28" if ok else "#b00020")
        sub_text.config(text="     ".join(filter(None, [("danach: " if not ok and m is not None else "")
                                                       + " / ".join(lines[1:]) if len(lines) > 1 else "", trend])))
        root.after(40, update)

    try:
        update()
        root.mainloop()
    finally:
        measurement.running = False
        measurement.join(timeout=2)
        for reader in readers.values():
            reader.running = False
        for reader in readers.values():
            reader.join(timeout=2)
            reader.cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="folder with scene.jpg and wrist.jpg")
    parser.add_argument("--scene-camera", type=int, default=0)
    parser.add_argument("--wrist-camera", type=int, default=2)
    parser.add_argument("--check-scene", type=Path, help="compare a saved image instead of opening cameras")
    parser.add_argument("--check-wrist", type=Path)
    args = parser.parse_args()

    matchers = {}
    for name in STEPS:
        image = cv2.imread(str(args.reference / f"{name}.jpg"))
        if image is None:
            parser.error(f"missing reference image {args.reference / (name + '.jpg')}")
        matchers[name] = Matcher(name, image)

    saved = {"wrist": args.check_wrist, "scene": args.check_scene}
    if any(saved.values()):
        for name, path in saved.items():
            if path is None:
                continue
            image = cv2.imread(str(path))
            if image is None:
                parser.error(f"cannot read {path}")
            print(f"{name}: " + " | ".join(instructions(name, matchers[name].measure(image))[1]))
        return
    run_live(matchers, {"wrist": args.wrist_camera, "scene": args.scene_camera})


if __name__ == "__main__":
    main()
