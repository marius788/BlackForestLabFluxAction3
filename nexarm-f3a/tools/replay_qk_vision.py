"""Replay saved scene images with frame-by-frame OpenCV detection. No camera or robot access."""

import argparse
import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from tools.qk_scene_probe import board_mask, candidates, load_gray, motion_window, update_history

HOME = Path(__file__).resolve().parents[1] / "outputs" / "qk_vision"
BG, INK, DIM = "#10181f", "#f4f7fc", "#b2bfce"
TEAL, GOLD = "#53f2cd", "#ffbe57"


def recordings(session):
    clips, photos = [], []
    for log in sorted(session.glob("*/frames.jsonl")):
        folder = log.parent
        frames = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
        if not frames:
            continue
        stamp = folder.name.split("_")[-2]
        stamp = f"{stamp[:2]}:{stamp[2:4]}:{stamp[4:]}"
        if "rollen_" in folder.name:
            clips.append((f"Clip {len(clips) + 1:02}    ·    {stamp}", folder, frames))
        else:
            photos.append((f"Foto {folder.name[:2]}    ·    {stamp}", folder, frames))
    return clips + photos


class Viewer:
    def __init__(self, root, session, start):
        self.root = root
        self.sources = recordings(session)
        refs = sorted(session.glob("*_referenz_*/0000.png"))
        if not refs or not self.sources:
            raise ValueError("Aufnahmen oder Referenzfoto fehlen.")
        if not 1 <= start <= len(self.sources):
            raise ValueError(f"Für --start eine Nummer von 1 bis {len(self.sources)} wählen.")
        self.ref = load_gray(refs[-1])
        empty = sorted(session.glob("*_leer_*/0000.png"))
        self.mask = board_mask(load_gray(empty[-1]) if empty else self.ref)
        self.timer = None
        self.playing = True
        self.history = []
        self.prev = None
        root.title("Queens Kiss · OpenCV Replay")
        root.configure(bg=BG)
        self.scale = min(
            2.25, (root.winfo_screenwidth() - 110) / 440, (root.winfo_screenheight() - 285) / 284
        )
        self.w, self.h = int(440 * self.scale), int(284 * self.scale)
        head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=14, pady=9)
        tk.Label(
            head, text="Queens Kiss   /   OpenCV Replay", bg=BG, fg=INK, font=("Segoe UI", 14, "bold")
        ).pack(side="left")
        self.choice = ttk.Combobox(head, values=[s[0] for s in self.sources], state="readonly", width=26)
        self.choice.pack(side="right")
        self.choice.bind("<<ComboboxSelected>>", lambda _: self.select(self.choice.current()))
        self.canvas = tk.Canvas(root, width=self.w, height=self.h, bg=BG, highlightthickness=0)
        self.canvas.pack(padx=14)
        self.canvas.bind("<Button-1>", lambda _: self.toggle())
        self.info = tk.Label(root, bg=BG, fg=TEAL, font=("Segoe UI", 11, "bold"), anchor="w")
        self.info.pack(fill="x", padx=14, pady=(6, 0))
        self.bar = ttk.Scale(root, from_=0, to=99)
        self.bar.pack(fill="x", padx=14)
        self.bar.bind("<ButtonRelease-1>", lambda _: self.seek(round(self.bar.get())))
        self.bar.bind("<ButtonPress-1>", lambda _: self.pause())
        controls = tk.Frame(root, bg=BG)
        controls.pack(fill="x", padx=14, pady=5)
        for title, func in [
            ("‹ Zurück", lambda: self.select(self.index - 1)),
            ("Pause", self.toggle),
            ("Weiter ›", lambda: self.select(self.index + 1)),
        ]:
            btn = ttk.Button(controls, text=title, command=func, width=10)
            btn.pack(side="left", padx=(0, 5))
            if title == "Pause":
                self.play = btn
        self.speed = ttk.Combobox(controls, state="readonly", values=["0.25×", "0.5×", "1×", "2×"], width=6)
        self.speed.current(2)
        self.speed.pack(side="left", padx=5)
        self.loop = tk.BooleanVar(value=False)
        tk.Checkbutton(
            controls,
            text="Clip wiederholen",
            variable=self.loop,
            bg=BG,
            fg=INK,
            activebackground=BG,
            activeforeground=INK,
            selectcolor=BG,
        ).pack(side="left")
        self.counter = tk.Label(controls, fg=INK, bg=BG, font=("Consolas", 10))
        self.counter.pack(side="right")
        tk.Label(
            root,
            text="Punkt = Schaftschätzung    ·    Linie = Bildachse    ·    Leertaste = Pause    "
            "·    ← / → = Einzelbild    ·    Esc = Ende",
            bg=BG,
            fg=DIM,
            font=("Segoe UI", 10),
        ).pack(pady=(0, 9))
        root.bind("<Escape>", lambda _: root.destroy())
        root.bind("<space>", lambda _: self.toggle())
        root.bind("<Left>", lambda _: self.seek(self.i - 1))
        root.bind("<Right>", lambda _: self.seek(self.i + 1))
        self.select(start - 1)
        root.lift()
        root.attributes("-topmost", True)
        root.after(1800, lambda: root.attributes("-topmost", False))

    def cancel(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def pause(self):
        self.cancel()
        self.playing = False
        self.play.configure(text="Abspielen")

    def toggle(self):
        if self.playing:
            self.pause()
        elif len(self.frames) > 1:
            self.playing = True
            self.play.configure(text="Pause")
            self.advance()

    def select(self, index):
        self.cancel()
        self.index = index % len(self.sources)
        self.choice.current(self.index)
        _, self.folder, self.frames = self.sources[self.index]
        self.playing = len(self.frames) > 1
        self.play.configure(
            text="Pause" if self.playing else "Foto", state="normal" if self.playing else "disabled"
        )
        self.bar.configure(to=max(1, len(self.frames) - 1))
        self.history.clear()
        self.prev = None
        self.show(0)

    def seek(self, i):
        self.pause()
        self.history.clear()
        self.prev = None
        self.show(max(0, min(i, len(self.frames) - 1)))

    def advance(self):
        self.timer = None
        if self.i + 1 < len(self.frames):
            self.show(self.i + 1)
        else:
            n = self.index if self.loop.get() else (self.index + 1) % len(self.sources)
            self.select(n if len(self.sources[n][2]) > 1 else 0)

    def show(self, i):
        started = time.perf_counter()
        self.i = i
        row = self.frames[i]
        t = row["t_s"]
        path = self.folder / Path(row["file"]).name
        bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hits = candidates(self.ref, gray, self.mask)
        frame = cv2.resize(bgr[196:480, 90:530], (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        color = GOLD
        status = "Kein Treffer" if not hits else f"{len(hits)} Konturen · mehrdeutig"
        hit = hits[0] if len(hits) == 1 else None
        update_history(self.history, t, hits, duplicate=np.array_equal(self.prev, gray))
        if hit and hit["near_edge"]:
            status = "Brettrand · Figur möglicherweise abgeschnitten"
        if hit and not hit["near_edge"] and hit["shaft_guess_px"] is not None:
            window = motion_window(self.history)
            status = "Einzelbild" if len(self.frames) == 1 else "Lage prüfen"
            if window and window["max_distance_px"] <= 4 and window["max_angle_change_deg"] <= 10:
                color, status = TEAL, "Kontur stabil"
            elif window:
                status = "Bewegung oder Messschwankung"
            x, y = hit["shaft_guess_px"]
            status += f"     ·     x {x:.0f}   y {y:.0f} px     ·     {hit['image_angle_deg']:+.0f}°"
        self.prev = gray
        for h in hits:
            self.overlay(h, color)
        self.info.configure(text=status, fg=color)
        self.counter.configure(text=f"{t:4.2f} s    {i + 1}/{len(self.frames)}")
        self.bar.set(i)
        if self.playing:
            delay = 1.2
            if i + 1 < len(self.frames):
                delay = (self.frames[i + 1]["t_s"] - t) / float(self.speed.get()[:-1])
            self.timer = self.root.after(
                max(1, round((delay - time.perf_counter() + started) * 1000)), self.advance
            )

    def overlay(self, hit, color):
        a = np.radians(hit["image_angle_deg"])
        axis = np.array([np.cos(a), np.sin(a)])
        center = np.array(hit["box_center_px"])
        length, width = hit["size_px"]
        u, v = axis * (length / 2 + 2), np.array([-axis[1], axis[0]]) * (width / 2 + 2)

        def xy(point):
            return (point - np.array([90, 196])) * self.scale

        corners = [xy(center + x * u + y * v) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]]
        for shade, weight in [(BG, 4), (color, 2)]:
            self.canvas.create_line(*np.ravel(corners), fill=shade, width=weight)
        if hit["shaft_guess_px"] is not None:
            p = np.array(hit["shaft_guess_px"])
            x, y = xy(p)
            self.canvas.create_line(*xy(p - u), *xy(p + u), fill="#ffffff", width=2, dash=(5, 3))
            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill=TEAL, outline=BG, width=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, nargs="?")
    parser.add_argument("--start", type=int, default=1)
    args = parser.parse_args()
    session = args.session or max(
        (f.parent.parent for f in HOME.glob("*/*_referenz_*/0000.png")), default=None
    )
    if session is None:
        parser.error("Keine Aufnahmesitzung mit Referenzfoto gefunden.")
    app = tk.Tk()
    try:
        viewer = Viewer(app, session, args.start)
    except (ValueError, OSError) as exc:
        app.destroy()
        parser.error(str(exc))
    app.mainloop()
