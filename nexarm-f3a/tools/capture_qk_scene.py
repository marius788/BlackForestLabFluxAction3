"""Guided Queens Kiss photos and short rolls. Opens only the fixed USB camera."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "qk_vision"
ROLL_SECONDS = 5
STEPS = (
    ("referenz", "Dame auf e5, Nebenfiguren wie im Versuch. Nur die Zielfigur fehlt."),
    ("lage_01", "Zielfigur quer auf ein helles Feld legen."),
    ("lage_02", "Quer auf ein dunkles Feld legen."),
    ("lage_03", "Längs auf ein helles Feld legen."),
    ("lage_04", "Längs auf ein dunkles Feld legen."),
    ("lage_05", "Schräg über eine Feldgrenze legen."),
    ("lage_06", "Andersherum schräg über eine Feldgrenze legen."),
    ("lage_07", "Nahe an die Dame legen, mit sichtbarem Abstand."),
    ("lage_08", "Zum hinteren Brettrand legen, ganz auf dem Brett."),
    ("lage_09", "Zum rechten Rand Richtung Kiste legen, ganz auf dem Brett."),
    ("lage_10", "An eine typische Stelle aus einem Fehlversuch legen."),
    ("stehend", "Zielfigur aufrecht auf ein freies Feld stellen."),
    ("rollen_01", "Erst Aufnahme starten, dann die Figur leicht anrollen und liegen lassen."),
    ("rollen_02", "Erst Aufnahme starten, dann in eine andere Richtung rollen lassen."),
    ("leer", "Optional für die Kalibrierung. Alle Figuren wegnehmen, Brett liegen lassen."),
)


def camera_settings(index: int | None) -> dict:
    config = yaml.safe_load((ROOT / "config/inference.yaml").read_text(encoding="utf-8"))
    camera = config["robot"]["cameras"]["scene"]
    if index is not None:
        camera["index_or_path"] = index
    return camera


def create_recording_folder(parent: Path, name: str) -> Path:
    """Keep retries distinct even if the Windows clock returns the same timestamp."""
    folder = parent / name
    retry = 0
    while True:
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            retry += 1
            folder = parent / f"{name}-{retry:04d}"


def new_session(camera: dict, output: Path = OUTPUT) -> Path:
    folder = create_recording_folder(output, datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    meta = {"scene": camera, "steps": STEPS, "started": datetime.now().astimezone().isoformat()}
    (folder / "session.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder


class Take:
    """Number retries separately. Each saved image has a monotonic timestamp in frames.jsonl."""

    def __init__(self, session: Path, step: int, target: str, marked: bool):
        name = STEPS[step][0]
        self.rolling = name.startswith("rollen_")
        self.path = create_recording_folder(session, f"{step + 1:02}_{name}_{datetime.now():%H%M%S_%f}")
        self.start = time.perf_counter()
        self.count = 0
        info = {"step": name, "target": target, "marked": marked}
        (self.path / "take.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")

    def save(self, frame: np.ndarray, now: float) -> bool:
        elapsed = max(0.0, now - self.start)
        extension = ".jpg" if self.rolling else ".png"
        options = [cv2.IMWRITE_JPEG_QUALITY, 95] if self.rolling else []
        ok, buf = cv2.imencode(extension, frame, options)
        if not ok:
            raise OSError("Bild konnte nicht kodiert werden.")
        name = f"{self.count:04}{extension}"
        (self.path / name).write_bytes(buf.tobytes())
        row = {"file": name, "t_s": round(elapsed, 6)}
        with (self.path / "frames.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.count += 1
        return not self.rolling or elapsed >= ROLL_SECONDS


def run(camera: dict) -> None:
    import tkinter as tk
    from tkinter import messagebox, ttk

    from PIL import Image, ImageTk

    index = camera["index_or_path"]
    width, height = camera["width"], camera["height"]
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Kamera {index} belegt oder nicht gefunden. Kameraprogramme schließen.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, camera["fps"])
        root = tk.Tk()
        root.title(f"Queens Kiss · Nur Kamera {index} · {width} × {height}")
        session = new_session(camera)
        print(f"Aufnahmen: {session}", flush=True)
        step = 0
        take: Take | None = None
        opened = time.perf_counter()
        last_image = None
        target = tk.StringVar(value="Schwarz")
        marked = tk.BooleanVar()
        header = ttk.Frame(root, padding=6)
        header.pack(fill="x")
        ttk.Label(header, text="Zielfigur").pack(side="left")
        for color in ("Schwarz", "Weiß", "Andere"):
            ttk.Radiobutton(header, text=color, value=color, variable=target).pack(side="left", padx=5)
        ttk.Checkbutton(header, text="Mit Farbringen", variable=marked).pack(side="right")
        preview = ttk.Label(root)
        preview.pack()
        prompt = ttk.Label(root, wraplength=width - 20, padding=6)
        prompt.pack()
        bar = ttk.Frame(root)
        bar.pack()
        status = ttk.Label(root, text="Erst freie Sicht prüfen. Leertaste startet die Aufnahme.", padding=5)
        status.pack()
        ttk.Label(root, text=f"outputs/qk_vision/{session.name}").pack(pady=(0, 6))

        def select(next_step: int) -> None:
            nonlocal step
            if take is not None:
                return
            step = max(0, min(next_step, len(STEPS)))
            done = step == len(STEPS)
            before.configure(state="disabled" if step == 0 else "normal")
            skip.configure(state="disabled" if done else "normal")
            if done:
                prompt.configure(text="Ende der Liste. Zurück für Wiederholungen oder mit Esc schließen.")
                shoot.configure(state="disabled")
                return
            key, instruction = STEPS[step]
            prompt.configure(text=f"{step + 1}/{len(STEPS)} · {instruction}")
            label = f"{ROLL_SECONDS} s aufnehmen" if key.startswith("rollen_") else "Foto aufnehmen"
            shoot.configure(text=label, state="normal")

        def start(event=None) -> str:
            nonlocal take
            if last_image is None or time.perf_counter() - last_image > 0.5:
                status.configure(text="Warte auf ein aktuelles Bild. Danach bitte erneut drücken.")
                return "break"
            if take is None and step < len(STEPS):
                try:
                    take = Take(session, step, target.get(), marked.get())
                except OSError as error:
                    messagebox.showerror("Speichern fehlgeschlagen", str(error))
                    return "break"
                for button in (before, shoot, skip):
                    button.configure(state="disabled")
                status.configure(text="Aufnahme läuft …")
            return "break"

        def update() -> None:
            nonlocal take, last_image
            try:
                ok, frame = cap.read()
                now = time.perf_counter()
                if not ok or frame is None:
                    if now - (last_image or opened) > 3:
                        raise RuntimeError("Kein Kamerabild seit 3 Sekunden. Kameraanschluss prüfen.")
                    root.after(30, update)
                    return
                if frame.shape[:2] != (height, width):
                    actual = f"{frame.shape[1]} × {frame.shape[0]}"
                    raise RuntimeError(f"Kamera liefert {actual} statt {width} × {height}.")
                last_image = now
                image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                preview.configure(image=image)
                preview.image = image
                if take is not None:
                    if take.save(frame, now):
                        status.configure(text=f"Gespeichert · {STEPS[step][0]} · {take.count} Bild(er)")
                        take = None
                        select(step + 1)
                    else:
                        remaining = ROLL_SECONDS - (now - take.start)
                        status.configure(text=f"Aufnahme läuft · noch {remaining:.1f} s")
            except (OSError, RuntimeError, cv2.error) as error:
                messagebox.showerror("Kameraaufnahme gestoppt", str(error))
                root.destroy()
                return
            root.after(1, update)

        before = ttk.Button(bar, text="Zurück", command=lambda: select(step - 1))
        shoot = ttk.Button(bar, command=start)
        skip = ttk.Button(bar, text="Überspringen", command=lambda: select(step + 1))
        for button in (before, shoot, skip):
            button.pack(side="left", padx=6)
        select(0)
        root.bind("<Escape>", lambda _: root.destroy())
        root.bind("<space>", start)
        root.after(1, update)
        root.mainloop()
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="DirectShow-Index statt scene aus config/inference.yaml")
    run(camera_settings(parser.parse_args().camera))
