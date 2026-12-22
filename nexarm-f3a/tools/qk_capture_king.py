"""Capture board-camera frames of the black King in many poses, ready for vision/annotate.py.

Only the scene camera is opened (no motors). A window shows the live picture and a suggested pose; the
operator places the King, takes the hand out of the picture and presses SPACE. Every capture is one PNG
plus one row in <out>/<session>/frames.jsonl in the format of vision.data.records (source "real", one
group per pose, every --val-every-th pose in the validation split). Label afterwards with

    python -m vision.annotate outputs/real_king/<session>

Keys: SPACE save, BACKSPACE delete the last capture of this session, ESC end.

    python tools/qk_capture_king.py --session king_notape_20261221
    python tools/qk_capture_king.py --session king_tape_20261221 --tape
    python tools/qk_capture_king.py --session king_standing_20261222 --standing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from vision.geometry import SceneCamera  # noqa: E402
from vision.inference import grid_residual  # noqa: E402

LOCATIONS = [
    "Mitte: direkt neben der Dame auf e5 (beruehrend)",
    "1 Feld von der Dame weg, Richtung Kiste",
    "1-2 Felder von der Dame weg, Richtung Rueckwand",
    "1-2 Felder von der Dame weg, Richtung Roboter",
    "am hinteren Brettrand (wie im Lauf qk3_park_02)",
]
TURNS = [
    "Krone zur Kiste",
    "45 Grad weiter gedreht",
    "Krone zur Rueckwand",
    "45 Grad weiter gedreht",
    "Krone zum Roboter",
    "45 Grad weiter gedreht",
    "Krone weg von der Rueckwand",
    "45 Grad weiter gedreht",
]
SQUARES = (
    "a1", "c1", "f1", "h1", "b2", "g2", "a3", "d3", "h3", "c4", "a5", "h5", "b6", "g6", "c7", "e7", "h7", "a8",
    "d8", "g8", "b1", "d1", "e1", "g1", "a2", "c2", "d2", "e2", "f2", "h2", "b3", "c3", "e3", "f3", "g3", "a4",
    "b4", "g4", "h4", "b5", "h6", "a6", "c6", "a7", "b7", "d7", "f7", "g7", "b8", "c8", "e8", "f8", "h8",
)
# 75 lying poses: 40 around the Queen on e5, then all over the board.
PLAN = [f"{loc}  |  {turn}" for loc in LOCATIONS for turn in TURNS] + [
    f"{SQUARES[k]}, Dame beliebig  |  {TURNS[k % len(TURNS)]}" for k in range(35)
]
# 75 upright poses: next to the Queen on e5 (as after a failed knock), all over the board, touching the Queen.
STANDING_PLAN = (
    [f"{square}, weisse Dame auf e5" for square in ("d5", "f5", "e4", "e6", "d4", "f4", "d6", "f6", "c5", "g5")]
    + [f"{square}, Dame beliebig" for square in SQUARES]
    + [f"beruehrt die Dame auf e5, {side} von ihr, Drehung {turn}" for side in (
        "Kistenseite", "Rueckwandseite", "Roboterseite", "gegenueber der Kiste") for turn in (1, 2, 3)]
)


def read_rows(index: Path) -> list[dict]:
    if not index.exists():
        return []
    return [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(index: Path, rows: list[dict]) -> None:
    index.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--session", required=True, help="folder / group prefix, e.g. king_notape_20261221")
    a.add_argument("--tape", action="store_true", help="the King's top is wrapped in white tape")
    a.add_argument("--standing", action="store_true", help="the King stands upright (own list of positions)")
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--out", type=Path, default=ROOT / "outputs/real_king")
    a.add_argument("--val-every", type=int, default=5, help="every n-th pose goes to the val split (default 5)")
    a.add_argument("--calibration", type=Path, default=ROOT / "vision/configs/scene_20261221_1825_empty.json")
    args = a.parse_args()
    import tkinter as tk

    from PIL import Image, ImageTk

    root = args.out / args.session
    root.mkdir(parents=True, exist_ok=True)
    index = root / "frames.jsonl"
    rows = read_rows(index)
    if any(r.get("tape") != args.tape for r in rows):
        raise SystemExit(f"{root} already holds captures with tape={not args.tape}: use another --session")
    king_state, plan = ("standing", STANDING_PLAN) if args.standing else ("lying", PLAN)
    if any(r.get("state") != king_state for r in rows):
        raise SystemExit(f"{root} already holds captures of another King state: use another --session")
    cam = SceneCamera(json.loads(args.calibration.read_text(encoding="utf-8"))["camera"])
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} does not open (close dashboard / live test / client first)")

    win = tk.Tk()
    win.title(f"King-Aufnahme {args.session} | LEERTASTE speichern, RUECKTASTE loeschen, ESC beenden")
    view = tk.Label(win)
    view.pack()
    plan_text = tk.Label(win, font=("Segoe UI", 16, "bold"), fg="#0b5394")
    plan_text.pack(pady=(6, 0))
    status = tk.Label(win, font=("Segoe UI", 12))
    status.pack(pady=(2, 8))
    state = {"frame": None, "rows": rows}

    def next_episode() -> int:
        return max((r["episode"] for r in state["rows"]), default=-1) + 1

    def refresh_text(message: str = "") -> None:
        n = len(state["rows"])
        hint = plan[n] if n < len(plan) else "frei: eine neue, andere Lage"
        tape = "MIT Klebeband" if args.tape else "OHNE Klebeband"
        plan_text.configure(text=f"Lage {n + 1}/{len(plan)} ({tape}):  {hint}")
        status.configure(text=message or f"Koenig {'hinstellen' if args.standing else 'hinlegen'}, Hand aus dem Bild, dann LEERTASTE")

    def tick() -> None:
        ok, bgr = cap.read()
        if ok and bgr is not None and bgr.shape == (480, 640, 3):
            state["frame"] = bgr
            pic = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((800, 600))
            view.photo = ImageTk.PhotoImage(pic)
            view.configure(image=view.photo)
        win.after(10, tick)

    def save(_event=None) -> None:
        bgr = state["frame"]
        if bgr is None:
            return
        k = next_episode()
        n = len(state["rows"])
        hint = plan[n] if n < len(plan) else "free"
        name = f"{args.session}_{k:03d}.png"
        if not cv2.imwrite(str(root / name), bgr):
            status.configure(text=f"FEHLER: {name} nicht gespeichert")
            return
        grid = float(grid_residual(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cam))
        split = "val" if k % args.val_every == args.val_every - 1 else "train"
        row = {"episode": k, "frame": 0, "timestamp": round(time.time(), 3), "group": f"{args.session}-{k}",
               "session": args.session, "split": split, "source": "real", "window_ok": True,
               "phase": "king_pose", "image": name, "tape": args.tape, "hint": hint, "grid_px": round(grid, 2),
               "state": king_state}  # default of the annotation tool's state buttons
        state["rows"].append(row)
        write_rows(index, state["rows"])
        warn = f"   ACHTUNG: Raster {grid:.1f} px - Kamera verschoben?" if grid > 3 else ""
        print(f"saved {name} ({split}, grid {grid:.2f} px): {hint}", flush=True)
        refresh_text(f"Gespeichert: {name} ({split}){warn}")

    def undo(_event=None) -> None:
        mine = [r for r in state["rows"] if r["session"] == args.session]
        if not mine:
            return
        last = mine[-1]
        state["rows"].remove(last)
        write_rows(index, state["rows"])
        (root / last["image"]).unlink(missing_ok=True)
        print(f"deleted {last['image']}", flush=True)
        refresh_text(f"Geloescht: {last['image']}")

    def close(_event=None) -> None:
        cap.release()
        win.destroy()

    win.bind("<space>", save)
    win.bind("<BackSpace>", undo)
    win.bind("<Escape>", close)
    win.protocol("WM_DELETE_WINDOW", close)
    refresh_text()
    tick()
    win.mainloop()
    n_train = sum(r["split"] == "train" for r in state["rows"])
    print(f"{len(state['rows'])} captures in {root} ({n_train} train, {len(state['rows']) - n_train} val)")
    print(f"label them: python -m vision.annotate {root}")


if __name__ == "__main__":
    main()
