"""Run a fresh batch of simulated Queens Kiss episodes with a live camera and pose display."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from .pipeline_demo import simulate


class ViewerClosed(Exception):
    pass


class LiveView:
    def __init__(self):
        import tkinter as tk

        from PIL import Image, ImageTk

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.win = tk.Tk()
        self.win.title("Queens Kiss | MuJoCo live")
        self.win.configure(background="#141c27")
        self.title = tk.Label(
            self.win, background="#141c27", foreground="#e6ecf6", font=("Segoe UI", 13), padx=12, pady=10
        )
        self.title.pack(fill="x")
        self.view = tk.Label(self.win, background="#141c27", borderwidth=0)
        self.view.pack()
        self.closed = False
        self.paused = False
        self.win.protocol("WM_DELETE_WINDOW", self.stop)
        self.win.bind("<Escape>", self.stop)
        self.win.bind("<space>", self.toggle_pause)
        self.win.update()

    def stop(self, _event=None):
        self.closed = True
        self.win.quit()

    def toggle_pause(self, _event=None):
        self.paused = not self.paused

    def status(self, text):
        self.title.configure(text=text)
        self.win.update()

    def draw(self, rgb):
        if self.closed:
            raise ViewerClosed
        im = self.Image.fromarray(rgb)
        im.thumbnail((self.win.winfo_screenwidth() - 48, self.win.winfo_screenheight() - 124))
        self.view.photo = self.ImageTk.PhotoImage(im)
        self.view.configure(image=self.view.photo)
        self.win.update()
        # Keep the actual simulation time independent of presentation speed and UI interaction.
        while self.paused and not self.closed:
            self.win.after(30)
            self.win.update()
        if self.closed:
            raise ViewerClosed

    def finish(self, text):
        if not self.closed:
            self.status(text)
            self.win.mainloop()
        self.win.destroy()


def summary(rows):
    return {
        "trials": len(rows),
        "phase1": sum(r["phase1"] for r in rows),
        "released": sum(r["measured"] for r in rows),
        "lifted": sum(bool(r.get("lifted")) for r in rows),
        "success": sum(r["success"] for r in rows),
        "rejections": dict(Counter(r["abort"] for r in rows if r.get("abort"))),
    }


def run(a):
    torch.set_num_threads(4)
    if a.episodes < 1 or not 3 <= a.wait_steps <= 15 or not 0 <= a.retry_steps <= 30:
        raise ValueError("episodes must be positive, wait_steps 3..15 and retry_steps 0..30")
    a.out.mkdir(parents=True, exist_ok=False)
    view = None if a.headless else LiveView()
    rows = []
    start = perf_counter()
    try:
        with (a.out / "trials.jsonl").open("x", encoding="utf8") as stream:
            for trial in range(a.start, a.start + a.episodes):
                if view:
                    view.status(
                        f"Live in MuJoCo    Versuch {trial - a.start + 1}/{a.episodes}    "
                        f"{sum(row['success'] for row in rows)} erfolgreich    Leertaste pausiert"
                    )
                a.scenario = trial
                result, _ = simulate(a, view.draw if view else None)
                row = {"seed": a.seed, **result}
                rows.append(row)
                print(json.dumps(row), file=stream, flush=True)
                print(json.dumps({k: v for k, v in row.items() if k != "camera_trace"}), flush=True)
    except ViewerClosed:
        pass
    finally:
        report = dict(
            summary(rows),
            requested=a.episodes,
            seed=a.seed,
            wall_s=perf_counter() - start,
            model1=str(a.model1),
            model2=str(a.model2),
            weights=str(a.weights),
        )
        (a.out / "summary.json").write_text(json.dumps(report, indent=2))
        print(report, flush=True)
        if view:
            view.finish(
                f"{report['success']}/{report['trials']} erfolgreich    "
                f"{report['released']} Messungen freigegeben    Esc beendet"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--model1", required=True, type=Path)
    p.add_argument("--model2", required=True, type=Path)
    p.add_argument("--weights", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--wait-steps", type=int, default=12)
    p.add_argument("--retry-steps", type=int, default=0)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--headless", action="store_true")
    run(p.parse_args())
