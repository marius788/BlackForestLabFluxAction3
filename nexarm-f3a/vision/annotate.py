"""Local manual point editor. Every correction is an append-only revision."""

import argparse
import json
from pathlib import Path

from .data import records, rgb


def run(root, weights=None, split=None, active=False, first_per_episode=False):
    import tkinter as tk

    from PIL import Image, ImageTk

    if root.resolve().drive.upper() == "F:":
        raise ValueError("Annotate a local extraction only")
    if weights and split != "train":
        raise ValueError("Suggestions and active learning are restricted to training episodes")
    rows = [r for r in records([root], pending=True) if not split or r["split"] == split]
    if not rows:
        raise ValueError("empty selection")
    if first_per_episode:
        groups = {}
        for r in rows:
            groups.setdefault(r["group"], []).append(r)
        rows = [g[len(g) // 2] for g in groups.values()]
    if weights:
        from .models import Predictor

        net = Predictor(weights)
        if active:
            for r in rows:
                if "origin" not in r:
                    r["score"] = net(rgb(r)).confidence
            rows.sort(key=lambda r: r.get("score", 2))
    win = tk.Tk()
    win.title("Queens Kiss | Annotation")
    scale = min(2.0, (win.winfo_screenheight() - 190) / 480, (win.winfo_screenwidth() - 265) / 640)
    views = tk.Frame(win)
    views.pack()
    canvas = tk.Canvas(views, width=int(640 * scale), height=int(480 * scale), highlightthickness=0)
    canvas.pack(side="left")
    zoom = tk.Canvas(views, width=192, height=192, highlightthickness=0, background="#24292f")
    zoom.pack(side="left", padx=8)
    tk.Label(win, text="Rechtsklick für 4×-Lupe · Fußscheibe, Schaftmitte, Kronenkörper").pack()
    info = tk.StringVar()
    tk.Label(win, textvariable=info).pack()
    bar = tk.Frame(win)
    bar.pack()
    state = tk.StringVar()
    for value, text in zip(
        ("lying", "standing", "unknown", "absent"), ("Liegend", "Stehend", "Unklar", "Fehlt")
    ):
        tk.Radiobutton(bar, text=text, variable=state, value=value).pack(side="left")
    uncertain = tk.BooleanVar()
    tk.Checkbutton(bar, text="Unsicher", variable=uncertain).pack(side="left")
    visible = [tk.BooleanVar() for _ in range(3)]
    controls = tk.Frame(win)
    controls.pack()
    i = next((k for k, r in enumerate(rows) if "origin" not in r), 0)
    colors = ["#35c9ff", "#ffea3d", "#ff5778"]
    parts = ["Fuß", "Schaft", "Krone"]
    status = tk.StringVar()
    tk.Label(win, textvariable=status).pack()

    def draw():
        canvas.delete("point")
        for j, xy in enumerate(points):
            if xy is None:
                continue
            x, y = [(v + 0.5) * scale for v in xy]
            canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline=colors[j], width=2, tags="point")
            canvas.create_text(x, y - 14, text=str(j + 1), fill=colors[j], tags="point")
        info.set(
            f"{i + 1}/{len(rows)}  {rows[i]['image']}  {rows[i]['split']}  | Klick für {parts[current]}  | {origin}"
        )

    def load(index):
        nonlocal i, points, current, origin, im
        i = index % len(rows)
        r = rows[i]
        im = Image.fromarray(rgb(r))
        canvas.photo = ImageTk.PhotoImage(im.resize((int(640 * scale), int(480 * scale))))
        canvas.delete("all")
        canvas.create_image(0, 0, image=canvas.photo, anchor="nw")
        zoom.delete("all")
        points = list(r.get("uv") or [None] * 3)
        current, origin = 0, r.get("origin", "manual")
        state.set(r.get("state", "unknown"))
        uncertain.set(r.get("uncertain", False))
        for v, value in zip(visible, r.get("visible", [False] * 3)):
            v.set(value)
        status.set("1–3 Punkt wählen · Enter speichern · Pfeile blättern ohne Speichern")
        draw()

    def select(j):
        nonlocal current
        current = j
        draw()

    def mark(x, y):
        points[current] = [min(639, max(0, x)), min(479, max(0, y))]
        visible[current].set(True)
        select((current + 1) % 3)

    def magnify(e):
        nonlocal zoom_origin
        x = min(592, max(0, round(e.x / scale) - 24))
        y = min(432, max(0, round(e.y / scale) - 24))
        zoom_origin = x, y
        zoom.photo = ImageTk.PhotoImage(
            im.crop((x, y, x + 48, y + 48)).resize((192, 192), Image.Resampling.NEAREST)
        )
        zoom.delete("all")
        zoom.create_image(0, 0, image=zoom.photo, anchor="nw")

    def pick_zoom(e):
        if zoom.find_all():
            x, y = zoom_origin
            mark(x + e.x / 4 - 0.5, y + e.y / 4 - 0.5)

    def suggest():
        nonlocal points, origin
        result = net(rgb(rows[i]))
        points = [list(x) for x in result.uv]
        origin = "assisted"
        state.set(result.state)
        for v, val in zip(visible, result.visibility):
            v.set(val > 0.5)
        draw()

    def save():
        absent = state.get() == "absent"
        vis = [False] * 3 if absent else [v.get() for v in visible]
        if any(ok and p is None for ok, p in zip(vis, points)) or (
            not absent and not any(vis) and not uncertain.get()
        ):
            status.set("Sichtbare Punkte markieren oder als unsicher kennzeichnen.")
            return
        ann = {
            "image": rows[i]["image"],
            "state": state.get(),
            "uncertain": uncertain.get(),
            "uv": None if absent else [p or [0, 0] for p in points],
            "visible": vis,
            "origin": origin,
        }
        with (root / "annotations.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(ann), file=f)
        rows[i].update(ann)
        load(i + 1)

    points, current, origin = [], 0, ""
    im, zoom_origin = None, (0, 0)
    for j, name in enumerate(parts):
        tk.Button(controls, text=f"{j + 1} {name}", command=lambda k=j: select(k), bg=colors[j]).pack(
            side="left"
        )
        tk.Checkbutton(controls, text="sichtbar", variable=visible[j]).pack(side="left")
        win.bind(str(j + 1), lambda e, k=j: select(k))
    if weights:
        tk.Button(controls, text="Vorschlag", command=suggest).pack(side="left")
        win.bind("v", lambda e: suggest())
    tk.Button(controls, text="Speichern + weiter", command=save).pack(side="left")
    canvas.bind("<Button-1>", lambda e: mark(e.x / scale - 0.5, e.y / scale - 0.5))
    canvas.bind("<Button-3>", magnify)
    zoom.bind("<Button-1>", pick_zoom)
    win.bind("<Return>", lambda e: save())
    win.bind("<Right>", lambda e: load(i + 1))
    win.bind("<Left>", lambda e: load(i - 1))
    load(i)
    win.mainloop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--weights")
    p.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--active", action="store_true")
    p.add_argument("--first-per-episode", action="store_true")
    run(**vars(p.parse_args()))
