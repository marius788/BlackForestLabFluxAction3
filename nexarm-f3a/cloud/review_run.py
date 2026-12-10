"""Summarise a recorded client run and render it as a video. Runs on the laptop, needs no hardware.

    python cloud/review_run.py outputs/runs/20261210_161512_execute
    python cloud/review_run.py outputs/runs/<run> --no-video

Reads what cloud/client.py recorded (ticks.jsonl, plans.jsonl, ticks/*.jpg) and prints, per plan,
the latency and how many camera images were repeats of the previous tick (a camera that delivers
no new frame shows the model a frozen picture). The video puts scene and wrist side by side at
30 fps with the tick, plan and arm state; repeated images are marked FROZEN, and the ticks the model
saw for the next plan are marked MODEL INPUT. Pauses while waiting for the server are not in the
video, because nothing is recorded then.
"""

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np

JOINTS = ["pan", "lift", "elbow", "wr_flex", "wr_roll", "grip"]


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarise(ticks: list[dict], plans: list[dict]) -> str:
    lines = []
    by_plan = collections.defaultdict(list)
    for tick in ticks:
        by_plan[tick["plan"]].append(tick)
    lines.append(f"{len(ticks)} ticks, {sum(1 for p in plans if 'commands' in p)} plans")
    for camera in ("scene", "wrist"):
        repeats = sum(1 for t in ticks if t.get(f"{camera}_repeat"))
        lines.append(f"{camera}: {repeats} of {len(ticks)} images repeated ({100 * repeats / max(len(ticks), 1):.0f} %)")
    lines.append("")
    lines.append("plan  latency  ticks  scene frozen  wrist frozen  first command")
    for plan in plans:
        if "commands" not in plan:
            continue
        own = by_plan.get(plan["plan"], [])
        frozen = [sum(1 for t in own if t.get(f"{camera}_repeat")) for camera in ("scene", "wrist")]
        first = [round(v, 1) for v in plan["commands"][0]] if plan["commands"] else None
        lines.append(
            f"{plan['plan']:4d}  {plan['latency_s']:6.2f}s  {len(own):5d}  {frozen[0]:12d}  {frozen[1]:12d}  {first}"
        )
    for plan in plans:
        if "home" in plan:
            home = plan["home"]
            outcome = "dry-run, not moved" if not home.get("executed") else home.get("problem") or "reached"
            lines.append(
                f"home: {[round(v, 1) for v in home['from']]} -> {[round(v, 1) for v in home['to']]}, "
                f"{home['seconds']:.1f} s, {outcome}"
            )
        if "rejected" in plan:
            lines.append(f"plan {plan['plan']} rejected by {plan['rejected']}: {plan['problem']}")
        if "stopped" in plan:
            lines.append(f"stopped: {plan['stopped']}")
    return "\n".join(lines)


def label(image: np.ndarray, text: str, y: int, color=(255, 255, 255)) -> None:
    cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def render(run: Path, ticks: list[dict], plans: list[dict], out: Path, scale: int = 2) -> int:
    model_input = {tick for plan in plans for tick in plan.get("history_ticks", [])}
    writer = None
    written = 0
    for tick in ticks:
        tiles = []
        for camera in ("scene", "wrist"):
            image = cv2.imread(str(run / tick[camera]))
            if image is None:
                continue
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            label(image, camera, 20)
            if tick.get(f"{camera}_repeat"):
                label(image, "FROZEN (same image as previous tick)", 42, (0, 0, 255))
            tiles.append(image)
        if len(tiles) != 2:
            continue
        frame = np.hstack(tiles)
        state = ", ".join(f"{name} {value:.0f}" for name, value in zip(JOINTS, tick["state"]))
        label(frame, f"tick {tick['tick']}  plan {tick['plan']}", frame.shape[0] - 34)
        label(frame, state, frame.shape[0] - 12)
        if tick["tick"] in model_input:
            label(frame, "MODEL INPUT", 64, (0, 255, 255))
        if writer is None:
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
        written += 1
    if writer is not None:
        writer.release()
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("run", type=Path, help="run directory written by cloud/client.py")
    parser.add_argument("--no-video", action="store_true", help="only print the summary")
    parser.add_argument("--out", type=Path, help="video path (default <run>/review.mp4)")
    args = parser.parse_args()

    ticks = load_jsonl(args.run / "ticks.jsonl")
    plans = load_jsonl(args.run / "plans.jsonl")
    if not ticks:
        raise SystemExit(f"{args.run}: no ticks.jsonl - is this a run directory of cloud/client.py?")
    summary = summarise(ticks, plans)
    print(summary)
    (args.run / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    if not args.no_video:
        out = args.out or args.run / "review.mp4"
        frames = render(args.run, ticks, plans, out)
        print(f"\nVideo: {out} ({frames} frames, {frames / 30:.1f} s)")


if __name__ == "__main__":
    main()
