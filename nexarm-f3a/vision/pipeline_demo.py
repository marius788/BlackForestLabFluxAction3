"""Record the actual three-stage pipeline. No hardware interfaces are used."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np
import torch

from .dashboard import draw
from .handover import ACTOR_DIM, FramesProvider, MatchedBase, Phase2Env, load_policy
from .inference import NeuralPoseProvider
from .synthetic import Render

TITLE = ("Modell 1: Dame auf e5", "Brettkamera: Koenig messen", "Modell 2: Koenig zur Kiste")


def panel(frame, stage, status, estimate=None):
    """Side-by-side original and the evidence used by the current stage."""
    canvas = np.full((608, 1280, 3), (20, 28, 39), np.uint8)

    def text(label, xy, scale=0.6, color=(230, 236, 246)):
        cv2.putText(canvas, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text("QUEENS KISS   /   MuJoCo", (20, 32), 0.77)
    for i, title in enumerate(TITLE, 1):
        x = 14 + (i - 1) * 424
        cv2.rectangle(canvas, (x, 46), (x + 412, 81), (42, 111, 106) if i == stage else (38, 50, 64), -1)
        text(f"{i}  {title}", (x + 12, 69), 0.62)
    canvas[94:574, :640] = frame
    if estimate is not None:
        canvas[94:574, 640:] = estimate
    text(status, (22, 598))
    return canvas


class DisplayProvider(FramesProvider):
    def __init__(self, provider, frames):
        super().__init__(provider, frames)
        self.observations = []

    def measure(self, base):
        self.observations.clear()
        self.provider.gate.history.clear()
        self.provider.last = None
        if len(self.frames) != 4:
            base.abort_reason = "missing_frames"
            return None
        for t, frame in self.frames:
            start = perf_counter()
            pose = self.provider(frame, t, True)
            self.observations.append((t, frame, pose, (perf_counter() - start) * 1000))
        base.detected = pose.detected
        if not pose.valid:
            base.abort_reason = pose.rejection_reason
            return None
        return pose.measurement()


def simulate(args, save):
    from qk_env import FastFisheye84
    from qk_residual_env import QKResidualController
    from qk_vision_models import load_policy as load_model1

    policy1 = load_model1(args.model1, args.device)
    policy2 = load_policy(args.model2)
    meta = policy2.meta
    if policy2.obs_dim != ACTOR_DIM:
        raise ValueError("expected the 38-D phase-2 policy")
    env = Phase2Env(
        seed=args.seed,
        track_ids=meta["track_ids"],
        res_scale=meta["res_scale"],
        toss=meta["toss"],
        toss_speed_scale=meta["toss_speed_scale"],
        randomize=not args.nominal,
    )
    e = env.env
    base = env.base = MatchedBase(e, env.tracks, meta["track_ids"], toss=meta["toss"])
    base.SETTLE_MAX_STEPS = args.wait_steps
    base.capture = True
    base.frames = []
    base.provider = DisplayProvider(NeuralPoseProvider(args.weights), base.frames)
    policy_cam = FastFisheye84(e.robot.model, e.robot.camera_cfg)
    nominal_fovy = float(e.robot.model.camera("scene").fovy[0])
    base.render = Render(e.robot, args.seed)
    markers = [0, None, None]
    n = 0

    def record(stage, detail, frame=None, overlay=None):
        nonlocal n
        if markers[stage - 1] is None:
            markers[stage - 1] = n / 10
        if save is not None:
            save(panel(base.render.frame() if frame is None else frame, stage, detail, overlay))
        n += 1

    try:
        e.rng = np.random.default_rng([args.seed, args.scenario])
        prop = e.reset()
        base.reset()
        controller = QKResidualController(
            env.tracks, e.max_delta, e.low, e.high, policy1.meta.get("track_ids")
        )
        track = controller.reset(e.cmd, e.scale)
        if policy1.prop_dim not in (13, 19):
            raise ValueError("unexpected Model 1 observation layout")
        info = {}
        for _ in range(controller.split):
            e.robot.model.camera("scene").fovy[0] = nominal_fovy
            image = policy_cam.render_stacked(e.robot.data, gain=e._gain)
            model_prop = np.r_[prop, controller.base(e.t, e.cmd)] if policy1.prop_dim == 19 else prop
            action = policy1.act({"img": image, "prop": model_prop.astype(np.float32)}, args.device)
            command = controller.step(e.t, e.cmd, action) if policy1.prop_dim == 19 else action
            wrist = None
            if save is not None:
                wrist = np.full((480, 640, 3), (20, 28, 39), np.uint8)
                for i, (label, view) in enumerate((("Brettkamera", image[:3]), ("Handkamera", image[3:]))):
                    x = 88 + 272 * i
                    wrist[146:314, x : x + 168] = cv2.resize(
                        view.transpose(1, 2, 0), (168, 168), interpolation=cv2.INTER_NEAREST
                    )
                    cv2.putText(
                        wrist,
                        label,
                        (x, 342),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (230, 236, 246),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.putText(
                    wrist,
                    "Eingabe Modell 1 | jeweils 84 x 84",
                    (88, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (230, 236, 246),
                    1,
                    cv2.LINE_AA,
                )
            record(
                1,
                f"Modell 1  |  Track {track}  |  {e.t / 10:.1f} s  |  Rechts: beide Modelleingaben",
                overlay=wrist,
            )
            prop, _, done, info = e.step(command)
            if done or not info["physics_stable"]:
                break
        result = {
            "scenario": args.scenario,
            "track": track,
            "phase1": bool(info.get("physics_stable") and e.checker.phase1_done()),
            "measured": False,
            "success": False,
        }
        if not result["phase1"]:
            result["abort"] = "phase1_failed"
            record(1, "Stopp: Phase 1 hat die Uebergabebedingung nicht erreicht")
            return result, markers
        env.phase1_ok = True
        env.t0 = e.t
        env._prop = prop
        base.mode = "lift"
        base._settle_t = 0
        base._plan_lift()
        env._base_step = env._next_base_step()
        obs = env._obs()
        done = False
        # Lift with the same controller used in the matched comparison.
        while not done and base.mode == "lift":
            record(2, "Dame auf e5 | Arm hebt ab | Messfenster wird vorbereitet")
            obs, _, done, info = env.step(policy2.act(obs[:ACTOR_DIM]))
        last_overlay = None
        for t, frame, pose, ms in base.provider.observations:
            if save is not None:
                last_overlay = draw(
                    frame, "Multi48", pose, base.provider.provider.cam, ms, None, None, "MuJoCo"
                )
            record(
                2,
                f"Fuss blau  |  Schaft gelb  |  Krone rosa  |  Backenrichtung tuerkis  |  Bildzeit {t:.1f} s",
                frame,
                last_overlay,
            )
        result.update(measured=base.measured is not None, abort=base.abort_reason)
        if base.mode == "abort" or base.measured is None:
            for _ in range(15):
                record(2, "Stopp vor dem Griff | Messung ohne Freigabe", overlay=last_overlay)
            return result, markers
        while not done and base.mode != "abort":
            record(
                3,
                f"Modell 2  |  {base.stage()}  |  Rechts: letzte freigegebene Messung",
                overlay=last_overlay,
            )
            obs, _, done, info = env.step(policy2.act(obs[:ACTOR_DIM]))
        result.update(
            success=bool(info.get("success")),
            lifted=bool(info.get("king_lifted")),
            abort=base.abort_reason,
            error=base.error,
        )
        for _ in range(12):
            record(
                3,
                "Ergebnis: " + ("Koenig in der Kiste" if result["success"] else "Versuch ohne Kistentreffer"),
                overlay=last_overlay,
            )
        return result, markers
    finally:
        base.render.r.close()
        policy_cam.close()
        env.close()


def main(args):
    if not 3 <= args.wait_steps <= 15:
        raise ValueError("wait_steps must be 3..15")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    with av.open(str(args.out / "simulation.mp4"), "w") as video:
        stream = video.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 1280, 608, "yuv420p"

        def save(rgb):
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                video.mux(packet)

        result, markers = simulate(args, save)
        for packet in stream.encode():
            video.mux(packet)
    with (args.out / "result.json").open("x") as dest:
        json.dump(dict(result, chapter_seconds=markers), dest, indent=2)
    escaped_steps = ["Modell 1", "Brettkamera", "Modell 2"]
    buttons = "".join(
        f'<button type="button" onclick="const v=document.querySelector(\'video\');v.currentTime={t};v.play()">{name}</button>'
        for t, name in zip(markers, escaped_steps)
        if t is not None
    )
    labels = {
        "phase1_failed": "Modell 1 hat die Übergabebedingung verfehlt.",
        "moving": "Abbruch. Die Königspose war noch in Bewegung.",
        "settling": "Abbruch. Für die Freigabe fehlten stabile Bilder.",
        "low_confidence": "Abbruch. Die Erkennung war zu unsicher.",
    }
    reason = labels.get(result.get("abort"), "Messung oder Griffplanung abgelehnt.")
    outcome = (
        "König in der Kiste."
        if result["success"]
        else ("König angehoben, Kiste verfehlt." if result.get("lifted") else reason)
    )
    page = f"""<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Queens Kiss | Simulation</title><style>
body{{margin:0;background:#141c27;color:#e6ecf6;font:16px system-ui,sans-serif}}
main{{max-width:1280px;margin:32px auto;padding:0 20px}} h1{{font-size:clamp(24px,4vw,40px);margin-bottom:8px}}
video{{width:100%;border-radius:6px;background:#101722}} nav{{margin:14px 0;display:flex;gap:8px;flex-wrap:wrap}}
button{{font:inherit;color:inherit;background:#284e57;border:1px solid #4c8790;padding:9px 16px;border-radius:5px;cursor:pointer}}
button:focus-visible{{outline:2px solid #ffd45a}} p{{color:#b9c8d9}}
</style><main><h1>Queens Kiss in MuJoCo</h1><p>{outcome}</p>
<nav aria-label="Zur Phase springen">{buttons}</nav><video src="simulation.mp4" controls playsinline preload="metadata"></video></main></html>"""
    (args.out / "index.html").write_text(page, encoding="utf8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model1", type=Path, required=True)
    parser.add_argument("--model2", type=Path, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--scenario", type=int, default=0)
    parser.add_argument("--seed", type=int, default=21132)
    parser.add_argument("--wait-steps", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nominal", action="store_true")
    main(parser.parse_args())
