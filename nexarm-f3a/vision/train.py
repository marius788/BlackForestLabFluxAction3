"""One GPU per independent experiment. Resume always forks into a fresh directory."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import Frames, fingerprint, records
from .models import KingNet, decode, loss


def train(a):
    if not np.isfinite(a.real_weight) or a.real_weight <= 0:
        raise ValueError("real_weight must be positive and finite")
    rows = [r for r in records(a.data, allow_pseudo=a.allow_pseudo) if r["split"] in ("train", "val")]
    train_set = Frames([r for r in rows if r["split"] == "train"], not a.no_aug)
    val = Frames([r for r in rows if r["split"] == "val" and (not a.real_val or r["source"] == "real")])
    if not len(train_set) or not len(val):
        raise ValueError("need labelled train AND validation groups")
    a.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = dict(
        vars(a),
        dataset=fingerprint(rows),
        device=str(device),
        torch=str(torch.__version__),
        n_train=len(train_set),
        n_val=len(val),
    )
    (a.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    print(config, flush=True)
    net = KingNet(a.arch, pretrained=not (a.resume or a.init or a.from_scratch)).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad), lr=a.lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs, eta_min=a.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, patience = 0, float("inf"), 0
    if a.resume or a.init:
        ck = torch.load(a.resume or a.init, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model"])
        if a.resume:
            for k in (
                "arch",
                "dataset",
                "seed",
                "epochs",
                "batch",
                "lr",
                "workers",
                "no_aug",
                "real_val",
                "no_amp",
            ):
                if ck["config"][k] != config[k]:
                    raise ValueError(f"resume mismatch: {k}")
            if ck["config"].get("real_weight", 1.0) != a.real_weight:
                raise ValueError("resume mismatch: real_weight")
            if ck["config"].get("allow_pseudo", False) != a.allow_pseudo:
                raise ValueError("resume mismatch: allow_pseudo")
            start, best, patience = ck["epoch"] + 1, ck["best"], ck["patience"]
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            if start >= a.epochs:
                raise ValueError("schedule complete, use --init to fine-tune")
        del ck
    for epoch in range(start, a.epochs):
        torch.manual_seed(a.seed + epoch)
        log = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        for phase, ds in (("train", train_set), ("val", val)):
            training = phase == "train"
            net.train(training)
            total, count, errors, correct = 0.0, 0, [], 0
            sampler = None
            if training and a.real_weight != 1.0:
                weights = [a.real_weight if r["source"] == "real" else 1.0 for r in ds.rows]
                sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
            loader = DataLoader(
                ds,
                batch_size=a.batch,
                shuffle=training and sampler is None,
                sampler=sampler,
                num_workers=a.workers,
                pin_memory=amp,
            )
            for batch in loader:
                x, s, uv, v = [t.to(device, non_blocking=True) for t in batch]
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=amp):
                    output = net(x)
                    value = loss(output, s, uv, v)
                if not torch.isfinite(value):
                    raise FloatingPointError(phase)
                if training:
                    scaler.scale(value).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    pred = decode(output)
                    xy = torch.tensor([r.uv for r in pred], device=device)
                    errors.extend((xy - uv).norm(dim=2)[v].tolist())
                    correct += int((output[1].argmax(1) == s).sum())
                    if not count:
                        canvas = (
                            (x[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype("uint8").copy()
                        )
                        for pt, guess, ok in zip(uv[0].tolist(), pred[0].uv, v[0].tolist()):
                            if ok:
                                cv2.circle(canvas, tuple(np.rint(pt).astype(int)), 6, (0, 255, 0), 1)
                            cv2.drawMarker(
                                canvas, tuple(np.rint(guess).astype(int)), (50, 50, 255), markerSize=9
                            )
                        cv2.imwrite(str(a.out / f"val-{epoch:03}.jpg"), canvas)
                total += value.item() * len(x)
                count += len(x)
            log[phase] = total / count
        log.update(median_px=float(np.median(errors)) if errors else None, accuracy=correct / count)
        scheduler.step()
        improved = log["val"] < best
        best, patience = min(best, log["val"]), 0 if improved else patience + 1
        if improved or epoch == a.epochs - 1 or (epoch + 1) % a.save_every == 0 or patience >= a.patience:
            name = f"epoch-{epoch:03}.pt"
            with (a.out / name).open("xb") as f:
                torch.save(
                    {
                        "model": net.state_dict(),
                        "arch": a.arch,
                        "epoch": epoch,
                        "best": best,
                        "patience": patience,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "config": json.loads(json.dumps(config, default=str)),
                        "scaler": scaler.state_dict(),
                    },
                    f,
                )
            log["checkpoint"] = name
        with (a.out / "metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(log), file=f)
        print(log, flush=True)
        if patience >= a.patience:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("data", nargs="+", type=Path)
    p.add_argument("--arch", choices=["tiny", "multi48", "dino", "hrnet48"], default="tiny")
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--real-val", action="store_true")
    p.add_argument(
        "--allow-pseudo", action="store_true", help="Include explicit training-only pseudo-label manifests"
    )
    p.add_argument(
        "--real-weight", type=float, default=1.0, help="Relative sampling weight of labelled real frames"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume")
    g.add_argument("--init")
    train(p.parse_args())
