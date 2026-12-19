"""Single-king heatmaps on the native frame, stride four. No object state inputs."""

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .data import STATES, tensor


@dataclass(frozen=True)
class Detection:
    state: str
    uv: tuple
    visibility: tuple
    confidence: float
    sigma_px: tuple
    presence: float


def conv(a, b, stride=1, k=3):
    return nn.Sequential(nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.silu(x + self.block(x))


class Fusion(nn.Module):
    """Parallel stride 4/8/16 branches, with bidirectional exchange at each stage."""

    def __init__(self, c):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Sequential(Residual(w), Residual(w)) for w in (c, 2 * c, 4 * c))
        self.down = nn.ModuleList([conv(c, 2 * c, 2), conv(2 * c, 4 * c, 2)])
        self.up = nn.ModuleList([conv(2 * c, c, k=1), conv(4 * c, 2 * c, k=1)])

    def forward(self, xs):
        a, b, c = [f(x) for f, x in zip(self.blocks, xs)]
        return (
            a + resize(self.up[0](b), a),
            self.down[0](a) + b + resize(self.up[1](c), b),
            self.down[1](b) + c,
        )


def resize(x, ref):
    return F.interpolate(x, ref.shape[-2:], mode="bilinear", align_corners=False)


class KingNet(nn.Module):
    def __init__(self, arch="tiny", pretrained=True):
        super().__init__()
        self.arch = arch
        c = 24 if arch == "tiny" else 48
        self.stem = nn.Sequential(conv(3, c, 2), conv(c, c, 2), Residual(c))
        self.down = nn.Sequential(conv(c, 2 * c, 2), Residual(2 * c))
        self.deep = nn.Sequential(conv(2 * c, 4 * c, 2), Residual(4 * c))
        self.fuse = nn.Sequential()
        if arch == "multi48":
            self.fuse = nn.Sequential(*(Fusion(c) for _ in range(3)))
        elif arch == "hrnet48":
            import timm

            weight_path = os.environ.get("HRNET48_WEIGHTS")
            cfg = {"file": weight_path, "source": "file"} if pretrained and weight_path else None
            self.hr = timm.create_model(
                "hrnet_w48.ms_in1k",
                pretrained=pretrained,
                pretrained_cfg_overlay=cfg,
                features_only=True,
                out_indices=(1, 2, 3, 4),
            )
            self.adapters = nn.ModuleList(
                conv(n, w, k=1)
                for n, w in zip(self.hr.feature_info.channels(), (c, 2 * c, 4 * c, 4 * c), strict=True)
            )
            del self.stem, self.down, self.deep
        elif arch == "dino":
            # Reviewed local Meta checkout. Weights are included in the saved checkpoint.
            self.vit = torch.hub.load(
                os.environ["DINOV2_REPO"], "dinov2_vitl14", source="local", pretrained=pretrained
            ).requires_grad_(False)
            self.proj = conv(2048, 4 * c, k=1)
        elif arch != "tiny":
            raise ValueError(arch)
        self.decoder = nn.Sequential(conv(7 * c, 2 * c, k=1), Residual(2 * c), conv(2 * c, c))
        self.maps = nn.Conv2d(c, 3, 1)
        self.head = nn.Sequential(nn.Linear(c * 4, 128), nn.SiLU(), nn.Linear(128, 7))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, image):
        x = (image - self.mean) / self.std
        if self.arch == "hrnet48":
            a, b, c, d = [f(y) for f, y in zip(self.adapters, self.hr(x), strict=True)]
            c = c + resize(d, c)
        else:
            a = self.stem(x)
            b = self.down(a)
            c = self.deep(b)
        if self.arch == "dino":
            with torch.no_grad():
                self.vit.eval()
                layers = self.vit.get_intermediate_layers(F.pad(x, (0, 4, 0, 10)), n=[11, 23], reshape=True)
            vit = self.proj(torch.cat(layers, 1))
            # Sample centres of the unpadded stride-16 grid from the padded patch lattice.
            gy, gx = torch.meshgrid(
                torch.arange(30, device=x.device), torch.arange(40, device=x.device), indexing="ij"
            )
            grid = torch.stack(((gx + 0.5) * 32 / 644 - 1, (gy + 0.5) * 32 / 490 - 1), -1)
            c = c + F.grid_sample(
                vit.float(), grid.expand(x.size(0), -1, -1, -1), padding_mode="border", align_corners=False
            )
        a, b, c = self.fuse((a, b, c))
        features = self.decoder(torch.cat((a, resize(b, a), resize(c, a)), 1))
        heat = self.maps(features).float()
        weights = heat.flatten(2).softmax(2)
        pooled = torch.bmm(weights, features.float().flatten(2).transpose(1, 2)).flatten(1)
        logits = self.head(torch.cat((pooled, features.amax((2, 3))), 1)).float()
        return heat, logits[:, :4], logits[:, 4:]


def loss(output, state, uv, visible):
    h, cls, vis = output
    # Map pixel centres to the stride-4 grid without rounding.
    x, y = ((uv + 0.5) / 4 - 0.5).unbind(-1)
    gx = torch.arange(h.shape[3], device=h.device)
    gy = torch.arange(h.shape[2], device=h.device)
    dist = (gx - x[..., None, None]).square() + (gy[:, None] - y[..., None, None]).square()
    target = (-dist.flatten(2) / 2).softmax(-1)
    nll = -(target * h.flatten(2).log_softmax(2)).sum(2)
    return (
        (nll * visible).sum() / visible.sum().clamp_min(1)
        + F.cross_entropy(cls, state)
        + 0.5 * F.binary_cross_entropy_with_logits(vis, visible.float())
    )


def decode(output):
    h, cls, vis = [x.float() for x in output]
    w = h.shape[-1]
    peak = h.flatten(2).argmax(2)
    y = torch.arange(h.shape[2], device=h.device)[:, None]
    x = torch.arange(w, device=h.device)
    near = ((x - (peak % w)[..., None, None]).abs() <= 2) & ((y - (peak // w)[..., None, None]).abs() <= 2)
    prob = h.flatten(2).softmax(2).view_as(h)
    mass = (prob * near).sum((2, 3))
    weights = prob * near / mass[..., None, None].clamp_min(1e-9)
    u, v = [(weights * k).sum((2, 3)) for k in (x, y)]
    spread = (weights * ((x - u[..., None, None]).square() + (y - v[..., None, None]).square())).sum((2, 3))
    # Local variance includes label blur. Missing peak mass penalises competing modes.
    sigma = 4 * (spread / 2).sqrt() + 12 * (1 - mass)
    uv = (torch.stack([u, v], 2) + 0.5) * 4 - 0.5
    classes = cls.softmax(1)
    rows = []
    for p, xy, vi, s, m in zip(
        classes.tolist(), uv.tolist(), vis.sigmoid().tolist(), sigma.tolist(), mass.tolist()
    ):
        k = p.index(max(p))
        rows.append(
            Detection(
                STATES[k], tuple(map(tuple, xy)), tuple(vi), p[k] * (min(m) if k else 1.0), tuple(s), 1 - p[0]
            )
        )
    return rows


class Predictor:
    def __init__(self, path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if str(path).startswith("yolo:"):
            from ultralytics import YOLO

            self.yolo = YOLO(str(path)[5:], task="pose")
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.model = KingNet(ckpt["arch"], pretrained=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, rgb):
        if rgb.shape != (480, 640, 3):
            raise ValueError("expected 640x480 RGB")
        if hasattr(self, "yolo"):
            r = self.yolo.predict(rgb[:, :, ::-1].copy(), imgsz=640, device=self.device, verbose=False)[0]
            if not len(r.boxes):
                return Detection("absent", ((0.0, 0.0),) * 3, (0.0,) * 3, 1.0, (12.0,) * 3, 0.0)
            idx = int(r.boxes.conf.argmax())
            k = r.keypoints.data[idx].cpu().numpy()
            if k.shape != (3, 3):
                raise ValueError("expected Queens Kiss YOLO model")
            conf = float(r.boxes.conf[idx])
            state = STATES[1 + int(r.boxes.cls[idx])] if len(r.boxes) == 1 else "unknown"
            return Detection(
                state,
                tuple(map(tuple, k[:, :2].tolist())),
                tuple(k[:, 2].tolist()),
                conf,
                tuple((2 + 10 * (1 - k[:, 2])).tolist()),
                conf,
            )
        return decode(self.model(tensor(rgb)[None].to(self.device)))[0]
