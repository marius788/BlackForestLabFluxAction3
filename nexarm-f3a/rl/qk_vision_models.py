"""Vision networks, GPU replay, behaviour cloning and SAC for Queens Kiss (Lab 12 vision recipe).

The layers are those of lab12_vision.py (Encoder, random_shift, PixelPolicy, PixelQ, PixelReplay,
bc_pretrain) and of the SACAgent in Lab12_Vision_DRL_Grasping.ipynb (cell lab12v-24). They are kept
here, unchanged in architecture, so that cloud/server.py can load a policy on the robot laptop without
the course files. Additions, each marked where it happens:

* PixelPolicy.prop_dim 13 (QueensKissEnv) or 19 (residual: + base action), images (6, 84, 84).
* VisionSAC.actor_frozen_until: critic burn-in, the actor waits for the first online updates
  (rl/train_sac.py, measured on V2: a residual actor fell 60 % -> 13 % without it).
* bc_train: held-out episodes, cosine LR, early stopping on the held-out MSE.
* save_policy / load_policy with the metadata the runtime needs (kind, prop_dim, task).
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

IMG_SHAPE = (6, 84, 84)


# ============================================================================ networks (lab12_vision)
class Encoder(nn.Module):
    """Four conv layers (3x stride 2, 1x stride 1, 32 channels) + Linear(d, 50) + LayerNorm + Tanh."""

    def __init__(self, c_in: int = 6, latent: int = 50):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
        )
        with torch.no_grad():
            d = self.conv(torch.zeros(1, c_in, 84, 84)).flatten(1).shape[1]
        self.fc = nn.Sequential(nn.Linear(d, latent), nn.LayerNorm(latent), nn.Tanh())
        self.latent = latent

    def forward(self, img):
        x = img.float() / 255.0 - 0.5
        return self.fc(self.conv(x).flatten(1))


def random_shift(img, pad: int = 4):
    """DrQ random shift: replicate-pad by `pad` and crop back. uint8 (B,C,H,W) in, float 0..255 out."""
    n, c, h, w = img.shape
    x = F.pad(img.float(), (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (n,), device=img.device)
    oy = torch.randint(0, 2 * pad + 1, (n,), device=img.device)
    ar = torch.arange(h, device=img.device)
    rows = oy[:, None] + ar[None, :]
    cols = ox[:, None] + ar[None, :]
    x = x[torch.arange(n, device=img.device)[:, None, None], :, rows[:, :, None], cols[:, None, :]]
    return x.permute(0, 3, 1, 2)


class PixelPolicy(nn.Module):
    """encoder(img) ++ prop -> 2x256 ReLU MLP -> (mu, log_std) before tanh. Deterministic action tanh(mu)."""

    def __init__(self, img_shape=IMG_SHAPE, prop_dim: int = 13, act_dim: int = 6, hidden: int = 256,
                 log_std_init: float = -2.4):
        super().__init__()
        self.img_shape, self.prop_dim, self.act_dim, self.hidden = tuple(img_shape), prop_dim, act_dim, hidden
        self.enc = Encoder(img_shape[0])
        self.body = nn.Sequential(nn.Linear(self.enc.latent + prop_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, log_std_init)
        self.meta: dict = {}

    def forward(self, img, prop):
        h = self.body(torch.cat([self.enc(img), prop], -1))
        return self.mu(h), self.log_std(h).clamp(-5.0, 2.0)

    @torch.no_grad()
    def act(self, obs: dict, device=None) -> np.ndarray:
        """Deterministic action for one observation dict {"img": uint8 (6,84,84), "prop": float32}."""
        device = device or next(self.parameters()).device
        img = torch.as_tensor(np.asarray(obs["img"]), device=device).unsqueeze(0)
        prop = torch.as_tensor(np.asarray(obs["prop"], dtype=np.float32), device=device).unsqueeze(0)
        return torch.tanh(self(img, prop)[0])[0].cpu().numpy()


def residual_policy(prop_dim: int, act_dim: int = 6, sigma: float = 0.2, img_shape=IMG_SHAPE) -> PixelPolicy:
    """Residual actor: starts as 'no correction' (mu ~ 0) and explores with std sigma."""
    policy = PixelPolicy(img_shape, prop_dim, act_dim, log_std_init=float(np.log(sigma)))
    nn.init.uniform_(policy.mu.weight, -1e-3, 1e-3)
    nn.init.zeros_(policy.mu.bias)
    return policy


class PixelQ(nn.Module):
    """encoder(img) ++ prop ++ action -> n_q Q-values; LayerNorm in both MLP heads (RLPD)."""

    def __init__(self, img_shape=IMG_SHAPE, prop_dim: int = 13, act_dim: int = 6, n_q: int = 2, hidden: int = 256):
        super().__init__()
        self.enc = Encoder(img_shape[0])
        d = self.enc.latent + prop_dim + act_dim
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                          nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                          nn.Linear(hidden, 1)) for _ in range(n_q)])

    def forward(self, img, prop, act):
        x = torch.cat([self.enc(img), prop, act], -1)
        return tuple(h(x) for h in self.heads)


def save_policy(policy: PixelPolicy, path: Path, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**getattr(policy, "meta", {}), **meta}
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                "img_shape": list(policy.img_shape), "prop_dim": policy.prop_dim, "act_dim": policy.act_dim,
                "hidden": policy.hidden, "meta": meta}, path)


def load_policy(path: Path, device="cpu") -> PixelPolicy:
    """meta["kind"] is 'bc', 'sac' or 'residual'."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    policy = PixelPolicy(tuple(ckpt["img_shape"]), ckpt["prop_dim"], ckpt["act_dim"], ckpt["hidden"])
    policy.load_state_dict(ckpt["state_dict"])
    policy.meta = ckpt.get("meta", {})
    return policy.to(device).eval()


# ============================================================================ replay (lab12_vision)
class PixelReplay:
    """Image replay buffer entirely on the GPU, episodes stored whole (T+1 frames for T steps).

    n-step returns are computed at sample time. There is NO done flag: Queens Kiss episodes end only by
    the time limit (horizon 273), which is a truncation, not a terminal state (Pardo et al. 2018). The
    last transitions of an episode bootstrap from its final frame with gamma^k, k < n.
    """

    def __init__(self, capacity, img_shape, prop_dim, act_dim, device):
        self.device = device
        self.capacity = int(capacity)
        self.img = torch.zeros((self.capacity, *img_shape), dtype=torch.uint8, device=device)
        self.prop = torch.zeros((self.capacity, prop_dim), device=device)
        self.act = torch.zeros((self.capacity, act_dim), device=device)
        self.rew = torch.zeros(self.capacity, device=device)
        self.remain = torch.zeros(self.capacity, dtype=torch.long, device=device)
        self.ok = torch.zeros(self.capacity, dtype=torch.long, device=device)
        self.n = 0
        self.m = 0

    def __len__(self):
        return self.m

    def add_episode(self, imgs, props, acts, rews):
        """imgs / props have length T+1, acts / rews length T."""
        T = len(acts)
        assert len(imgs) == T + 1 and len(props) == T + 1 and len(rews) == T, "inconsistent episode"
        assert self.n + T + 1 <= self.capacity, "replay buffer is full"
        s = slice(self.n, self.n + T + 1)
        self.img[s] = torch.as_tensor(np.asarray(imgs), device=self.device)
        self.prop[s] = torch.as_tensor(np.asarray(props, dtype=np.float32), device=self.device)
        self.act[self.n:self.n + T] = torch.as_tensor(np.asarray(acts, dtype=np.float32), device=self.device)
        self.rew[self.n:self.n + T] = torch.as_tensor(np.asarray(rews, dtype=np.float32), device=self.device)
        self.remain[s] = torch.arange(T, -1, -1, device=self.device)
        self.ok[self.m:self.m + T] = torch.arange(self.n, self.n + T, device=self.device)
        self.n += T + 1
        self.m += T

    def nstep(self, i, n_step=3, gamma=0.99):
        """n-step return R and discount gamma^k (k = steps actually taken) for frame indices i."""
        left = self.remain[i]
        R = torch.zeros(len(i), device=self.device)
        disc = torch.ones(len(i), device=self.device)
        for j in range(n_step):
            m = (left > j).float()
            R = R + disc * self.rew[(i + j).clamp(max=self.n - 1)] * m
            disc = disc * (1.0 - m + m * gamma)
        return R, disc, i + left.clamp(max=n_step)

    def sample(self, batch, n_step=3, gamma=0.99, return_idx=False):
        """-> img, prop, act, R (n-step return), img_next, prop_next, disc (= gamma^n) [, frame indices]."""
        i = self.ok[torch.randint(0, self.m, (batch,), device=self.device)]
        R, disc, nxt = self.nstep(i, n_step, gamma)
        out = (self.img[i], self.prop[i], self.act[i], R.unsqueeze(1),
               self.img[nxt], self.prop[nxt], disc.unsqueeze(1))
        return (*out, i) if return_idx else out


class Demos:
    """Demo replay + clean (pre-noise) action per frame + frame indices of successful episodes."""

    def __init__(self, replay, clean, succ_idx, episode_of, n_ep, n_ok):
        self.replay, self.clean, self.succ_idx = replay, clean, succ_idx
        self.episode_of = episode_of     # frame index -> episode index (for held-out splits)
        self.n_ep, self.n_ok = n_ep, n_ok
        # frame index -> frame belongs to a successful episode (BC regulariser only imitates those)
        self.succ_mask = torch.zeros(replay.capacity, dtype=torch.bool, device=clean.device)
        self.succ_mask[succ_idx] = True


def load_demos(cache: Path, device, prop_dim: int | None = None) -> Demos:
    """Load a qk_collect_demos.py cache into a GPU PixelReplay (unstable episodes were never stored)."""
    with np.load(cache) as z:
        D = {k: z[k] for k in ("img", "prop", "act", "clean", "rew", "ok", "length")}
    n_ep = len(D["ok"])
    lengths = D["length"].astype(int)
    if prop_dim is not None and D["prop"].shape[-1] != prop_dim:
        raise ValueError(f"{cache}: prop has {D['prop'].shape[-1]} values, the environment {prop_dim}")
    img_shape, act_dim = D["img"].shape[2:], D["act"].shape[-1]
    replay = PixelReplay(int((lengths + 1).sum()), img_shape, D["prop"].shape[-1], act_dim, device)
    clean = torch.zeros((replay.capacity, act_dim), device=device)
    episode_of = torch.full((replay.capacity,), -1, dtype=torch.long, device=device)
    succ = []
    for e in range(n_ep):
        T = int(lengths[e])
        base = replay.n
        replay.add_episode(D["img"][e, :T + 1], D["prop"][e, :T + 1], D["act"][e, :T], D["rew"][e, :T])
        clean[base:base + T] = torch.as_tensor(D["clean"][e, :T], device=device)
        episode_of[base:base + T + 1] = e
        if D["ok"][e]:
            succ.append(torch.arange(base, base + T, device=device))
    succ_idx = torch.cat(succ) if succ else torch.zeros(0, dtype=torch.long, device=device)
    return Demos(replay, clean, succ_idx, episode_of, n_ep, int(D["ok"].sum()))


# ============================================================================ behaviour cloning
def bc_train(policy: PixelPolicy, demos: Demos, steps: int = 20_000, batch: int = 256, lr: float = 1e-3,
             val_frac: float = 0.1, eval_every: int = 500, seed: int = 0, log=print, augment=None) -> dict:
    """Regress tanh(mu) onto the clean demo actions of successful episodes (lab12 bc_pretrain) with
    random_shift(pad=4), CosineAnnealingLR, and early stopping on held-out successful episodes.
    augment(prop, action) may change a training batch (rl/qk_goal_train.py)."""
    rb, idx = demos.replay, demos.succ_idx
    if not len(idx):
        raise ValueError("no successful demonstration episodes")
    episodes = torch.unique(demos.episode_of[idx]).cpu().numpy()
    rng = np.random.default_rng(seed)
    n_val = min(max(1, int(round(val_frac * len(episodes)))), len(episodes) - 1)
    val_eps = torch.as_tensor(rng.choice(episodes, n_val, replace=False), device=idx.device)
    is_val = torch.isin(demos.episode_of[idx], val_eps)
    tr_idx, va_idx = idx[~is_val], idx[is_val]
    if n_val == 0:          # a single successful episode (smoke tests): no held-out data
        va_idx = tr_idx
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = {"step": [], "train_mse": [], "val_mse": [], "lr": [], "best_step": 0, "best_val_mse": float("inf"),
            "train_episodes": int(len(episodes) - n_val), "val_episodes": int(n_val),
            "train_frames": int(len(tr_idx)), "val_frames": int(len(va_idx))}
    best = copy.deepcopy(policy.state_dict())
    running, t0 = [], time.time()
    for k in range(1, steps + 1):
        policy.train()
        j = tr_idx[torch.randint(0, len(tr_idx), (batch,), device=idx.device)]
        prop, action = rb.prop[j], demos.clean[j]
        if augment is not None:
            prop, action = augment(prop, action)
        mu, _ = policy(random_shift(rb.img[j]), prop)
        loss = F.mse_loss(torch.tanh(mu), action)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running.append(loss.item())
        if k % eval_every == 0 or k == steps:
            policy.eval()
            with torch.no_grad():
                vals = [F.mse_loss(torch.tanh(policy(rb.img[c], rb.prop[c])[0]), demos.clean[c], reduction="sum").item()
                        for c in torch.split(va_idx, 2048)]
            val = sum(vals) / (len(va_idx) * demos.clean.shape[1])
            hist["step"].append(k)
            hist["train_mse"].append(float(np.mean(running)))
            hist["val_mse"].append(val)
            hist["lr"].append(sched.get_last_lr()[0])
            running = []
            if val < hist["best_val_mse"]:
                hist["best_step"], hist["best_val_mse"] = k, val
                best = copy.deepcopy(policy.state_dict())
            log(f"  BC {k:6d}/{steps} | train MSE {hist['train_mse'][-1]:.4f} | held-out MSE {val:.4f} | "
                f"{(time.time() - t0) / 60:.1f} min")
    policy.load_state_dict(best)
    policy.eval()
    return hist


# ============================================================================ SAC (lab12v-24)
def soft_update(net, target, tau):
    with torch.no_grad():
        for p, pt in zip(net.parameters(), target.parameters()):
            pt.mul_(1.0 - tau).add_(tau * p)


def bc_reg_weight(step: int, start: float, end: float, begin: int, duration: int) -> float:
    """Weight of the BC regulariser at environment step `step`: `start` until the actor is released at
    `begin`, then linear to `end` over `duration` steps, then constant `end` (DAPG-style decay)."""
    if duration <= 0:
        return float(end)
    frac = min(1.0, max(0.0, (step - begin) / duration))
    return float(start + (end - start) * frac)


class VisionSAC:
    """SACAgent of Lab12_Vision_DRL_Grasping.ipynb (cell lab12v-24) + critic burn-in + optional BC regulariser.

    Collapse protection (`bc_weight` > 0): the actor loss gets a TD3+BC-style term on the demo part of
    the batch, restricted to frames of successful demos,
        a_loss = mean(alpha * logpi - min Q) + bc_weight * max(1, mean|Q|) * mean_b sum_j (tanh(mu)_j - a_clean_j)^2,
    mean|Q| (detached, floored at 1 so the term does not vanish while Q ~ 0) makes the weight independent of
    the reward / Q scale. The caller anneals bc_weight.
    """

    def __init__(self, policy: PixelPolicy, device, critic_lr=3e-4, actor_lr=1e-4, tau=0.005, init_alpha=0.1):
        self.device, self.tau = device, tau
        self.actor = policy.to(device)
        self.critic = PixelQ(policy.img_shape, policy.prop_dim, policy.act_dim, n_q=2).to(device)
        self.critic.enc.load_state_dict(self.actor.enc.state_dict())   # critic starts from the actor's features
        self.critic_t = copy.deepcopy(self.critic)
        for p in self.critic_t.parameters():
            p.requires_grad_(False)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.log_alpha = torch.tensor(float(np.log(init_alpha)), requires_grad=True, device=device)
        self.al_opt = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.target_entropy = -float(policy.act_dim)
        self.n_updates = 0
        self.actor_frozen_until = 0
        self.bc_weight = 0.0

    @staticmethod
    def _squash(mu, log_std):
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = dist.rsample()
        a = torch.tanh(u)
        logp = dist.log_prob(u).sum(-1, keepdim=True)
        logp = logp - (2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1, keepdim=True)
        return a, logp

    def sample(self, img, prop):
        return self._squash(*self.actor(img, prop))

    @torch.no_grad()
    def act(self, obs, explore=True):
        img = torch.as_tensor(np.asarray(obs["img"]), device=self.device).unsqueeze(0)
        prop = torch.as_tensor(np.asarray(obs["prop"], dtype=np.float32), device=self.device).unsqueeze(0)
        a = self.sample(img, prop)[0] if explore else torch.tanh(self.actor(img, prop)[0])
        return a.cpu().numpy()[0]

    def act_eval(self, obs):
        return self.act(obs, explore=False)

    def update(self, batch, train_actor=True, bc=None):
        """One critic (+ actor + alpha) step. bc = (n_demo, clean, mask): the first n_demo rows of the batch
        are demo frames with clean expert actions `clean` (n_demo, act_dim); `mask` marks frames of
        successful demos. Used only when self.bc_weight > 0."""
        img, prop, a, R, img2, prop2, disc = batch
        self.n_updates += 1
        train_actor = train_actor and self.n_updates > self.actor_frozen_until
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.sample(img2, prop2)
            q1t, q2t = self.critic_t(img2, prop2, a2)
            y = R + disc * (torch.min(q1t, q2t) - alpha * logp2)     # no (1 - done): time limit only
        q1, q2 = self.critic(img, prop, a)
        c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.c_opt.zero_grad(set_to_none=True)
        c_loss.backward()
        self.c_opt.step()
        soft_update(self.critic, self.critic_t, self.tau)
        if not train_actor:
            return {"c_loss": c_loss.item(), "q": q1.mean().item()}
        mu, log_std = self.actor(img, prop)
        a_pi, logp = self._squash(mu, log_std)
        q_pi = torch.min(*self.critic(img, prop, a_pi))
        a_loss = (alpha * logp - q_pi).mean()
        bc_loss = float("nan")
        if bc is not None and self.bc_weight > 0:
            n_demo, clean, mask = bc
            if bool(mask.any()):
                err = ((torch.tanh(mu[:n_demo]) - clean) ** 2).sum(-1)
                bc_term = err[mask].mean()
                q_scale = q_pi.abs().mean().detach().clamp(min=1.0)
                a_loss = a_loss + self.bc_weight * q_scale * bc_term
                bc_loss = bc_term.item()
        self.a_opt.zero_grad(set_to_none=True)
        a_loss.backward()
        self.a_opt.step()
        al_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
        self.al_opt.zero_grad(set_to_none=True)
        al_loss.backward()
        self.al_opt.step()
        return {"c_loss": c_loss.item(), "a_loss": a_loss.item(), "alpha": self.log_alpha.exp().item(),
                "q": q1.mean().item(), "bc_loss": bc_loss}
