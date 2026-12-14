"""Policy network, behaviour cloning and SAC for the state-based pawn policy.

Follows the course recipe of Lab 12 (``Lab12_Vision_DRL_Grasping.ipynb``, ``SACAgent``) with
the image encoder removed: tanh-squashed Gaussian actor (near-zero residual or BC), two
Q-functions with LayerNorm (RLPD, Ball et al. 2023), automatic entropy temperature, Polyak
target. The update takes the batches of ``lab12_util.train_offpolicy``: (s, a, R, s2, disc, d).

Asymmetric actor-critic (Pinto et al. 2018): the actor reads only the first ``actor_dim``
observation values (available on the real robot), the critics read all of them.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HIDDEN = 256


def mlp(sizes, layernorm=False, out_act=None):
    """Same layout as lab12_util.mlp (kept here so a policy loads without the course files)."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            if layernorm:
                layers.append(nn.LayerNorm(sizes[i + 1]))
            layers.append(nn.ReLU())
        elif out_act is not None:
            layers.append(out_act())
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """obs -> (mu, log_std) before tanh. The deterministic action is tanh(mu)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = HIDDEN, log_std_init: float = -2.4):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, hidden
        self.body = mlp([obs_dim, hidden, hidden], out_act=nn.ReLU)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, log_std_init)  # sigma ~ 0.09, as in the course

    def forward(self, obs):
        h = self.body(obs)
        return self.mu(h), self.log_std(h).clamp(-5.0, 2.0)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic action for one actor observation (numpy in, numpy out)."""
        mu, _ = self(torch.as_tensor(obs, dtype=torch.float32)[None])
        return torch.tanh(mu)[0].numpy()


def residual_policy(obs_dim: int, act_dim: int, sigma: float = 0.2) -> GaussianPolicy:
    """Actor for residual RL: starts as 'no correction' (mu ~ 0), exploring with std sigma."""
    policy = GaussianPolicy(obs_dim, act_dim, log_std_init=float(np.log(sigma)))
    nn.init.uniform_(policy.mu.weight, -1e-3, 1e-3)
    nn.init.zeros_(policy.mu.bias)
    return policy


def save_policy(policy: GaussianPolicy, path: Path, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "obs_dim": policy.obs_dim,
                "act_dim": policy.act_dim, "hidden": policy.hidden, "meta": meta}, path)


def load_policy(path: Path) -> GaussianPolicy:
    """Load a saved actor; policy.meta["kind"] is 'bc', 'sac' or 'residual'."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = GaussianPolicy(ckpt["obs_dim"], ckpt["act_dim"], ckpt["hidden"])
    policy.load_state_dict(ckpt["state_dict"])
    policy.meta = ckpt.get("meta", {})
    policy.eval()
    return policy


def train_bc(policy: GaussianPolicy, s: np.ndarray, a: np.ndarray, s_val: np.ndarray, a_val: np.ndarray,
             steps: int = 20_000, batch: int = 256, lr: float = 1e-3, log_every: int = 500) -> dict:
    """Behaviour cloning as in the course (bc_pretrain): regress tanh(mu) onto the demo actions.

    Keeps the weights with the lowest held-out MSE (early stopping); hist["best_step"] says when.
    """
    S, A = torch.as_tensor(s), torch.as_tensor(a)
    Sv, Av = torch.as_tensor(s_val), torch.as_tensor(a_val)
    params = [*policy.body.parameters(), *policy.mu.parameters()]   # log_std stays at its init
    opt = torch.optim.Adam(params, lr=lr)
    hist = {"step": [], "train_mse": [], "val_mse": [], "best_step": 0, "best_val_mse": float("inf")}
    best = copy.deepcopy(policy.state_dict())
    running = []
    for step in range(1, steps + 1):
        j = torch.randint(0, len(S), (batch,))
        loss = F.mse_loss(torch.tanh(policy(S[j])[0]), A[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(loss.item())
        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                val = F.mse_loss(torch.tanh(policy(Sv)[0]), Av).item() if len(Sv) else float("nan")
            hist["step"].append(step)
            hist["train_mse"].append(float(np.mean(running)))
            hist["val_mse"].append(val)
            running = []
            if val < hist["best_val_mse"]:
                hist["best_step"], hist["best_val_mse"] = step, val
                best = copy.deepcopy(policy.state_dict())
    policy.load_state_dict(best)
    return hist


class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, policy: GaussianPolicy, critic_lr=3e-4, actor_lr=1e-4,
                 tau=0.005, init_alpha=0.1, device="cpu"):
        self.device, self.tau = device, tau
        self.actor_dim = policy.obs_dim
        self.actor = policy.to(device)
        self.q1 = mlp([obs_dim + act_dim, HIDDEN, HIDDEN, 1], layernorm=True).to(device)
        self.q2 = mlp([obs_dim + act_dim, HIDDEN, HIDDEN, 1], layernorm=True).to(device)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for p in (*self.q1_t.parameters(), *self.q2_t.parameters()):
            p.requires_grad_(False)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.c_opt = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=critic_lr)
        self.log_alpha = torch.tensor(float(np.log(init_alpha)), requires_grad=True, device=device)
        self.al_opt = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.target_entropy = -float(act_dim)               # target entropy = -dim(A), as in the course
        self.n_updates = 0
        self.actor_frozen_until = 0   # critic burn-in: no actor/alpha updates before this update count

    def _q(self, net, s, a):
        return net(torch.cat([s, a], -1))

    def sample(self, s):
        mu, log_std = self.actor(s[..., :self.actor_dim])
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = dist.rsample()
        a = torch.tanh(u)
        logp = dist.log_prob(u).sum(-1, keepdim=True)
        logp = logp - (2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1, keepdim=True)
        return a, logp

    @torch.no_grad()
    def act(self, obs, explore=True):
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]
        if explore:
            a = self.sample(s)[0]
        else:
            a = torch.tanh(self.actor(s[..., :self.actor_dim])[0])
        return a.cpu().numpy()[0]

    def act_eval(self, obs):
        return self.act(obs, explore=False)

    def update(self, batch, train_actor=True):
        s, a, R, s2, disc, d = (x.to(self.device).float() for x in batch)
        self.n_updates += 1
        train_actor = train_actor and self.n_updates > self.actor_frozen_until
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.sample(s2)
            q_next = torch.min(self._q(self.q1_t, s2, a2), self._q(self.q2_t, s2, a2)) - alpha * logp2
            y = R + disc * (1 - d) * q_next
        c_loss = F.mse_loss(self._q(self.q1, s, a), y) + F.mse_loss(self._q(self.q2, s, a), y)
        self.c_opt.zero_grad(set_to_none=True)
        c_loss.backward()
        self.c_opt.step()
        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
        if not train_actor:
            return {"c_loss": c_loss.item()}
        a_pi, logp = self.sample(s)
        q_pi = torch.min(self._q(self.q1, s, a_pi), self._q(self.q2, s, a_pi))
        a_loss = (alpha * logp - q_pi).mean()
        self.a_opt.zero_grad(set_to_none=True)
        a_loss.backward()
        self.a_opt.step()
        al_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
        self.al_opt.zero_grad(set_to_none=True)
        al_loss.backward()
        self.al_opt.step()
        return {"c_loss": c_loss.item(), "a_loss": a_loss.item(), "alpha": self.log_alpha.exp().item()}
