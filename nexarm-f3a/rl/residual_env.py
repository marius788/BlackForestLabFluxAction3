"""Residual RL environment: base controller (closest real demo) + learned correction.

The desired step is base_action + RES_SCALE * residual in max_delta units. DemoTracker limits
both the step and the deviation from a separate zero-residual command trajectory.

Observation = [actor part of PawnMoveEnv (17) | base action (6) | privileged part (12)]; the
actor reads the first 23 values, the critic all 35 (asymmetric actor-critic).

The scripted controller uses the base alone (clean residual zero). It exposes the Lab 12
scripted_action and last_clean_action interface for demo collection.
"""

from __future__ import annotations

from pathlib import Path

import common
import numpy as np
from base_policy import RES_SCALE, TRACKS_FILE, DemoTracker
from pawn_env import PawnMoveEnv


class ResidualPawnEnv:
    RES_SCALE = RES_SCALE
    ACTOR_DIM = PawnMoveEnv.ACTOR_DIM + 6
    OBS_DIM = PawnMoveEnv.OBS_DIM + 6

    def __init__(self, randomize: bool = True, seed: int | None = None, task_file: Path = common.TASK_FILE,
                 tracks_file: Path = TRACKS_FILE, **kwargs):
        self.env = PawnMoveEnv(randomize=randomize, seed=seed, task_file=task_file, **kwargs)
        self.tracker = DemoTracker(tracks_file)
        self.actor_dim, self.obs_dim, self.act_dim = self.ACTOR_DIM, self.OBS_DIM, 6
        self.max_action = 1.0
        self.horizon = self.env.horizon
        self.last_clean_action = np.zeros(self.act_dim, dtype=np.float32)
        self.base = np.zeros(self.act_dim)

    # attributes the evaluation code reads from the wrapped environment
    def __getattr__(self, name):
        return getattr(self.env, name)

    def _wrap(self, obs: np.ndarray) -> np.ndarray:
        env = self.env
        self.base = self.tracker.action(env.t, env.cmd, env.max_delta)
        k = env.actor_dim
        return np.concatenate([obs[:k], self.base, obs[k:]]).astype(np.float32)

    def reset(self, move: str | None = None, start_state=None, pawn_offset=None) -> np.ndarray:
        obs = self.env.reset(move=move, start_state=start_state, pawn_offset=pawn_offset)
        self.tracker.select(self.env.move, self.env.cmd, self.env.scale)
        return self._wrap(obs)

    def step(self, residual):
        env = self.env
        step = self.tracker.bounded_step(env.t, env.cmd, env.max_delta, env.low, env.high, self.base, residual)
        obs, reward, done, info = env.step(step)
        info["base_demo"] = self.tracker.episode
        return self._wrap(obs), reward, done, info

    def scripted_action(self, noise_scale: float = 0.0) -> np.ndarray:
        """Course interface: the base alone (residual 0), plus Gaussian exploration noise."""
        self.last_clean_action = np.zeros(self.act_dim, dtype=np.float32)
        noise = self.env.rng.normal(0.0, noise_scale, self.act_dim) if noise_scale > 0 else 0.0
        return np.clip(self.last_clean_action + noise, -1.0, 1.0).astype(np.float32)

    def actor_obs(self, obs: np.ndarray) -> np.ndarray:
        return obs[..., :self.actor_dim]
