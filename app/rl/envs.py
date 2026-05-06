"""Gymnasium environments for AI nano-drug design workflows."""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NanoAgentDesignEnv(gym.Env):
    """Small starter environment for iterative nano-agent optimization."""

    metadata = {"render_modes": []}

    def __init__(self, observation_dim: int = 16, action_dim: int = 8) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(action_dim)
        self._state = np.zeros(observation_dim, dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._state = np.zeros_like(self._state)
        return self._state, {}

    def step(self, action: int):
        self._state = self._state.copy()
        self._state[action % self._state.shape[0]] += 1.0
        reward = float(-np.linalg.norm(self._state))
        terminated = False
        truncated = False
        info = {"action": action}
        return self._state, reward, terminated, truncated, info

