"""DeepMind Control Suite as a gymnasium environment (replaces shimmy).

Observations are the dict observations flattened in key order; actions are
the native bounded actions.  ``dm_control`` signals the 1000-step time limit
with ``discount == 1`` on the last step (truncation) and a true termination
with ``discount == 0``.
"""

from __future__ import annotations

import os

import gymnasium as gym
import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")


class DMCEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, domain: str, task: str, seed: int | None = None):
        from dm_control import suite

        self._domain, self._task = domain, task
        self._env = suite.load(domain, task, task_kwargs={"random": seed})
        spec = self._env.action_spec()
        self.action_space = gym.spaces.Box(spec.minimum.astype(np.float32), spec.maximum.astype(np.float32), dtype=np.float32)
        n = sum(int(np.prod(v.shape)) for v in self._env.observation_spec().values())
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float64)
        self.time_limit = int(round(self._env._step_limit)) if np.isfinite(self._env._step_limit) else None

    @staticmethod
    def _flat(obs):
        return np.concatenate([np.asarray(v, np.float64).reshape(-1) for v in obs.values()])

    def reset(self, seed=None, options=None):
        if seed is not None:
            from dm_control import suite

            self._env = suite.load(self._domain, self._task, task_kwargs={"random": seed})
        ts = self._env.reset()
        return self._flat(ts.observation), {}

    def step(self, action):
        ts = self._env.step(action)
        last = ts.last()
        term = bool(last and ts.discount == 0)
        trunc = bool(last and not term)
        return self._flat(ts.observation), float(ts.reward or 0.0), term, trunc, {}
