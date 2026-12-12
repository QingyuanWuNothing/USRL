"""Atari preprocessing matching the official stream-x scripts.

The official scripts use Stable-Baselines3 wrappers plus gymnasium 0.29
wrappers, in this order::

    RecordEpisodeStatistics -> NoopReset(30) -> MaxAndSkip(4) -> EpisodicLife
    -> FireReset (if FIRE) -> Resize(84, 84) -> GrayScale -> FrameStack(4)

They are re-implemented here (same semantics, no SB3/torch dependency).
Episode returns are recorded on the *game* (before EpisodicLife), so logged
returns are full-game scores while the agent sees a termination at every
life loss.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np


class NoopReset(gym.Wrapper):
    def __init__(self, env, noop_max: int = 30):
        super().__init__(env)
        self.noop_max = noop_max
        assert env.unwrapped.get_action_meanings()[0] == "NOOP"

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        noops = self.unwrapped.np_random.integers(1, self.noop_max + 1)
        for _ in range(noops):
            obs, _, term, trunc, info = self.env.step(0)
            if term or trunc:
                obs, info = self.env.reset()
        return obs, info


class MaxAndSkip(gym.Wrapper):
    def __init__(self, env, skip: int = 4):
        super().__init__(env)
        self._buf = np.zeros((2, *env.observation_space.shape), dtype=env.observation_space.dtype)
        self._skip = skip

    def step(self, action):
        total = 0.0
        term = trunc = False
        info = {}
        for i in range(self._skip):
            obs, r, term, trunc, info = self.env.step(action)
            if i == self._skip - 2:
                self._buf[0] = obs
            if i == self._skip - 1:
                self._buf[1] = obs
            total += float(r)
            if term or trunc:
                break
        return self._buf.max(axis=0), total, term, trunc, info


class EpisodicLife(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.was_real_done = term or trunc
        lives = self.env.unwrapped.ale.lives()
        if 0 < lives < self.lives:
            term = True
        self.lives = lives
        return obs, r, term, trunc, info

    def reset(self, **kwargs):
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            obs, _, term, trunc, info = self.env.step(0)
            if term or trunc:
                obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class FireReset(gym.Wrapper):
    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, term, trunc, info = self.env.step(1)
        if term or trunc:
            self.env.reset(**kwargs)
        obs, _, term, trunc, info = self.env.step(2)
        if term or trunc:
            self.env.reset(**kwargs)
        return obs, info


class ResizeGray(gym.ObservationWrapper):
    """cv2 INTER_AREA resize to 84x84 followed by RGB->gray (gymnasium 0.29 semantics)."""

    def __init__(self, env, size=(84, 84)):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, size, np.uint8)

    def observation(self, obs):
        import cv2

        obs = cv2.resize(obs, self.size[::-1], interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)


class FrameStack(gym.Wrapper):
    def __init__(self, env, k: int = 4):
        super().__init__(env)
        self.k = k
        self.frames: deque = deque(maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (k, *shp), np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames), r, term, trunc, info


def wrap_atari(env, record_cls):
    env = record_cls(env)
    env = NoopReset(env, 30)
    env = MaxAndSkip(env, 4)
    env = EpisodicLife(env)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireReset(env)
    env = ResizeGray(env, (84, 84))
    env = FrameStack(env, 4)
    return env
