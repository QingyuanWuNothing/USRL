"""Suite inference and reference Gymnasium/DM Control environment adapters.

Training uses the functional environments in device.py and the explicitly
selected ALE pool in envpool_atari.py.

Env ids:

* classic control / Box2D / MuJoCo: any gymnasium id, e.g. ``CartPole-v1``,
  ``HalfCheetah-v4``
* MinAtar: ``MinAtar/Breakout-v1`` (minimal action set, as stream-x)
* Atari: ``BreakoutNoFrameskip-v4`` (stream-x preprocessing, see atari.py)
* DM Control: ``dmc:walker-walk`` / ``dmc:dog-run``

Each seed gets its own environment instance; ``VecEnv`` steps them in
lock-step (optionally in worker processes) so that the agent's update can be
vmapped over seeds.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Callable

import gymnasium as gym
import numpy as np

from ..core.agent import EnvSpec
from ..tasks import BACKEND_SUITES

MUJOCO_IDS = {
    "Ant", "HalfCheetah", "Hopper", "Humanoid", "HumanoidStandup", "InvertedDoublePendulum",
    "InvertedPendulum", "Pusher", "Reacher", "Swimmer", "Walker2d",
}


def infer_suite(env_id: str) -> str:
    prefix = env_id.partition("/")[0]
    if prefix in BACKEND_SUITES:
        return BACKEND_SUITES[prefix]
    if env_id.startswith("dmc:"):
        return "dmc"
    if env_id.startswith("MinAtar/"):
        return "minatar"
    if "NoFrameskip" in env_id or env_id.startswith("ALE/"):
        return "atari"
    if env_id.split("-")[0] in MUJOCO_IDS:
        return "mujoco"
    return "classic"


class EpisodeRecorder(gym.Wrapper):
    """Adds ``info['episode'] = {'r': return, 'l': length}`` when an episode ends."""

    def __init__(self, env):
        super().__init__(env)
        self._ret, self._len = 0.0, 0

    def reset(self, **kwargs):
        self._ret, self._len = 0.0, 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self._ret += float(r)
        self._len += 1
        if term or trunc:
            info = dict(info, episode={"r": self._ret, "l": self._len})
        return obs, r, term, trunc, info


def make_env(env_id: str, suite: str | None = None, seed: int | None = None, **kw) -> gym.Env:
    """Build one environment.

    kwargs: ``max_episode_steps`` (int | None), ``clip_action`` (bool, default True
    for Box action spaces; the RAC preset disables it as the official code does).
    """
    suite = suite or infer_suite(env_id)
    max_steps = kw.get("max_episode_steps", None)
    if suite == "dmc":
        from .dmc import DMCEnv

        domain, task = env_id[4:].split("-", 1)
        env = DMCEnv(domain, task, seed)
        env = EpisodeRecorder(env)
    elif suite == "atari":
        import ale_py

        from .atari import wrap_atari

        gym.register_envs(ale_py)
        mk = {"max_episode_steps": max_steps} if max_steps else {}
        env = wrap_atari(gym.make(env_id, **mk), EpisodeRecorder)
    elif suite == "minatar":
        from minatar.gym import register_envs

        if not any(k.startswith("MinAtar/") for k in gym.registry):
            register_envs()
        mk = {"max_episode_steps": max_steps} if max_steps else {}
        env = EpisodeRecorder(gym.make(env_id, **mk))
    else:  # classic / mujoco / any registered gymnasium env
        mk = {"max_episode_steps": max_steps} if max_steps else {}
        env = gym.make(env_id, **mk)
        env = gym.wrappers.FlattenObservation(env)
        env = EpisodeRecorder(env)
    if isinstance(env.action_space, gym.spaces.Box) and kw.get("clip_action", True):
        env = gym.wrappers.ClipAction(env)
    return env


def env_spec(env: gym.Env, env_id: str, suite: str) -> EnvSpec:
    obs_shape = tuple(env.observation_space.shape)
    time_limit = None
    if getattr(env, "spec", None) is not None and env.spec.max_episode_steps:
        time_limit = int(env.spec.max_episode_steps)
    if time_limit is None:
        time_limit = getattr(env.unwrapped, "time_limit", None)
    if isinstance(env.action_space, gym.spaces.Discrete):
        return EnvSpec(obs_shape, "discrete", n_actions=int(env.action_space.n), time_limit=time_limit, suite=suite, env_id=env_id)
    # gymnasium >= 1.0's ClipAction widens the action space to (-inf, inf): report
    # the bounds of the innermost environment, which agents need for sampling/rescaling.
    space = env.unwrapped.action_space
    low = tuple(float(x) for x in np.asarray(space.low).reshape(-1))
    high = tuple(float(x) for x in np.asarray(space.high).reshape(-1))
    return EnvSpec(
        obs_shape, "continuous", action_dim=int(np.prod(env.action_space.shape)), time_limit=time_limit,
        action_low=low, action_high=high, suite=suite, env_id=env_id,
    )


# --------------------------------------------------------------------------
# Seed-vectorized stepping
# --------------------------------------------------------------------------


class _EnvGroup:
    """A list of environments stepped sequentially in the current process."""

    def __init__(self, env_fns: list[Callable[[], gym.Env]], seeds: list[int]):
        self.envs = [fn() for fn in env_fns]
        self.seeds = list(seeds)

    def reset_all(self):
        return np.stack([e.reset(seed=s)[0] for e, s in zip(self.envs, self.seeds)])

    def step(self, actions):
        obs, rew, term, trunc, eps = [], [], [], [], []
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, te, tr, info = e.step(a)
            obs.append(o)
            rew.append(r)
            term.append(te)
            trunc.append(tr)
            ep = info.get("episode")
            eps.append(None if ep is None else (float(ep["r"]), int(ep["l"])))
        return np.stack(obs), np.asarray(rew, np.float64), np.asarray(term, bool), np.asarray(trunc, bool), eps

    def reset_some(self, mask, like):
        out = np.zeros_like(like)
        for i, e in enumerate(self.envs):
            if mask[i]:
                out[i] = e.reset()[0]
        return out

    def close(self):
        for e in self.envs:
            e.close()


def _worker(conn, env_fns, seeds):
    group = _EnvGroup(env_fns, seeds)
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset_all":
            conn.send(group.reset_all())
        elif cmd == "step":
            conn.send(group.step(arg))
        elif cmd == "reset_some":
            mask, like = arg
            conn.send(group.reset_some(mask, like))
        elif cmd == "close":
            group.close()
            conn.close()
            return


class _EnvFn:
    def __init__(self, env_id, suite, seed, kw):
        self.env_id, self.suite, self.seed, self.kw = env_id, suite, seed, kw

    def __call__(self):
        return make_env(self.env_id, self.suite, self.seed, **self.kw)


class VecEnv:
    """One environment per seed.  ``num_workers > 0`` runs them in subprocesses."""

    def __init__(self, env_id: str, seeds: list[int], suite: str | None = None, num_workers: int = 0, **kw):
        self.suite = suite or infer_suite(env_id)
        self.n = len(seeds)
        fns = [_EnvFn(env_id, self.suite, s, kw) for s in seeds]
        probe = fns[0]()
        self.spec = env_spec(probe, env_id, self.suite)
        self.obs_dtype = probe.observation_space.dtype
        probe.close()
        self.num_workers = min(num_workers, self.n)
        if self.num_workers <= 0:
            self.group = _EnvGroup(fns, seeds)
            self.slices = None
        else:
            ctx = mp.get_context("spawn")
            chunks = np.array_split(np.arange(self.n), self.num_workers)
            self.slices = [slice(int(c[0]), int(c[-1]) + 1) for c in chunks]
            self.conns, self.procs = [], []
            for sl in self.slices:
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(child, fns[sl], seeds[sl]), daemon=True)
                p.start()
                self.conns.append(parent)
                self.procs.append(p)

    def reset_all(self):
        if self.slices is None:
            return self.group.reset_all()
        for c in self.conns:
            c.send(("reset_all", None))
        return np.concatenate([c.recv() for c in self.conns])

    def step(self, actions):
        actions = np.asarray(actions)
        if self.slices is None:
            return self.group.step(actions)
        for c, sl in zip(self.conns, self.slices):
            c.send(("step", actions[sl]))
        parts = [c.recv() for c in self.conns]
        obs = np.concatenate([p[0] for p in parts])
        rew = np.concatenate([p[1] for p in parts])
        term = np.concatenate([p[2] for p in parts])
        trunc = np.concatenate([p[3] for p in parts])
        eps = [e for p in parts for e in p[4]]
        return obs, rew, term, trunc, eps

    def reset_some(self, mask, like):
        if self.slices is None:
            return self.group.reset_some(mask, like)
        for c, sl in zip(self.conns, self.slices):
            c.send(("reset_some", (mask[sl], like[sl])))
        return np.concatenate([c.recv() for c in self.conns])

    def close(self):
        if self.slices is None:
            self.group.close()
            return
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)
