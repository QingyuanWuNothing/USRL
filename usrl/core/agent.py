"""The Agent base class: what every method shares.

An agent is a Python object holding static configuration; all of its methods are pure
functions of an explicit ``state`` pytree for ONE seed, so the runner can ``jax.vmap``
them over seeds and ``jax.jit`` them.

Per environment step the runner calls, in this order::

    raw_s2, r, term, trunc = env.step(a)
    state, s2, r     = agent.observe(state, raw_s2, r, term, trunc)    # input normalization
    state, a2, info  = agent.update(state, s, a, r, s2, term, trunc, key)
    if term or trunc:                      # per seed
        state, s = agent.reset_obs(state, env.reset())
        state, a = agent.act(state, s, key)        # unless carry_action_across_reset
    else:
        s, a = s2, a2

``update`` is ONE template for every streaming method::

    tr = Transition(s, a, r, s2, ...)
    [a2 = next_action(...)            if act_first: a′ chosen with pre-update parameters]
    state, sig   = signal(state, tr, a2, key)      # block 1: δ, trace-cut rule
    state, terms = terms(state, tr, sig, key)      # block 2: per estimator (∇, signal)
    state        = operator step per estimator     # block 3
    [a2 = next_action(...)            otherwise: a′ chosen with updated parameters]

A method is a subclass that declares its estimators (``add``) and fills in ``act``,
``signal``, ``terms`` and, if needed, ``next_action``.  Every method logs the same
diagnostics: ``abs_td``, ``value`` and per estimator ``<name>_step_size`` /
``<name>_trace_l1``.

All hooks receive the same ``key``; a hook that needs several random draws splits it
(``jax.random.split(key, n)[i]``), so two hooks can share a draw by using the same index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from .. import nets
from ..config import num
from .. import normalizers as N
from . import signals as S
from .operator import from_preset, residual_lin


@dataclass(frozen=True)
class EnvSpec:
    obs_shape: tuple
    action_kind: str  # "discrete" | "continuous"
    n_actions: int = 0  # discrete
    action_dim: int = 0  # continuous
    time_limit: int | None = None
    action_low: tuple = ()  # continuous: per-dimension bounds of the env
    action_high: tuple = ()
    suite: str = ""
    env_id: str = ""


def tree_select(pred, on_true, on_false):
    return jax.tree_util.tree_map(lambda a, b: jnp.where(pred, a, b), on_true, on_false)


def linear_schedule(start: float, end: float, duration: float, t):
    slope = (end - start) / duration
    return jnp.maximum(slope * t + start, end)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

_AGENTS: dict[str, Callable[..., "Agent"]] = {}


def register_agent(name: str):
    def deco(cls):
        _AGENTS[name] = cls
        cls.registry_name = name
        return cls

    return deco


def make_agent(name: str, cfg: dict, spec: EnvSpec) -> "Agent":
    if name not in _AGENTS:
        raise KeyError(f"unknown agent {name!r}; available: {sorted(_AGENTS)}")
    return _AGENTS[name](cfg, spec)


def available_agents():
    return sorted(_AGENTS)


class Transition(NamedTuple):
    s: Any
    a: Any
    r: Any
    s2: Any
    terminated: Any
    truncated: Any
    done: Any   # terminated or truncated
    cont: Any   # 1 where the target bootstraps from s2, else 0


class Signal(NamedTuple):
    """Block 1's output.  ``delta`` drives learning; ``value`` is the prediction at
    (s, a) in reward units; ``reset`` clears traces after this step; ``rho`` multiplies
    the old trace (0 cuts it before the new gradient is added); ``aux`` carries whatever
    ``terms`` needs (usually the gradient of the prediction)."""

    delta: Any
    value: Any
    reset: Any
    rho: Any = 1.0
    aux: Any = None
    lin: Any = None   # operator.Lin of the TD error, when the critic's operator has a MIX stage


class Term(NamedTuple):
    """One estimator's update: ``operator.update(grad, delta, reset, rho, extra[, lin])``."""

    grad: Any
    delta: Any
    reset: Any = False
    rho: Any = 1.0
    extra: Any = None
    lin: Any = None


class Agent:
    """Base class.  See the module docstring for the ``update`` template.

    Estimator config keys (read by ``make_net`` / ``make_op`` / ``init_learner``):

    * ``arch`` / ``hidden`` / ``layer_norm`` / ``activation``: network (see nets.py).
    * ``init``: "sparse_2026" | "sparse_2024" | "dense" | "orthogonal", with ``sparsity``
      (or ``orthogonal_gain``).
    * ``optimizer``: a preset of the update operator (core/operator.py), with
      ``optimizer_kwargs``; ``<name>_optimizer`` / ``<name>_optimizer_kwargs`` set them
      for one estimator (``pi``, ``v``, ``q``).  ``gamma`` and ``lamda`` are filled in.
    * ``reward_center_eta`` / ``popart_beta``: value map (see core/signals.py).
    * ``contraction_log`` (bool, default False; ``stream_q`` and ``stream_ac`` critics): log
      the drift-expansion diagnostics ``<critic>_drift_*`` without changing training;
      ``contraction_kwargs``: ``b_u``, ``b_q`` (``drift_rayleigh`` in core/operator.py;
      docs/unified_framework.md §2.8).  The former ``governor`` keys raise.

    Preprocessing config keys (all optional):

    * ``normalize_obs`` (bool, default True)  -- online Welford normalization.
    * ``obs_norm_shared_axis`` (int | None)  -- share stats across stacked frames.
    * ``obs_norm_mode`` ("standard" | "frame_then_stack" | "gym"): "gym" is
      gymnasium's ``NormalizeObservation`` (count starts at 1e-4).
    * ``reward_scaling`` ("2026" | "2024" | "gym" | None, default "2026"):
      "gym" is gymnasium's ``NormalizeReward`` (return cleared on termination only).
    * ``reward_reset_on_truncation`` (bool, default True): for "2024"/"2026", whether
      the discounted reward trace is also cleared on truncation (Intentional-RL's
      ``ScaleReward`` clears it on termination only).
    * ``obs_clip`` / ``reward_clip`` (float | None): clip the normalized
      observation / reward to [-c, c] (gymnasium ``TransformObservation``/``TransformReward``).
    * ``time_feature`` (bool, default False) -- stream-x 2024 ``AddTimeInfo``:
      appends the (lagged) fraction of the episode elapsed, minus 0.5.
    * ``gamma`` (float, default 0.99).
    """

    carry_action_across_reset: bool = False
    registry_name: str = ""

    def __init__(self, cfg: dict, spec: EnvSpec):
        self.cfg = dict(cfg)
        self.gradient_barrier = cfg.get("gradient_barrier")
        self.spec = spec
        self.gamma = num(cfg.get("gamma", 0.99))
        self.normalize_obs = bool(cfg.get("normalize_obs", True))
        self.obs_axis = cfg.get("obs_norm_shared_axis", None)
        self.reward_scaling = cfg.get("reward_scaling", "2026")
        self.time_feature = bool(cfg.get("time_feature", False))
        self.dtype = jnp.float64 if cfg.get("x64", False) else jnp.float32
        self.obs_clip = cfg.get("obs_clip", None)
        self.reward_clip = cfg.get("reward_clip", None)
        if self.time_feature:
            if len(spec.obs_shape) != 1:
                raise ValueError("time_feature requires flat observations")
            if not spec.time_limit:
                raise ValueError("time_feature requires a finite time limit")
            self.net_obs_shape = (spec.obs_shape[0] + 1,)
        else:
            self.net_obs_shape = tuple(spec.obs_shape)
        self.nets: dict = {}   # estimator name -> NetDef, in declaration order
        self.ops: dict = {}    # estimator name -> update operator

    # ---- declaring estimators --------------------------------------------------
    def add(self, name: str, netdef, op=None):
        """Declare an estimator: parameters live in ``state[name]``, the operator's
        state in ``state[name + "_opt"]``."""
        self.nets[name] = netdef
        if op is not None:
            self.ops[name] = op

    def make_net(self, heads, in_shape=None, arch=None, hidden=(128, 128)):
        c = self.cfg
        return nets.make_netdef(arch or c.get("arch", "mlp"), in_shape or self.net_obs_shape, list(heads),
                                c.get("hidden", hidden), c.get("layer_norm", True), c.get("activation", "leaky_relu"))

    def make_op(self, name: str, default: str = "streaming_v3", **fixed):
        c = self.cfg
        kw = {**c.get("optimizer_kwargs", {}), **c.get(f"{name}_optimizer_kwargs", {}), **fixed}
        defaults = {"gamma": self.gamma, "lamda": num(c.get("lamda", 0.8))}
        return from_preset(c.get(f"{name}_optimizer", c.get("optimizer", default)), defaults=defaults, **kw)

    contraction: bool = False   # set by ``mix_kwargs``: the critic's operator has a MIX stage

    def mix_kwargs(self) -> dict:
        """``make_op`` arguments for the critic when ``contraction_log`` is set (nothing
        otherwise, so the operator is then built exactly as before)."""
        c = self.cfg
        if c.get("governor") or c.get("governor_kwargs"):
            raise ValueError("agent.governor / agent.governor_kwargs were removed: the contraction governor was "
                             "closed after its screen (docs/unified_framework.md §2.8).  The logging-only "
                             "diagnostic is agent.contraction_log=true with agent.contraction_kwargs {b_u, b_q}")
        if not bool(c.get("contraction_log", False)):
            return {}
        if S.popart_enabled(self):
            raise ValueError("contraction_log does not support PopArt (the value map rewrites the head)")
        self.contraction = True
        return {"mix": {"kind": "drift_rayleigh", **dict(c.get("contraction_kwargs") or {})}}

    def td_lin(self, params, tr, predict, bootstrap):
        """``Lin`` of δ: the residual f(s,a) − γ·c·B[f](s′) as a function of the parameters."""
        return residual_lin(lambda p: predict(p) - self.gamma * tr.cont * bootstrap(p), params)

    def init_learner(self, key) -> dict:
        if self.gradient_barrier is not None and self.gradient_barrier not in self.ops:
            raise ValueError(f"gradient_barrier must name a configured update operator: {list(self.ops)}")
        if self.cfg.get("governor") or self.cfg.get("governor_kwargs"):
            self.mix_kwargs()   # raises: the governor keys were removed
        if self.cfg.get("contraction_log") and not self.contraction:
            raise ValueError(f"contraction_log is not supported by agent {self.registry_name!r} "
                             "(only stream_q and stream_ac critics that step through the update operator)")
        names = list(self.nets)
        scheme = self.cfg.get("init", "sparse_2026")
        if scheme == "orthogonal":
            g = float(self.cfg.get("orthogonal_gain", 1.0))
            keys = jax.random.split(key, max(len(names), 1))
            params = [nets.init_net_orthogonal(k, self.nets[n], g, (g,), self.dtype) for k, n in zip(keys, names)]
        else:
            keys = jax.random.split(key, len(names) + 1)
            params = [nets.init_net(k, self.nets[n], dtype=self.dtype) for k, n in zip(keys, names)]
            params = nets.apply_init_scheme(keys[-1], params, scheme, float(self.cfg.get("sparsity", 0.95)))
        state = dict(zip(names, params))
        state.update({n + "_opt": self.ops[n].init(state[n]) for n in self.ops})
        return self.init_extra(S.init_value_map(self, state))

    def init_extra(self, state: dict) -> dict:
        """Add method-specific state (counters, statistics)."""
        return state

    # ---- the hooks a method fills in -------------------------------------------
    act_first: bool = False   # choose a′ before the update (with pre-update parameters)?
    critic: str = ""          # the estimator whose step size drives the differential bias

    def act(self, state, obs, key):
        """Block 4: (state, action) for an observation."""
        raise NotImplementedError

    def next_action(self, state, tr, key):
        """Block 4 inside ``update``: (state, a′) for ``tr.s2``."""
        return self.act(state, tr.s2, key)

    def signal(self, state, tr, a2, key):
        """Block 1: (state, Signal)."""
        raise NotImplementedError

    def terms(self, state, tr, sig, key):
        """Block 2: (state, {estimator: Term}, extra info).  All gradients are taken at
        the pre-update parameters."""
        raise NotImplementedError

    # ---- the template ------------------------------------------------------------
    def update(self, state, s, a, r, s2, terminated, truncated, key):
        done = jnp.logical_or(terminated, truncated)
        tr = Transition(s, a, r, s2, terminated, truncated, done, self.continuation(terminated, truncated))
        a2 = None
        if self.act_first:
            state, a2 = self.next_action(state, tr, key)
        state, sig = self.signal(state, tr, a2, key)
        state, info = self.learn(state, tr, sig, key)
        if not self.act_first:
            state, a2 = self.next_action(state, tr, key)
        info = dict(info, abs_td=jnp.abs(sig.delta).astype(jnp.float32), value=jnp.asarray(sig.value, jnp.float32))
        return state, a2, info

    def learn(self, state, tr, sig, key):
        """Blocks 2 and 3: build every estimator's term, then apply its operator."""
        state, terms, info = self.terms(state, tr, sig, key)
        state, op_info = self.apply(state, terms)
        if self.critic:
            state = S.update_center(self, state, sig.delta, op_info[self.critic + "_step_size"], sig.reset)
        return state, {**info, **op_info}

    def apply(self, state, terms: dict):
        info = {}
        for name, t in terms.items():
            # A static, per-estimator XLA fusion boundary inside the compiled update.
            grad = jax.lax.optimization_barrier(t.grad) if name == self.gradient_barrier else t.grad
            kw = {} if t.lin is None else {"lin": t.lin}
            params, opt, i = self.ops[name].update(state[name + "_opt"], state[name], grad, t.delta, t.reset, t.rho, t.extra, **kw)
            state = dict(state, **{name: params, name + "_opt": opt})
            for k, v in i.items():   # step_size, trace_l1 (+ drift_* with a MIX stage)
                info[name + "_" + k] = v
        return state, info

    # ---- preprocessing (the experience row) ---------------------------------------
    def init(self, key) -> dict:
        state = self.init_learner(key)
        if self.frame_then_stack:
            state["obs_norm"] = N.obs_norm_init(self.spec.obs_shape[1:], None, self.dtype)
            state["frames"] = jnp.zeros(self.spec.obs_shape, self.dtype)
        elif self.gym_obs_norm:
            state["obs_norm"] = N.rms_init(self.spec.obs_shape, self.dtype)
        else:
            state["obs_norm"] = N.obs_norm_init(self.spec.obs_shape, self.obs_axis, self.dtype)
        if self.reward_scaling == "gym":
            state["rew_scale"] = N.gym_reward_init(self.dtype)
        else:
            state["rew_scale"] = N.reward_scale_init(self.dtype)
        state["epi_time"] = jnp.asarray(-0.5, self.dtype)
        return state

    @property
    def frame_then_stack(self) -> bool:
        # stream-x 2024 Atari: NormalizeObservation sits *before* FrameStack, so
        # each new frame is normalized once with the statistics of its time and
        # the stack holds frames normalized at different times.
        return self.cfg.get("obs_norm_mode", "standard") == "frame_then_stack"

    @property
    def gym_obs_norm(self) -> bool:
        return self.cfg.get("obs_norm_mode", "standard") == "gym"

    def _norm_obs(self, state, raw, is_reset=False):
        state, obs = self._norm_obs_unclipped(state, raw, is_reset)
        if self.obs_clip is not None:
            obs = jnp.clip(obs, -self.obs_clip, self.obs_clip)
        return state, obs

    def _norm_obs_unclipped(self, state, raw, is_reset=False):
        raw = jnp.asarray(raw, self.dtype)
        if not self.normalize_obs:
            return state, raw
        if self.gym_obs_norm:
            stats, obs = N.gym_obs_norm_step(state["obs_norm"], raw)
            return dict(state, obs_norm=stats), obs
        if self.frame_then_stack:
            stats, frame = N.obs_norm_step(state["obs_norm"], raw[-1], None)
            if is_reset:
                frames = jnp.broadcast_to(frame, raw.shape)
            else:
                frames = jnp.concatenate([state["frames"][1:], frame[None]])
            return dict(state, obs_norm=stats, frames=frames), frames
        stats, obs = N.obs_norm_step(state["obs_norm"], raw, self.obs_axis)
        state = dict(state, obs_norm=stats)
        return state, obs

    def reset_obs(self, state, raw_obs):
        state, obs = self._norm_obs(state, raw_obs, is_reset=True)
        if self.time_feature:
            state = dict(state, epi_time=jnp.asarray(-0.5, self.dtype))
            obs = jnp.concatenate([obs, jnp.full((1,), -0.5, self.dtype)])
        return state, obs

    def observe(self, state, raw_obs, reward, terminated, truncated):
        done = jnp.logical_or(terminated, truncated)
        # 2024 wrapper order: ScaleReward (inner) -> NormalizeObservation -> AddTimeInfo
        if self.reward_scaling == "gym":
            rs, reward = N.gym_reward_step(state["rew_scale"], reward, terminated, self.gamma)
            state = dict(state, rew_scale=rs)
        elif self.reward_scaling is not None:
            trace_done = done if self.cfg.get("reward_reset_on_truncation", True) else terminated
            rs, reward = N.reward_scale_step(state["rew_scale"], reward, trace_done, self.gamma, self.reward_scaling)
            state = dict(state, rew_scale=rs)
        else:
            reward = jnp.asarray(reward, self.dtype)
        if self.reward_clip is not None:
            reward = jnp.clip(reward, -self.reward_clip, self.reward_clip)
        state, obs = self._norm_obs(state, raw_obs)
        if self.time_feature:
            t = state["epi_time"]
            obs = jnp.concatenate([obs, t[None]])
            state = dict(state, epi_time=t + 1.0 / self.spec.time_limit)
        return state, obs, reward

    def reward_std(self, state):
        """Current σ_r of the "2024"/"2026" reward scaler (1 when scaling is off)."""
        if self.reward_scaling in ("2024", "2026"):
            return jnp.sqrt(N.meanstd_var(state["rew_scale"].stats) + 1e-8)
        return jnp.ones((), self.dtype)

    # Static helpers -------------------------------------------------------------
    @property
    def bootstrap_on_truncation(self) -> bool:
        return bool(self.cfg.get("bootstrap_on_truncation", True))

    def continuation(self, terminated, truncated):
        """1 - done, where 'done' includes truncation only for the 2024 behaviour."""
        if self.bootstrap_on_truncation:
            stop = terminated
        else:
            stop = jnp.logical_or(terminated, truncated)
        return 1.0 - jnp.asarray(stop, self.dtype)
