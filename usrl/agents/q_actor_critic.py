"""Actor-critics with an action-value critic and a reparameterized actor (continuous
actions; no target networks, no replay).

All three share one shape: the critic learns from the soft TD error

    δ = r + γ·c·(Q(s′, a′) - α log π(a′|s′)) - Q(s, a),    a′ ~ π(·|s′)

and the actor ascends Q(s, ã) - α log π(ã|s) through a reparameterized ã, with a unit
signal and no trace.  They differ in the policy parameterization, in which action is
executed next, and in the operators:

* ``stream_rac``  Stream-RAC (stream-x v3).  α = ``entropy_coeff`` / action_dim.  The a′
  sampled for the target is executed next.  Both estimators use the 2026 optimizer.
* ``avg``         Action Value Gradient (Vasan et al., NeurIPS 2024; gauthamvasan/avg).
  The actor reuses the stored noise of the executed action; δ is divided by a running
  scale σ_δ; penultimate normalization; orthogonal init; Adam for both.
* ``s2ac``        S2AC and SDAC (De Monte et al., arXiv 2603.08588).  ObGD critic with a
  trace, Adam actor; α = α0 / σ_r.  ``variant: sdac`` is the deterministic (TD3-like) form.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .. import nets
from ..config import num
from ..core import signals as S
from ..core.agent import Agent, Signal, Term, register_agent
from .actor_critic import gauss_logp


def tanh_log_det(u):
    return jnp.sum(2.0 * (math.log(2.0) - u - jax.nn.softplus(-2.0 * u)))


class QActorCritic(Agent):
    """Shared pieces: estimators ``pi`` and ``q`` (on concat(s, a)), the soft TD error."""

    critic = "q"
    default_hidden = (256, 256)
    pi_default_op = "streaming_v3"
    q_default_op = "streaming_v3"

    def __init__(self, cfg, spec, pi_heads=2):
        super().__init__(cfg, spec)
        if spec.action_kind != "continuous":
            raise ValueError(f"{type(self).__name__} needs a continuous action space")
        n, obs_dim = spec.action_dim, int(math.prod(self.net_obs_shape))
        self.add("pi", self.make_net([n] * pi_heads, (obs_dim,), "mlp", self.default_hidden),
                 self.make_op("pi", self.pi_default_op, lamda=0.0))
        self.add("q", self.make_net([1], (obs_dim + n,), "mlp", self.default_hidden), self.make_op("q", self.q_default_op))

    def q(self, qp, obs, a):
        return nets.net_apply(self.nets["q"], qp, jnp.concatenate([obs.reshape(-1), a]))[0][0]

    def soft_td(self, state, tr, a, a2, logp2, alpha):
        """td_error with the soft sampled backup."""
        return S.td_error(self, state, "q", tr, lambda p: self.q(p, tr.s, a),
                          lambda p: self.q(p, tr.s2, a2) - alpha * logp2)

    def actor_term(self, state, objective):
        """Ascend ``objective(pi_params)`` with a unit signal and no trace."""
        return Term(jax.grad(objective)(state["pi"]), jnp.ones((), self.dtype), True)


@register_agent("stream_rac")
class StreamRAC(QActorCritic):
    """Config: ``entropy_coeff``, ``hidden``, ``init``/``sparsity``, ``pi_optimizer_kwargs``,
    ``q_optimizer_kwargs``."""

    act_first = True   # the action sampled for the target is the one executed

    def __init__(self, cfg, spec):
        super().__init__(cfg, spec)
        self.alpha = num(cfg.get("entropy_coeff", 0.025)) / spec.action_dim

    def sample(self, pi, obs, key):
        mu, pre_std = nets.net_apply(self.nets["pi"], pi, obs)
        std = jax.nn.softplus(pre_std)
        u = mu + std * jax.random.normal(key, mu.shape, mu.dtype)
        return jnp.tanh(u), gauss_logp(u, mu, std) - tanh_log_det(u)

    def act(self, state, obs, key):
        return state, self.sample(state["pi"], obs, key)[0]

    def next_action(self, state, tr, key):
        return state, jax.lax.stop_gradient(self.sample(state["pi"], tr.s2, jax.random.split(key)[0])[0])

    def signal(self, state, tr, a2, key):
        a2, logp2 = self.sample(state["pi"], tr.s2, jax.random.split(key)[0])   # the same draw as next_action
        state, delta, value, grad = self.soft_td(state, tr, tr.a, a2, logp2, self.alpha)
        return state, Signal(delta, value, tr.done, 1.0, grad)

    def terms(self, state, tr, sig, key):
        def objective(p):
            a_p, logp_p = self.sample(p, tr.s, jax.random.split(key)[1])
            return self.q(state["q"], tr.s, a_p) - self.alpha * logp_p

        return state, {"pi": self.actor_term(state, objective), "q": Term(sig.aux, sig.delta, sig.reset)}, {}


def _stat_init(dtype):
    z = jnp.zeros((), dtype)
    return {"n": z, "mean": z, "m2": z}


def _stat_push(st, x, on=True):
    n = st["n"] + 1.0
    d = x - st["mean"]
    mean = st["mean"] + d / n
    new = {"n": n, "mean": mean, "m2": st["m2"] + d * (x - mean)}
    return jax.tree_util.tree_map(lambda a, b: jnp.where(on, a, b), new, st)


def _stat_var(st):
    return jnp.where(st["n"] > 0, st["m2"] / jnp.maximum(st["n"], 1.0), 0.0)


@register_agent("avg")
class AVG(QActorCritic):
    """Config: ``entropy_coeff`` (η), ``pnorm``, ``scaled_td``, ``hidden``,
    ``pi_optimizer_kwargs`` / ``q_optimizer_kwargs`` (Adam: lr, momentum, outer.beta/eps).

    * Policy heads μ and "log_std" (clamped to [-20, 2]).  The code builds
      ``MultivariateNormal(μ, diag(exp(log_std)))`` whose second argument is the
      covariance, so std = exp(log_std / 2); reproduced.
    * Critic loss ((target - Q)/σ_δ)², i.e. the signal 2δ/σ_δ².  σ_δ (``td_error_scaler.py``)
      comes from population statistics of r_ent = R - η log π (every step), of
      γ_i ∈ {γ, 0} (0 at termination) and of G² (G = Σ r_ent over the episode, pushed at
      termination only): var = max(Var[r_ent] + Var[γ_i]·Mean[G²], 1e-4); σ_δ = 1 while
      var <= 0.01 and no episode has terminated, else sqrt(var).
    """

    pi_default_op = q_default_op = "adam"

    def __init__(self, cfg, spec):
        cfg = dict(cfg)
        for k, v in dict(obs_norm_mode="gym", reward_scaling=None, init="orthogonal", layer_norm=False).items():
            cfg.setdefault(k, v)
        super().__init__(cfg, spec)
        self.eta = num(cfg.get("entropy_coeff", 0.07))
        self.pnorm = bool(cfg.get("pnorm", True))
        self.scaled_td = bool(cfg.get("scaled_td", True))

    def init_extra(self, state):
        stat = _stat_init(self.dtype)
        return dict(state, noise=jnp.zeros((self.spec.action_dim,), self.dtype), r_stat=stat, g_stat=stat,
                    G2_stat=stat, G=jnp.zeros((), self.dtype))

    def _features(self, name, p, x):
        h = nets.torso_apply(self.nets[name], p, x)
        return h / jnp.linalg.norm(h) if self.pnorm else h

    def policy(self, pi, obs, noise):
        h = self._features("pi", pi, obs.reshape(-1))
        mu = h @ pi["heads"][0]["w"].T + pi["heads"][0]["b"]
        log_var = jnp.clip(h @ pi["heads"][1]["w"].T + pi["heads"][1]["b"], -20.0, 2.0)
        std = jnp.exp(0.5 * log_var)
        u = mu + std * noise
        return jnp.tanh(u), gauss_logp(u, mu, std) - tanh_log_det(u)

    def q(self, qp, obs, a):
        h = self._features("q", qp, jnp.concatenate([obs.reshape(-1), a]))
        return (h @ qp["heads"][0]["w"].T + qp["heads"][0]["b"])[0]

    def act(self, state, obs, key):
        noise = jax.random.normal(key, (self.spec.action_dim,), self.dtype)
        return dict(state, noise=noise), self.policy(state["pi"], obs, noise)[0]

    def next_action(self, state, tr, key):
        return self.act(state, tr.s2, jax.random.split(key)[1])

    def _sigma(self, st):
        var = jnp.maximum(_stat_var(st["r_stat"]) + _stat_var(st["g_stat"]) * st["G2_stat"]["mean"], 1e-4)
        return jnp.where(jnp.logical_and(var <= 0.01, st["G2_stat"]["n"] == 0), 1.0, jnp.sqrt(var))

    def signal(self, state, tr, a2, key):
        term = jnp.asarray(tr.terminated)
        a, lp = jax.lax.stop_gradient(self.policy(state["pi"], tr.s, state["noise"]))   # the executed action
        r_ent = tr.r - self.eta * lp   # scaler statistics are pushed before σ_δ is read
        G = state["G"] + r_ent
        state = dict(
            state,
            r_stat=_stat_push(state["r_stat"], r_ent),
            g_stat=_stat_push(state["g_stat"], jnp.where(term, 0.0, self.gamma).astype(self.dtype)),
            G2_stat=_stat_push(state["G2_stat"], jnp.square(G), term),
            G=jnp.where(term, 0.0, G),
        )
        sigma = self._sigma(state) if self.scaled_td else jnp.ones((), self.dtype)
        noise2 = jax.random.normal(jax.random.split(key)[0], (self.spec.action_dim,), self.dtype)
        a2, lp2 = self.policy(state["pi"], tr.s2, noise2)
        state, delta, value, grad = self.soft_td(state, tr, a, a2, lp2, self.eta)
        return state, Signal(delta, value, tr.done, 1.0, {"grad": grad, "sigma": sigma, "logp": lp})

    def terms(self, state, tr, sig, key):
        sigma = sig.aux["sigma"]

        def objective(p):
            a_p, lp_p = self.policy(p, tr.s, state["noise"])
            return self.q(state["q"], tr.s, a_p) - self.eta * lp_p

        terms = {"pi": self.actor_term(state, objective),
                 "q": Term(sig.aux["grad"], 2.0 * sig.delta / jnp.square(sigma), sig.reset)}
        return state, terms, {"sigma_td": sigma.astype(jnp.float32), "entropy": (-sig.aux["logp"]).astype(jnp.float32)}


LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


@register_agent("s2ac")
class S2AC(QActorCritic):
    """Config: ``variant`` ("s2ac" | "sdac"), ``alpha0`` (S2AC), ``noise_std`` (SDAC),
    ``pi_optimizer_kwargs`` (Adam), ``q_optimizer_kwargs`` (ObGD), ``hidden``, ``init``.

    * S2AC: tanh-squashed Gaussian (log-std mapped to [-20, 2] by a tanh), fresh
      reparameterized ã for the actor, α = α0 / σ_r with σ_r the reward scaler's std.
    * SDAC: deterministic a = tanh(μ(s)); behaviour and target actions add N(0, σ²) noise
      and are clipped to [-1, 1]; the actor ascends Q(s, tanh(μ(s))).

    Actions in [-1, 1] are rescaled to the environment's bounds."""

    default_hidden = (128, 128)
    pi_default_op, q_default_op = "adam", "obgd"

    def __init__(self, cfg, spec):
        self.variant = cfg.get("variant", "s2ac")
        if self.variant not in ("s2ac", "sdac"):
            raise ValueError(f"unknown variant {self.variant!r}")
        super().__init__(cfg, spec, pi_heads=2 if self.variant == "s2ac" else 1)
        self.alpha0 = num(cfg.get("alpha0", 0.2))
        self.noise_std = num(cfg.get("noise_std", 0.2))
        low, high = jnp.asarray(spec.action_low, self.dtype), jnp.asarray(spec.action_high, self.dtype)
        self.scale, self.bias = (high - low) / 2.0, (high + low) / 2.0

    def sample(self, pi, obs, key):
        mu, h = nets.net_apply(self.nets["pi"], pi, obs.reshape(-1))
        std = jnp.exp(LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (jnp.tanh(h) + 1.0))
        u = mu + std * jax.random.normal(key, mu.shape, mu.dtype)
        return jnp.tanh(u), gauss_logp(u, mu, std) - tanh_log_det(u)

    def det(self, pi, obs):
        return jnp.tanh(nets.net_apply(self.nets["pi"], pi, obs.reshape(-1))[0])

    def noisy(self, pi, obs, key):
        a = self.det(pi, obs)
        return jnp.clip(a + self.noise_std * jax.random.normal(key, a.shape, a.dtype), -1.0, 1.0)

    def act(self, state, obs, key):
        a = self.sample(state["pi"], obs, key)[0] if self.variant == "s2ac" else self.noisy(state["pi"], obs, key)
        return state, a * self.scale + self.bias

    def next_action(self, state, tr, key):
        return self.act(state, tr.s2, jax.random.split(key, 3)[2])

    def signal(self, state, tr, a2, key):
        k = jax.random.split(key, 3)[0]
        a = jnp.clip((tr.a - self.bias) / self.scale, -1.0, 1.0)
        if self.variant == "s2ac":
            alpha = self.alpha0 / self.reward_std(state)
            a2, lp2 = self.sample(state["pi"], tr.s2, k)
        else:
            alpha, lp2 = jnp.zeros((), self.dtype), 0.0
            a2 = self.noisy(state["pi"], tr.s2, k)
        state, delta, value, grad = self.soft_td(state, tr, a, a2, lp2, alpha)
        return state, Signal(delta, value, tr.done, 1.0, {"grad": grad, "alpha": alpha})

    def terms(self, state, tr, sig, key):
        alpha = sig.aux["alpha"]

        def objective(p):
            if self.variant == "sdac":
                return self.q(state["q"], tr.s, self.det(p, tr.s))
            a_p, lp_p = self.sample(p, tr.s, jax.random.split(key, 3)[1])
            return self.q(state["q"], tr.s, a_p) - alpha * lp_p

        terms = {"pi": self.actor_term(state, objective), "q": Term(sig.aux["grad"], sig.delta, sig.reset)}
        return state, terms, {"alpha": jnp.asarray(alpha, jnp.float32)}
