"""Actor-critic with a state-value critic and a likelihood-ratio actor.

``stream_ac`` covers Stream AC(λ) (stream-x 2024 and 2026, discrete and Gaussian),
classic AC(λ) / one-step AC, Intentional AC, AC(λ)-FSD, and the differential and PopArt
variants.  One TD error δ = r + γ v(s′) - v(s) drives both estimators; the next action
is sampled after the update.

* ``entropy_coeff`` and ``entropy``:
  "trace" (stream-x): the actor's direction is ∇[log π(a|s) + c · sign(δ) · H(π(·|s))];
  the sign makes the entropy term always push entropy up, since the update is δ z.
  "ema" (FSD): the trace holds ∇log π only; c times an EMA (rate ``entropy_beta``, no
  bias correction) of ∇H is added to the update directly.
* ``optimizer`` / ``pi_optimizer`` / ``v_optimizer`` (+ ``_kwargs``): update operators.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .. import nets
from ..config import num
from ..core import signals as S
from ..core.agent import Agent, Signal, Term, register_agent

LOG_2PI = math.log(2 * math.pi)
tmap = jax.tree_util.tree_map


def gauss_logp(x, mu, std):
    return jnp.sum(-0.5 * jnp.square((x - mu) / std) - jnp.log(std) - 0.5 * LOG_2PI)


def gauss_entropy(std):
    return jnp.sum(0.5 + 0.5 * LOG_2PI + jnp.log(std))


@register_agent("stream_ac")
class StreamAC(Agent):
    critic = "v"

    def __init__(self, cfg, spec):
        super().__init__(cfg, spec)
        self.discrete = spec.action_kind == "discrete"
        self.entropy_coeff = num(cfg.get("entropy_coeff", 0.01))
        self.entropy_mode = cfg.get("entropy", "trace")
        self.entropy_beta = num(cfg.get("entropy_beta", 0.9))
        if self.entropy_mode not in ("trace", "ema"):
            raise ValueError(f"unknown entropy mode {self.entropy_mode!r}")
        heads = [spec.n_actions] if self.discrete else [spec.action_dim, spec.action_dim]
        self.add("pi", self.make_net(heads), self.make_op("pi"))
        self.add("v", self.make_net([1]), self.make_op("v"))
        self.true_online   # raises here if the correction is combined with an unsupported value map

    def init_extra(self, state):
        if self.entropy_mode == "ema":
            state = dict(state, ent_ema=tmap(jnp.zeros_like, state["pi"]))
        if self.true_online:   # last step's pre-update v(s′), and whether it may be used
            state = dict(state, v_fold=jnp.zeros((), self.dtype), v_fold_ok=jnp.zeros((), bool))
        return state

    # ---- estimators ------------------------------------------------------------
    def dist(self, pi, obs):
        out = nets.net_apply(self.nets["pi"], pi, obs)
        if self.discrete:
            return jax.nn.log_softmax(out[0])
        return out[0], jax.nn.softplus(out[1])

    def logp(self, pi, obs, a):
        d = self.dist(pi, obs)
        return d[a] if self.discrete else gauss_logp(a, *d)

    def entropy(self, pi, obs):
        d = self.dist(pi, obs)
        return -jnp.sum(jnp.exp(d) * d) if self.discrete else gauss_entropy(d[1])

    def v(self, params, obs):
        return nets.net_apply(self.nets["v"], params, obs)[0][0]

    def predict(self, params, tr):
        return self.v(params, tr.s)

    def bootstrap(self, params, tr):
        return self.v(params, tr.s2)

    # ---- 4 behaviour -------------------------------------------------------------
    def act(self, state, obs, key):
        d = self.dist(state["pi"], obs)
        if self.discrete:
            return state, jax.random.categorical(key, d).astype(jnp.int32)
        mu, std = d
        return state, mu + std * jax.random.normal(key, mu.shape, mu.dtype)

    # ---- 1 signal ----------------------------------------------------------------
    def signal(self, state, tr, a2, key):
        if self.true_online:
            def boot(p):
                b = self.bootstrap(p, tr)
                return b, b

            state, delta, value, grad, v2 = S.td_error(self, state, "v", tr, lambda p: self.predict(p, tr), boot, has_aux=True)
            state, dv = self.true_online_corr(state, value, state["v_fold"], True, v2, ~tr.done)
            return state, Signal(delta, value, tr.done, 1.0, grad, dv)
        state, delta, value, grad = S.td_error(
            self, state, "v", tr, lambda p: self.predict(p, tr), lambda p: self.bootstrap(p, tr))
        return state, Signal(delta, value, tr.done, 1.0, grad)

    # ---- 2 terms -----------------------------------------------------------------
    def terms(self, state, tr, sig, key):
        delta, pi = sig.delta, state["pi"]
        if self.entropy_mode == "trace":
            sgn = jnp.sign(delta)

            def objective(p):
                ent = self.entropy(p, tr.s)
                return self.logp(p, tr.s, tr.a) + self.entropy_coeff * ent * sgn, ent

            (_, ent), g_pi = jax.value_and_grad(objective, has_aux=True)(pi)
            extra = None
        else:
            g_pi = jax.grad(self.logp)(pi, tr.s, tr.a)
            ent, g_ent = jax.value_and_grad(self.entropy)(pi, tr.s)
            if self.discrete:
                # Keep XLA from fusing both categorical gradient graphs into the FSD update.
                g_pi, g_ent = jax.lax.optimization_barrier((g_pi, g_ent))
            ema = tmap(lambda m, g: self.entropy_beta * m + (1.0 - self.entropy_beta) * g, state["ent_ema"], g_ent)
            state = dict(state, ent_ema=ema)
            extra = tmap(lambda m: self.entropy_coeff * m, ema)
        terms = {"pi": Term(g_pi, delta, sig.reset, 1.0, extra), "v": Term(sig.aux, delta, sig.reset, corr=sig.corr)}
        return state, terms, {"entropy": ent.astype(jnp.float32)}
