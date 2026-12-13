"""Gradient-TD critics: a helper network h(s[,a]) ≈ E[δ | s, a] corrects the TD update.

* ``stream_qrc``: Watkins QRC(λ) / QC(λ) (Elelimy et al., arXiv 2507.09087, Alg. 4;
  code esraaelelimy/gtd_algos ``qrc.py``) and, with ``step_rule: fsd``, QRC(λ)-FSD
  (Elelimy & White, arXiv 2611.29178, Alg. 6).  A ``stream_q`` whose critic step is
  replaced.
* ``stream_arc``: ARC(λ)-FSD (Alg. 4).  A ``stream_ac`` whose critic step is replaced.

The plain-TD versions (Q(λ)-FSD, AC(λ)-FSD) need no helper and are ``stream_q`` /
``stream_ac`` with ``optimizer: fsd``.

This is the one family whose critic does not go through the update operator: the
correction couples two traces and the gradient of the bootstrap target.  With the
per-parameter step-size vector v̂ (a constant α for ``step_rule: sgd``; the FSD
preconditioner α / sqrt(m̂/(1-β^t) + ε) otherwise, 0 where m̂ = 0)::

    z   <- ρ γλ z   + v̂ ⊙ ∇f                f = q(S,A) or v(S)
    z^h <- ρ γλ z^h + h v̂
    w   <- w + δ z - z^h ⊙ ∇δ - h v̂ ⊙ ∇f      (TDC correction)
    z^η <- ρ γλ z^η + v̂^h ⊙ ∇h
    η   <- η + δ z^η - v̂^h h ∇h - reg

where ∇δ is the gradient of the whole TD error (it flows through the bootstrap target, as
in the official code) and ``reg`` is β v̂^h ⊙ η (``weights``: QRC's weight decay) or
β v̂^h h ∇h (``output``: FSD's output regularizer).  The trace-cut rule (ρ, reset) is
the base agent's.  The FSD moments are never reset.

Config: ``step_rule`` ("sgd" | "fsd"), ``lr``, ``h_lr``, ``fsd_beta``/``fsd_eps``, ``reg``,
``beta_reg`` (0 gives QC(λ)), plus the base agent's keys.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..core.agent import register_agent
from .actor_critic import StreamAC
from .q import StreamQ
from ..config import num

tmap = jax.tree_util.tree_map


def _zeros(tree):
    return tmap(jnp.zeros_like, tree)


def step_sizes(rule, m, grad, t, alpha, beta, eps):
    """Per-parameter step sizes v̂ and the new second-moment state ``m``."""
    if rule == "sgd":
        return m, tmap(lambda g: jnp.full_like(g, alpha), grad)
    if rule == "fsd":
        m = tmap(lambda m, g: beta * m + (1.0 - beta) * jnp.square(g), m, grad)
        bc = 1.0 - jnp.power(jnp.float32(beta), t.astype(jnp.float32))
        vhat = tmap(lambda m: jnp.where(m == 0, 0.0, alpha / jnp.sqrt(m / bc.astype(m.dtype) + eps)).astype(m.dtype), m)
        return m, vhat
    raise ValueError(f"unknown step_rule {rule!r}")


class GTDCritic:
    """Mixin: replaces the critic's operator step by the gradient-TD step above."""

    def __init__(self, cfg, spec):
        super().__init__(cfg, spec)
        c = self.critic
        if self.contraction:
            raise ValueError("contraction_log / governor are not supported by the gradient-TD critics")
        self.add("h", self.nets[c])
        del self.ops[c]
        self.step_rule = cfg.get("step_rule", "sgd")
        self.lr = num(cfg.get("lr", 1e-4))
        self.h_lr = num(cfg.get("h_lr", 1e-5))
        self.fsd_beta = num(cfg.get("fsd_beta", 0.999))
        self.fsd_eps = num(cfg.get("fsd_eps", 1e-8))
        self.reg = cfg.get("reg", "weights")
        self.beta_reg = num(cfg.get("beta_reg", 1.0))
        self.gl = self.gamma * num(cfg.get("lamda", 0.8))
        if self.reg not in ("weights", "output"):
            raise ValueError(f"unknown reg {self.reg!r}")

    def init_extra(self, state):
        state = super().init_extra(state)
        w, h = state[self.critic], state["h"]
        return dict(state, z=_zeros(w), m=_zeros(w), fsd_t=jnp.zeros((), jnp.int32), zh=_zeros(w), ze=_zeros(h), mh=_zeros(h))

    def learn(self, state, tr, sig, key):
        c = self.critic
        state, terms, info = self.terms(state, tr, sig, key)
        terms.pop(c)
        state, op_info = self.apply(state, terms)   # the actor, if any
        td = lambda p: tr.r + self.gamma * tr.cont * self.bootstrap(p, tr) - self.predict(p, tr)
        delta, gdelta = jax.value_and_grad(td)(state[c])
        H, gH = jax.value_and_grad(self.predict)(state["h"], tr)
        state = self._gtd_step(state, delta, gdelta, sig.aux, jax.lax.stop_gradient(H), gH, sig.rho, sig.reset)
        return state, {**info, **op_info, "h": H.astype(jnp.float32)}

    def _gtd_step(self, st, delta, gdelta, g, H, gH, rho, reset):
        c = self.critic
        w, h = st[c], st["h"]
        t = st["fsd_t"] + 1
        m, vq = step_sizes(self.step_rule, st["m"], g, t, self.lr, self.fsd_beta, self.fsd_eps)
        decay = rho * self.gl
        z = tmap(lambda z, v, g: decay * z + v * g, st["z"], vq, g)
        zh = tmap(lambda zh, v: decay * zh + H * v, st["zh"], vq)
        w = tmap(lambda p, z, zh, gd, v, g: p + delta * z - zh * gd - H * v * g, w, z, zh, gdelta, vq, g)
        mh, vh = step_sizes(self.step_rule, st["mh"], gH, t, self.h_lr, self.fsd_beta, self.fsd_eps)
        ze = tmap(lambda ze, v, gh: decay * ze + v * gh, st["ze"], vh, gH)
        if self.reg == "weights":
            reg = tmap(lambda v, p: self.beta_reg * v * p, vh, h)
        else:
            reg = tmap(lambda v, gh: self.beta_reg * H * v * gh, vh, gH)
        h = tmap(lambda p, ze, v, gh, rg: p + delta * ze - H * v * gh - rg, h, ze, vh, gH, reg)
        clear = lambda tree: tmap(lambda x: jnp.where(reset, 0.0, x).astype(x.dtype), tree)
        return dict(st, **{c: w}, h=h, m=m, mh=mh, fsd_t=t, z=clear(z), zh=clear(zh), ze=clear(ze))


@register_agent("stream_qrc")
class StreamQRC(GTDCritic, StreamQ):
    pass


@register_agent("stream_arc")
class StreamARC(GTDCritic, StreamAC):
    pass
