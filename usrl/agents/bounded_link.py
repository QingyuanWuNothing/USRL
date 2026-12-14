"""Bounded-link critics: two NEW, UNVALIDATED ways to give a categorical critic
multi-step credit.  (The third arm, logistic TD(λ), is ``value_link: logistic`` on
``stream_q``; see core/signals.py.)

``stream_q_c51aux``   Stream Q(λ) whose scalar head acts and is traced, plus an untraced
                      one-step C51 head on the same torso (an auxiliary loss).
``shift_c51``         Budgeted shift-trace C51(λ): the full one-step cross-entropy at the
                      current state, and ONE eligibility trace that shifts the mean of
                      past predictions.

Shift-trace C51(λ), with atoms b_1 < ... < b_K of spacing D, p = softmax(l_a(s)), the
projected one-step target m (stop-gradient) and the mean error δ = Σ_k b_k (m_k - p_k)::

    (S m)_k = (m_{k-1} - m_{k+1}) / 2D        with m_0 := -m_1, m_{K+1} := -m_K
    e   = ∇_θ Σ_k (S m)_k l_{a,k}(s)          one more pullback of the same forward pass
    ψ   = clip(δ, -c_s·D, c_s·D)              shift_clip c_s
    u   = ψ · ρ·γλ · z  -  ∇_θ L              traced shift for past states, untraced CE now
    z   ← ρ·γλ · (1 - |ψ| / (B·D)) · z + e    shift_budget B >= c_s

``S m`` is the symmetric derivative of the C51 projection with respect to a rigid shift
of a distribution that sits on the atoms.  The budget makes the total absolute shift
credited to one visit at most γλ·B·D.  λ = 0 or c_s = 0 is ``stream_c51`` exactly.

Known weaknesses (measured in tests/test_bounded_link.py): the implied target
m + E·(S m) is not a distribution (it has negative entries); the speed-up over C51(0)
depends on the reward sitting at the edge of the support; for a target between atoms
S m is not the derivative of the projection.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import nets
from ..config import num
from ..core.agent import Signal, Term, register_agent
from ..core.operator import PRESETS, from_preset
from .q import StreamC51, StreamQ, c51_project

tmap = jax.tree_util.tree_map


def shift_direction(m, dz):
    """S m: the symmetric derivative, with respect to a rigid shift of the support, of
    the C51 projection of a distribution ``m`` that sits on atoms of spacing ``dz``.
    Mass at the two end atoms cannot move outward.  Σ_k (S m)_k = 0 and
    Σ_k b_k (S m)_k = 1 - (m_1 + m_K)/2."""
    left = jnp.concatenate([-m[:1], m[:-1]])     # m_{k-1}, with m_0 := -m_1
    right = jnp.concatenate([m[1:], -m[-1:]])    # m_{k+1}, with m_{K+1} := -m_K
    return (left - right) / (2.0 * dz)


def _is_number(x) -> bool:
    return not hasattr(x, "aval")


@register_agent("stream_q_c51aux")
class StreamQC51Aux(StreamQ):
    """Stream Q(λ) with an auxiliary one-step C51 head.  The net has two heads on one
    torso: the scalar action values (which act, bootstrap and are traced, exactly as in
    ``stream_q``) and A×K logits trained by the one-step cross-entropy to the projected
    target at a* = the scalar head's greedy action at s′ (a′ for ``backup: sampled``).

    The auxiliary gradient never enters the trace.  How it reaches the parameters:

    * ``aux_mode: separate`` (default): a second operator on the same parameters
      (``aux_optimizer``, default ``adam``, forced to λ = 0), stepped after the traced one;
      both gradients are taken at the pre-update parameters.  The operator's ``extra``
      slot is not used because it bypasses the ERROR stage and the ObGD bound (under
      ``obgd`` the cross-entropy gradient would be applied at lr = 1) and it enters the
      OUTER statistic, so the auxiliary gradient would shrink the traced step on the
      shared torso under ``streaming_v3``.  Under Adam the gradient's scale is normalized
      away, so the strength of the auxiliary task is ``aux_optimizer_kwargs.lr``;
      ``aux_weight`` only matters through Adam's ε, and 0 switches the task off.
    * ``aux_mode: extra``: ``-aux_weight·∇L`` in the traced operator's ``extra`` slot
      (kept for the ablation; see the caveats above).  It is rejected when the traced
      operator has an INNER stage (e.g. ``fsd``): that stage's per-weight scale is built
      from the scalar head's gradient only, so it is zero on the auxiliary head and the
      head would never learn.

    Initialization: the torso and the scalar head are initialized exactly as ``stream_q``
    initializes them from the same key (same sparsity budget), so ``aux_weight: 0``
    reproduces ``stream_q`` from ``init`` onwards.  The auxiliary head keeps the weights
    the joint two-head initialization gives it.
    """

    def __init__(self, cfg, spec):
        self.n_atoms = int(cfg.get("n_atoms", 51))
        self.v_min, self.v_max = num(cfg.get("v_min", -10.0)), num(cfg.get("v_max", 10.0))
        self.aux_weight = num(cfg.get("aux_weight", 1.0))
        self.aux_mode = cfg.get("aux_mode", "separate")
        if self.aux_mode not in ("separate", "extra"):
            raise ValueError(f"unknown aux_mode {self.aux_mode!r}")
        if self.aux_mode == "extra":
            name = cfg.get("q_optimizer", cfg.get("optimizer", "streaming_v3"))
            kw = {**cfg.get("optimizer_kwargs", {}), **cfg.get("q_optimizer_kwargs", {})}
            if kw.get("inner", PRESETS.get(name, {}).get("inner")) is not None:
                raise ValueError(
                    f"aux_mode 'extra' cannot be used with optimizer {name!r}: its INNER scale is built from "
                    "the scalar head's gradient and is zero on the auxiliary head, which would never learn; "
                    "use aux_mode 'separate'")
        super().__init__(cfg, spec)
        self._scalar_ref = StreamQ(cfg, spec)   # only its init is used
        self.atoms = jnp.linspace(self.v_min, self.v_max, self.n_atoms, dtype=self.dtype)
        if self.aux_mode == "separate":
            kw = {**cfg.get("aux_optimizer_kwargs", {}), "lamda": 0.0}
            self.aux_op = from_preset(cfg.get("aux_optimizer", "adam"), defaults={"gamma": self.gamma}, **kw)

    def q_heads(self):
        return [self.spec.n_actions, self.spec.n_actions * self.n_atoms]

    def init_learner(self, key):
        state = super().init_learner(key)
        ref = self._scalar_ref.init_learner(key)["q"]   # stream_q's torso and scalar head
        q = {"torso": ref["torso"], "heads": [ref["heads"][0], state["q"]["heads"][1]]}
        state = dict(state, q=q, q_opt=self.ops["q"].init(q))
        if self.aux_mode == "separate":
            state = dict(state, q_aux_opt=self.aux_op.init(q))
        return state

    def aux_logits(self, params, obs):
        return nets.net_apply(self.nets["q"], params, obs)[1].reshape(self.spec.n_actions, self.n_atoms)

    def aux_loss(self, params, tr, a2):
        """One-step C51 cross-entropy of the auxiliary head and its gradient."""
        a_star = a2 if self.backup == "sampled" else jnp.argmax(self.q(params, tr.s2))
        next_probs = jax.nn.softmax(self.aux_logits(params, tr.s2)[a_star])
        target = c51_project(next_probs, tr.r, self.gamma * tr.cont, self.atoms, self.v_min, self.v_max)
        target = jax.lax.stop_gradient(target)
        return jax.value_and_grad(lambda p: -jnp.sum(target * jax.nn.log_softmax(self.aux_logits(p, tr.s)[tr.a])))(params)

    def signal(self, state, tr, a2, key):
        state, sig = super().signal(state, tr, a2, key)
        loss, g_aux = self.aux_loss(state["q"], tr, a2)
        return state, sig._replace(aux=(sig.aux, g_aux, loss))

    def terms(self, state, tr, sig, key):
        grad, g_aux, loss = sig.aux
        info = {"aux_loss": loss.astype(jnp.float32)}
        w = jnp.asarray(self.aux_weight, self.dtype)
        if self.aux_mode == "extra":
            extra = tmap(lambda g: -w.astype(g.dtype) * g, g_aux)
            return state, {"q": Term(grad, sig.delta, sig.reset, sig.rho, extra)}, info
        return state, {"q": Term(grad, sig.delta, sig.reset, sig.rho), "q_aux": Term(g_aux, -w)}, info

    def apply(self, state, terms):
        terms = dict(terms)
        aux = terms.pop("q_aux", None)
        state, info = super().apply(state, terms)
        if aux is not None:   # second operator on the same parameters; it keeps no trace
            params, opt, i = self.aux_op.update(state["q_aux_opt"], state["q"], aux.grad, aux.delta)
            state = dict(state, q=params, q_aux_opt=opt)
            info["q_aux_step_size"] = i["step_size"]
        return state, info


@register_agent("shift_c51")
class ShiftC51(StreamC51):
    """Budgeted shift-trace C51(λ) (see the module docstring).  Config, on top of
    ``stream_c51``: ``lamda``, ``shift_clip`` (c_s, in atom spacings), ``shift_budget``
    (B, in atom spacings; ``.inf`` removes the budget), and ``trace_cut`` / ``act_first``
    as in ``stream_q`` (Watkins's cut).  ``lamda`` is passed to the operator explicitly
    because the ``adam`` preset fixes λ = 0."""

    def __init__(self, cfg, spec):
        super().__init__(cfg, spec)
        self.shift_clip = num(cfg.get("shift_clip", 1.0))
        self.shift_budget = num(cfg.get("shift_budget", 5.0))
        if self.n_atoms < 2:
            raise ValueError("shift_c51 needs at least two atoms")
        if _is_number(self.shift_clip) and _is_number(self.shift_budget):
            if self.shift_clip < 0 or self.shift_budget <= 0 or self.shift_budget < self.shift_clip:
                raise ValueError("shift_c51 needs shift_clip >= 0 and shift_budget >= max(shift_clip, a positive number)")
        self.dz = (self.v_max - self.v_min) / (self.n_atoms - 1)

    def make_op(self, name, default="streaming_v3", **fixed):
        return super().make_op(name, default, **{"lamda": num(self.cfg.get("lamda", 0.8)), **fixed})

    def target(self, params, r, s2, cont):
        """The projected one-step target m (stream_c51's), with online parameters."""
        nl = self.logits(params, s2)
        a_star = jnp.argmax(jax.nn.softmax(nl) @ self.atoms)
        target = c51_project(jax.nn.softmax(nl[a_star]), r, self.gamma * cont, self.atoms, self.v_min, self.v_max)
        return jax.lax.stop_gradient(target)

    def signal(self, state, tr, a2, key):
        params = state["q"]
        target = self.target(params, tr.r, tr.s2, tr.cont)

        def cross_entropy(logit):
            logp = jax.nn.log_softmax(logit)
            return -jnp.sum(target * logp), jnp.exp(logp) @ self.atoms

        # one forward pass at s, two pullbacks: the cross-entropy and the shift direction
        logit, pullback = jax.vjp(lambda p: self.logits(p, tr.s)[tr.a], params)
        (loss, q_sa), cotangent = jax.value_and_grad(cross_entropy, has_aux=True)(logit)
        (g_loss,) = pullback(cotangent)
        (e,) = pullback(shift_direction(target, self.dz).astype(logit.dtype))
        delta = target @ self.atoms - q_sa
        bound = self.shift_clip * self.dz
        psi = jnp.clip(delta, -bound, bound)

        cut = state["last_nongreedy"]
        reset, rho = tr.done, 1.0
        if self.trace_cut == "after":
            reset = jnp.logical_or(tr.done, cut)
        elif self.trace_cut == "before":
            rho = 1.0 - cut.astype(self.dtype)
        aux = {"g_loss": g_loss, "e": e, "psi": psi, "mean_td": delta}
        return state, Signal(loss, q_sa, reset, rho, aux)

    def terms(self, state, tr, sig, key):
        a = sig.aux
        psi = a["psi"].astype(self.dtype)
        past = 1.0 - jnp.abs(psi) / (self.shift_budget * self.dz)     # error-dependent trace decay
        extra = tmap(lambda g: -g, a["g_loss"])
        info = {"mean_td": a["mean_td"].astype(jnp.float32),
                "shift_bind": (jnp.abs(a["mean_td"]) >= self.shift_clip * self.dz).astype(jnp.float32),
                "shift_decay": past.astype(jnp.float32)}
        return state, {"q": Term(a["e"], psi, sig.reset, sig.rho, extra, past)}, info
