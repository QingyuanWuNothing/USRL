"""Epsilon-directed SARSA(λ): a NEW, UNVALIDATED method (the redesign of idea "crossover-4"
after its GPU screen; see docs/unified_framework.md §2.6.1).

Stream SARSA(λ) with one change, in block 4 only: when the baseline's ε branch fires, the
exploratory action is argmax_a u(s, a) instead of a uniform draw (with probability
``directed_fraction``; otherwise the baseline's own uniform draw).  The greedy branch, the
ε schedule, q's learner and the reward scaler are those of ``stream_q`` with
``backup: sampled, trace_cut: none``.  With ``directed_fraction: 0`` the agent reproduces
``stream_q`` per seed, bit for bit; that identity is the method's control.

u is an *uncertainty value* that lives entirely on fixed features, away from the q network::

    o          the (normalised) observation the q network sees, flattened, dimension d_o
    ψ(o)       = cos(W o + c) / ‖cos(W o + c)‖,   W ~ N(0, 1/(ℓ² d_o)) ∈ R^{D×d_o},  c ~ U[0, 2π)^D
               drawn once from numpy's default_rng(rff_seed); never trained
    count      L_a⁻¹ ∈ R^{D×D} per action, I/λ0 at the start, Sherman-Morrison on ψ(s_t) for
               the action taken;  b(s, a) = sqrt(ψᵀ L_a⁻¹ ψ), read before the visit is counted
    u(s, a)    = u_init + w_a·ψ(s),  w = 0 at the start
    δ_u        = (1−γ_u)·sqrt(λ0)·b(s_t, a_t) + γ_u·c·u(s′, a′) − u(s_t, a_t)
    w         += u_lr · δ_u · z_u,   z_u ← γ_u·λ_u·z_u + onehot(a_t) ⊗ ψ(s_t)   (reset at an episode end)

a′ is the action executed next, so q and u are both on-policy SARSA(λ).  u and b never enter
δ_q or the reward scaler.  argmax u is scale-free, so there is no bonus coefficient to set
against q, and after the ε schedule has decayed the policy is the baseline's ε_end-greedy one.

Why this shape (CPU pilots only, see the docs): the predecessor ``optimistic_sarsa`` (a) ran
with ε = 0, which by itself reproduces its losses, (b) counted in the q network's last-layer
features, where the bonus carried no novelty information, and (c) added β·u to q in the
argmax, with no principled scale.

Config keys: ``directed_fraction`` (η, default 1), ``explore_score`` ("u" | "b"; "b" is the
no-propagation control: argmax of the local bonus), ``rff_dim`` (D = 128),
``rff_lengthscale`` (ℓ = 1), ``rff_seed`` (0), ``lam0`` (1), ``gamma_u`` (0.99), ``u_lamda``
(default ``lamda``), ``u_lr`` (0.1), ``u_init`` (1).  ``backup`` and ``trace_cut`` are forced
to ``sampled`` / ``none``.  Cost: O(A·D²) time and memory per step for the count.

Linear TD(λ) with a plain step size has no general bound; with unit-norm ψ the trace norm is
at most 1/(1 − γ_u·λ_u), and the constructor rejects u_lr above twice the inverse of that.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..config import num
from ..core.agent import Term, register_agent
from ..core.operator import from_preset
from .optimistic_sarsa import full_bonus, full_init, full_update, random_argmax
from .q import StreamQ

SCORES = ("u", "b")


def rff_matrix(dim: int, d_obs: int, lengthscale: float, seed: int):
    """The fixed projection (W, c) of the random Fourier features, as NumPy arrays."""
    rng = np.random.default_rng(int(seed))
    W = rng.normal(size=(dim, d_obs)) / (float(lengthscale) * np.sqrt(d_obs))
    return W, rng.uniform(0.0, 2.0 * np.pi, dim)


@register_agent("directed_sarsa")
class DirectedSarsa(StreamQ):
    def __init__(self, cfg, spec):
        cfg = {**cfg, "backup": "sampled", "trace_cut": "none"}
        super().__init__(cfg, spec)
        c = self.cfg
        self.eta = num(c.get("directed_fraction", 1.0))
        self.explore_score = c.get("explore_score", "u")
        if self.explore_score not in SCORES:
            raise ValueError(f"explore_score must be one of {SCORES}, got {self.explore_score!r}")
        if not 0.0 <= float(self.eta) <= 1.0:
            raise ValueError(f"directed_fraction must lie in [0, 1], got {self.eta}")
        self.gamma_u = num(c.get("gamma_u", 0.99))
        self.u_lamda = num(c.get("u_lamda", c.get("lamda", 0.8)))
        self.u_lr = num(c.get("u_lr", 0.1))
        self.u_init = float(c.get("u_init", 1.0))
        self.lam0 = float(c.get("lam0", 1.0))
        self.rff_dim = int(c.get("rff_dim", 128))
        if float(self.u_lr) * 0.5 > 1.0 - float(self.gamma_u) * float(self.u_lamda):
            raise ValueError("u_lr must not exceed 2·(1 − gamma_u·u_lamda): the u trace on unit-norm "
                             "features can reach norm 1/(1 − gamma_u·u_lamda)")
        W, c0 = self.make_features(int(np.prod(self.net_obs_shape)))
        self.W, self.c0 = jnp.asarray(W, self.dtype), jnp.asarray(c0, self.dtype)
        # κ puts u in [0, 1]: b ≤ 1/sqrt(λ0), so u_init = 1 is the value of "never visited, forever"
        self.kappa = (1.0 - self.gamma_u) * self.lam0 ** 0.5
        # u is not declared with ``add``: it has no network, and q must be initialised as in stream_q
        self.u_op = from_preset("sgd", defaults={"gamma": self.gamma_u, "lamda": self.u_lamda}, lr=self.u_lr)

    def make_features(self, d_obs: int):
        c = self.cfg
        return rff_matrix(self.rff_dim, d_obs, c.get("rff_lengthscale", 1.0), c.get("rff_seed", 0))

    def init_extra(self, state):
        state = super().init_extra(state)
        A, D, dt = self.spec.n_actions, self.rff_dim, self.dtype
        u = {"w": jnp.zeros((A, D), dt)}
        zero = jnp.zeros((), dt)
        return dict(state, u=u, u_opt=self.u_op.init(u), count=full_init(A, D, self.lam0, dt),
                    bonus_t=zero, directed=zero)

    # ---- fixed features, bonus, uncertainty value --------------------------------
    def psi(self, obs):
        x = jnp.cos(self.W @ jnp.asarray(obs, self.dtype).reshape(-1) + self.c0)
        return x / jnp.maximum(jnp.linalg.norm(x), 1e-8)

    def u(self, u_params, obs):
        """u(s, ·)."""
        return self.u_init + u_params["w"] @ self.psi(obs)

    def bonus(self, state, obs):
        """b(s, ·) for every action."""
        return jax.vmap(full_bonus, (0, None))(state["count"], self.psi(obs))

    def explore_scores(self, state, obs):
        return self.u(state["u"], obs) if self.explore_score == "u" else self.bonus(state, obs)

    # ---- 4 behaviour: ε-greedy whose exploratory action is directed --------------
    def act(self, state, obs, key):
        t = state["t"] + 1
        k1, k2 = jax.random.split(key)                           # stream_q's two draws, unchanged
        k3, k4 = jax.random.split(jax.random.fold_in(key, 7))    # the extra draws use a separate stream
        greedy = jnp.argmax(self.q(state["q"], obs)).astype(jnp.int32)
        rand = jax.random.randint(k2, (), 0, self.spec.n_actions, jnp.int32)
        explore = jax.random.uniform(k1) < self.epsilon(t)
        use_directed = jax.random.uniform(k4) < self.eta
        a_explore = jnp.where(use_directed, random_argmax(k3, self.explore_scores(state, obs)), rand)
        a = jnp.where(explore, a_explore, greedy)
        return dict(state, t=t, last_nongreedy=jnp.logical_and(explore, a != greedy),
                    directed=jnp.logical_and(explore, use_directed).astype(self.dtype)), a

    def next_action(self, state, tr, key):
        # Memory: read b(s, a), then count the visit, before a′ is chosen.
        x = self.psi(tr.s)
        b = full_bonus(state["count"][tr.a], x)
        count = state["count"].at[tr.a].set(full_update(state["count"][tr.a], x))
        return super().next_action(dict(state, count=count, bonus_t=b.astype(self.dtype)), tr, key)

    # ---- 1 signal ------------------------------------------------------------------
    def signal(self, state, tr, a2, key):
        state, sig = super().signal(state, tr, a2, key)
        return state, sig._replace(aux=(sig.aux, a2))

    # ---- 2 terms -------------------------------------------------------------------
    def u_error(self, state, tr, a2):
        u_sa = self.u(state["u"], tr.s)[tr.a]
        u_next = self.u(state["u"], tr.s2)[a2]
        return self.kappa * state["bonus_t"] + self.gamma_u * tr.cont * u_next - u_sa, u_sa

    def terms(self, state, tr, sig, key):
        grad_q, a2 = sig.aux
        delta_u, u_sa = self.u_error(state, tr, a2)
        onehot = jax.nn.one_hot(tr.a, self.spec.n_actions, dtype=self.dtype)
        # ``directed`` is the flag of the action chosen last, i.e. a′ (a rate, not a per-step label)
        info = {"bonus": state["bonus_t"].astype(jnp.float32), "u_value": u_sa.astype(jnp.float32),
                "directed": state["directed"].astype(jnp.float32),
                "abs_td_u": jnp.abs(delta_u).astype(jnp.float32)}
        return state, {"q": Term(grad_q, sig.delta, sig.reset, sig.rho),
                       "u": Term({"w": jnp.outer(onehot, self.psi(tr.s))}, delta_u, tr.done, 1.0)}, info

    def apply(self, state, terms):
        terms = dict(terms)
        tu = terms.pop("u")
        state, info = super().apply(state, terms)
        params, opt, _ = self.u_op.update(state["u_opt"], state["u"], tu.grad, tu.delta, tu.reset, tu.rho)
        return dict(state, u=params, u_opt=opt), info
