"""Optimistic uncut SARSA(λ): a NEW, UNVALIDATED method (idea "crossover-4").

Two estimators on one torso φ(s):

* ``q``  extrinsic action values (torso + head), trained exactly like Stream SARSA(λ);
* ``u``  an *uncertainty value*: a linear head on stop_gradient(φ) that predicts the
  discounted sum of future count bonuses, with its own operator and its own trace.

The bonus comes from a dedicated last-layer count statistic per action (never the
optimizer's state, never used for step sizes), on features x = normalised φ::

    diagonal     L_a ∈ R^d,    L_a ← ρ_L·L_a + x²          b(s,a) = sqrt(Σ_i x_i² / L_{a,i})
    full matrix  L_a⁻¹ ∈ R^{d×d} by Sherman-Morrison        b(s,a) = sqrt(xᵀ L_a⁻¹ x)

Both start at the ridge λ0, so with one-hot features b(s,a) = 1/sqrt(λ0 + N(s,a)).

Behaviour (block 4), with ε = 0 by default and ties broken at random::

    a = argmax_a [ q(s,a) + β_u·max(u(s,a), 0) + β_local·b(s,a) ]

a′ is chosen on s′ with pre-update parameters (``act_first``), so both estimators are
plain on-policy SARSA(λ) for the executed policy and their traces are never cut by
action selection; they are cleared at an episode end only::

    δ_q = r + γ·c·q(s′,a′) − q(s,a)                 torso + q head
    δ_u = κ·b(s,a) + γ_u·c·u(s′,a′) − u(s,a)        u head only

The bonus never enters q's target or the reward scaler (the scaler runs in ``observe``
on the extrinsic reward).  The one exception is the comparison arm ``seed_e_repaired``,
which adds β_r·b to q's reward on purpose (after the scaler).

Defaults are the *repaired* configuration found necessary in a tabular red-team study:
(1) u starts optimistic (``u_init``), (2) the bonus is not divided by a running mean,
(3) the full-matrix statistic.  ``arm`` selects the comparison arms:

    full             the repaired default
    greedy           β_u = 0: greedy SARSA(λ) with ε = 0 (isolates the uncut trace)
    local_bonus      b(s,a) in the argmax, no u head (no propagation through time)
    as_written       the original proposal: zero-initialised u, bonus divided by its
                     running mean, diagonal statistic, centred features (fails on a
                     tabular chain: tests/test_optimistic_sarsa.py)
    seed_e_repaired  dedicated statistic, bonus added to the reward, ε-greedy Q(λ)
                     with Watkins cuts

Config keys (explicit keys win over the arm's values, which win over the defaults):
``beta_u``, ``beta_local``, ``beta_r``, ``gamma_u``, ``u_lamda``, ``u_init``,
``u_unit`` (κ = (1-γ_u)·sqrt(λ0), so u ∈ [0, 1] and u_init = 1 is its maximum; else κ = 1),
``u_bias_learned``, ``learn_u``, ``bonus`` ("full" | "diag"), ``lam0``, ``rho_L``,
``normalize_bonus``, ``bonus_norm_rate``, ``center_features``, ``center_rate``,
``normalize_features``, ``epsilon_min`` (constant ε guard; ``epsilon_start`` /
``epsilon_end`` give a schedule instead), ``u_optimizer`` / ``u_optimizer_kwargs``.

After the repairs this is close to UBE / E3B-style optimism combined with SARSA(λ).
Whether the optimism survives function approximation is unchecked.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import nets
from ..config import num
from ..core.agent import Term, register_agent
from .q import StreamQ

sg = jax.lax.stop_gradient

DEFAULTS = dict(
    beta_u=1.0, beta_local=0.0, beta_r=0.0, gamma_u=0.99, u_init=1.0, u_unit=True, u_bias_learned=False,
    learn_u=True, bonus="full", lam0=1.0, rho_L=1.0, normalize_bonus=False, bonus_norm_rate=1e-3,
    center_features=False, center_rate=1e-3, normalize_features=True, epsilon_min=0.0,
    backup="sampled", trace_cut="none",
)
ARMS = {
    "full": {},
    "greedy": dict(beta_u=0.0),
    "local_bonus": dict(beta_u=0.0, beta_local=1.0, learn_u=False),
    "as_written": dict(u_init=0.0, u_unit=False, u_bias_learned=True, bonus="diag", normalize_bonus=True,
                       center_features=True),
    "seed_e_repaired": dict(beta_u=0.0, beta_r=0.1, learn_u=False, backup="max", trace_cut="after",
                            epsilon_start=1.0, epsilon_end=0.01),
}


# ---------------------------------------------------------------- the count statistic


def diag_init(n_actions: int, d: int, lam0: float, dtype=jnp.float32):
    return jnp.full((n_actions, d), lam0, dtype)


def diag_bonus(L, x):
    """b = sqrt(Σ_i x_i² / L_i) for one action's diagonal statistic L."""
    return jnp.sqrt(jnp.sum(jnp.square(x) / L))


def diag_update(L, x, rho=1.0):
    return rho * L + jnp.square(x)


def full_init(n_actions: int, d: int, lam0: float, dtype=jnp.float32):
    return jnp.broadcast_to(jnp.eye(d, dtype=dtype) / lam0, (n_actions, d, d))


def full_bonus(Linv, x):
    """b = sqrt(xᵀ L⁻¹ x) for one action's inverse statistic."""
    return jnp.sqrt(jnp.maximum(x @ Linv @ x, 0.0))


def full_update(Linv, x, rho=1.0):
    """Sherman-Morrison: the inverse of (ρ·L + x xᵀ) from L⁻¹, in O(d²)."""
    Linv = Linv / rho
    v = Linv @ x
    return Linv - jnp.outer(v, v) / (1.0 + x @ v)


STATS = {"diag": (diag_init, diag_bonus, diag_update), "full": (full_init, full_bonus, full_update)}


def random_argmax(key, x):
    """An index of the maximum of ``x``, uniformly at random among exact ties."""
    return jnp.argmax(jnp.where(x >= jnp.max(x), jax.random.uniform(key, x.shape), -1.0)).astype(jnp.int32)


@register_agent("optimistic_sarsa")
class OptimisticSarsa(StreamQ):
    def __init__(self, cfg, spec):
        arm = cfg.get("arm", "full")
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; available: {sorted(ARMS)}")
        cfg = {**DEFAULTS, **ARMS[arm], **cfg}
        cfg.setdefault("epsilon_start", cfg["epsilon_min"])
        cfg.setdefault("epsilon_end", cfg["epsilon_min"])
        cfg["act_first"] = True   # a′ is the action executed next and the one in both targets
        if cfg["bonus"] not in STATS:
            raise ValueError(f"bonus must be one of {sorted(STATS)}, got {cfg['bonus']!r}")
        super().__init__(cfg, spec)
        c = self.cfg
        self.arm = arm
        self.beta_u, self.beta_local, self.beta_r = num(c["beta_u"]), num(c["beta_local"]), num(c["beta_r"])
        self.gamma_u = num(c["gamma_u"])
        self.lam0, self.rho_L = float(c["lam0"]), float(c["rho_L"])
        self.learn_u = bool(c["learn_u"])
        self.stat_init, self.stat_bonus, self.stat_update = STATS[c["bonus"]]
        self.feature_dim = self.nets["q"].heads[0].n_in
        # κ: with u_unit the bonus is rescaled so that u lies in [0, 1]
        self.u_reward_scale = (1.0 - self.gamma_u) * self.lam0 ** 0.5 if c["u_unit"] else 1.0
        # The u head is not declared with ``add``: it has no torso of its own and must not
        # take part in the sparse-init budget, so q is initialised exactly as in stream_q.
        self.u_op = self.make_op("u", gamma=self.gamma_u, lamda=num(c.get("u_lamda", c.get("lamda", 0.8))))

    def init_extra(self, state):
        state = super().init_extra(state)
        A, d, dt = self.spec.n_actions, self.feature_dim, self.dtype
        u = {"w": jnp.zeros((A, d), dt), "b": jnp.full((A,), float(self.cfg["u_init"]), dt)}
        zero = jnp.zeros((), dt)
        return dict(state, u=u, u_opt=self.u_op.init(u), count=self.stat_init(A, d, self.lam0, dt),
                    feat_mean=jnp.zeros((d,), dt), bonus_mean=zero, bonus_n=zero,
                    bonus_t=zero, bonus_reward=zero, opt_differs=zero)

    # ---- features, bonus, the two heads ----------------------------------------
    def phi(self, q_params, obs):
        """Penultimate features of the q network (no gradient)."""
        return sg(nets.torso_apply(self.nets["q"], q_params, obs))

    def feat(self, state, phi):
        """The statistic's input: φ, optionally centred, on the unit sphere."""
        x = phi - state["feat_mean"] if self.cfg["center_features"] else phi
        if self.cfg["normalize_features"]:
            x = x / jnp.maximum(jnp.linalg.norm(x), 1e-8)
        return x

    def bonus(self, state, obs):
        """b(s, ·) for every action."""
        x = self.feat(state, self.phi(state["q"], obs))
        return jax.vmap(self.stat_bonus, (0, None))(state["count"], x)

    def u(self, q_params, u_params, obs):
        """u(s, ·): linear in stop_gradient(φ(s))."""
        return u_params["w"] @ self.phi(q_params, obs) + u_params["b"]

    def score(self, state, obs):
        """What the behaviour maximises, and q(s, ·)."""
        q = self.q(state["q"], obs)
        s = q + self.beta_u * jnp.maximum(self.u(state["q"], state["u"], obs), 0.0)
        return s + self.beta_local * self.bonus(state, obs), q

    # ---- 4 behaviour -------------------------------------------------------------
    def act(self, state, obs, key):
        t = state["t"] + 1
        k1, k2, k3 = jax.random.split(key, 3)
        score, q = self.score(state, obs)
        best = random_argmax(k3, score)
        rand = jax.random.randint(k2, (), 0, self.spec.n_actions, jnp.int32)
        a = jnp.where(jax.random.uniform(k1) < self.epsilon(t), rand, best)
        return dict(state, t=t, last_nongreedy=q[a] < jnp.max(q),            # Watkins's condition
                    opt_differs=(q[best] < jnp.max(q)).astype(self.dtype)), a

    def count_step(self, state, tr):
        """Memory: read b(s,a) from the statistic, then count the visit."""
        phi = self.phi(state["q"], tr.s)
        x = self.feat(state, phi)
        b = self.stat_bonus(state["count"][tr.a], x)
        count = state["count"].at[tr.a].set(self.stat_update(state["count"][tr.a], x, self.rho_L))
        n = state["bonus_n"] + 1.0
        rate = num(self.cfg["bonus_norm_rate"])
        mean = state["bonus_mean"] + rate * (b - state["bonus_mean"])
        bn = b
        if self.cfg["normalize_bonus"]:   # as written: divide by a bias-corrected running mean
            bn = b / jnp.maximum(mean / (1.0 - jnp.power(1.0 - rate, n)), 1e-8)
        feat_mean = state["feat_mean"]
        if self.cfg["center_features"]:
            feat_mean = feat_mean + num(self.cfg["center_rate"]) * (phi - feat_mean)
        return dict(state, count=count, bonus_mean=mean.astype(self.dtype), bonus_n=n, feat_mean=feat_mean,
                    bonus_t=b.astype(self.dtype), bonus_reward=bn.astype(self.dtype))

    def next_action(self, state, tr, key):
        # The visit (s, a) is counted before a′ is chosen, so the bonus that a′ sees is current.
        return super().next_action(self.count_step(state, tr), tr, key)

    # ---- 1 signal ------------------------------------------------------------------
    def signal(self, state, tr, a2, key):
        # β_r = 0 except in the seed-E arm: q's reward is the extrinsic (scaled) reward
        state, sig = super().signal(state, tr._replace(r=tr.r + self.beta_r * state["bonus_reward"]), a2, key)
        return state, sig._replace(aux=(sig.aux, a2))

    # ---- 2 terms -------------------------------------------------------------------
    def u_error(self, state, tr, a2):
        u_sa = self.u(state["q"], state["u"], tr.s)[tr.a]
        u_next = self.u(state["q"], state["u"], tr.s2)[a2]
        return self.u_reward_scale * state["bonus_reward"] + self.gamma_u * tr.cont * u_next - u_sa, u_sa

    def terms(self, state, tr, sig, key):
        a2 = sig.aux[1]
        delta_u, u_sa = self.u_error(state, tr, a2)
        info = {"bonus": state["bonus_t"].astype(jnp.float32), "u_value": u_sa.astype(jnp.float32),
                "opt_differs": state["opt_differs"].astype(jnp.float32),
                "abs_td_u": jnp.abs(delta_u).astype(jnp.float32)}
        terms = {"q": Term(sig.aux[0], sig.delta, sig.reset, sig.rho)}
        if self.learn_u:
            onehot = jax.nn.one_hot(tr.a, self.spec.n_actions, dtype=self.dtype)
            grad = {"w": jnp.outer(onehot, self.phi(state["q"], tr.s)),
                    "b": onehot * float(bool(self.cfg["u_bias_learned"]))}
            terms["u"] = Term(grad, delta_u, tr.done, 1.0)   # reset at an episode end only
        return state, terms, info

    def apply(self, state, terms):
        terms = dict(terms)
        tu = terms.pop("u", None)
        state, info = super().apply(state, terms)
        if tu is not None:
            params, opt, i = self.u_op.update(state["u_opt"], state["u"], tu.grad, tu.delta, tu.reset, tu.rho)
            state = dict(state, u=params, u_opt=opt)
            info["u_step_size"], info["u_trace_l1"] = i["step_size"], i["trace_l1"]
        return state, info
