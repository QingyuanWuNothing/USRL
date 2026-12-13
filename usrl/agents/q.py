"""Action-value methods for discrete actions: one agent, configured.

``stream_q`` covers Stream Q(λ) / SARSA(λ) (stream-x 2024 and 2026), classic Q(λ) and
Q-learning, Intentional Q, AQ(λ), Q(λ)-FSD, streaming DQN (Adam), and the differential
and PopArt variants.  They differ only in configuration:

* ``backup``: "max" (Q-learning) | "sampled" (SARSA) | "expected"   (core/signals.py)
* ``act_first``: True  = a′ is chosen on s′ with pre-update parameters (stream-x 2026);
                 False = a′ is chosen after the update (stream-x 2024 and most others).
  "sampled" needs a′ for the target, so it always acts first.
* ``trace_cut``: Watkins's rule for an exploratory action.  The action in question is
  a′ when acting first, else the action just taken.
  "after"  = traces cleared after this update;  "before" = old trace dropped before
  this step's gradient is added (FSD);  "none" = cut only at episode end (SARSA).
* ``carry_action``: keep a′ across an episode reset (stream-x 2024 SARSA).
* ``optimizer`` / ``optimizer_kwargs``: the update operator (core/operator.py).
* ``epsilon_start``, ``epsilon_end``, ``exploration_fraction``, ``total_steps``.

``stream_c51`` replaces the scalar TD error by a categorical cross-entropy loss.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import nets
from ..config import num
from ..core import signals as S
from ..core.agent import Agent, Signal, Term, linear_schedule, register_agent, tree_select


@register_agent("stream_q")
class StreamQ(Agent):
    critic = "q"

    def __init__(self, cfg, spec):
        super().__init__(cfg, spec)
        if spec.action_kind != "discrete":
            raise ValueError(f"{type(self).__name__} needs a discrete action space")
        self.backup = cfg.get("backup", "max")
        self.act_first = bool(cfg.get("act_first", True)) or self.backup == "sampled"
        self.trace_cut = cfg.get("trace_cut", "after")
        if self.backup not in S.BACKUPS or self.trace_cut not in ("after", "before", "none"):
            raise ValueError(f"unknown backup {self.backup!r} or trace_cut {self.trace_cut!r}")
        self.carry_action_across_reset = bool(cfg.get("carry_action", False))
        self.add("q", self.make_net(self.q_heads()), self.make_op("q"))
        self.true_online   # raises here if the correction is combined with an unsupported value map
        self.eps_start = num(cfg.get("epsilon_start", 1.0))
        self.eps_end = num(cfg.get("epsilon_end", 0.01))
        self.eps_duration = num(cfg.get("exploration_fraction", 0.2)) * num(cfg["total_steps"])

    def q_heads(self):
        return [self.spec.n_actions]

    def init_extra(self, state):
        state = dict(state, t=jnp.zeros((), jnp.int32), last_nongreedy=jnp.zeros((), bool))
        if self.true_online:   # last step's pre-update q(s′, ·), and whether it may be used
            state = dict(state, q_fold=jnp.zeros((self.spec.n_actions,), self.dtype), q_fold_ok=jnp.zeros((), bool))
        return state

    # ---- estimator -----------------------------------------------------------
    def q(self, params, obs):
        return nets.net_apply(self.nets["q"], params, obs)[0]

    def predict(self, params, tr):
        return self.q(params, tr.s)[tr.a]

    def bootstrap(self, params, tr, a2=None, eps=0.0):
        return S.BACKUPS[self.backup](self.q(params, tr.s2), a2, eps)

    # ---- 4 behaviour: ε-greedy -----------------------------------------------
    def epsilon(self, t):
        return linear_schedule(self.eps_start, self.eps_end, self.eps_duration, t)

    def act(self, state, obs, key):
        t = state["t"] + 1
        k1, k2 = jax.random.split(key)
        greedy = jnp.argmax(self.q(state["q"], obs)).astype(jnp.int32)
        rand = jax.random.randint(k2, (), 0, self.spec.n_actions, jnp.int32)
        explore = jax.random.uniform(k1) < self.epsilon(t)
        nongreedy = jnp.logical_and(explore, rand != greedy)
        return dict(state, t=t, last_nongreedy=nongreedy), jnp.where(explore, rand, greedy)

    def next_action(self, state, tr, key):
        st, a2 = self.act(state, tr.s2, key)
        if self.carry_action_across_reset:
            return st, a2
        if not self.act_first:   # nothing is drawn at an episode end; the runner acts after the reset
            return tree_select(tr.done, state, st), a2
        # acting first: the ε schedule advances only where the reference code draws an
        # action (max: not at an episode end; sampled: not at termination)
        skip = tr.done if self.backup == "max" else tr.terminated
        return dict(st, t=jnp.where(skip, state["t"], st["t"]),
                    last_nongreedy=jnp.logical_and(st["last_nongreedy"], ~tr.done)), a2

    # ---- 1 signal --------------------------------------------------------------
    def signal(self, state, tr, a2, key):
        eps = self.epsilon(state["t"])
        cut = state["last_nongreedy"]
        reset, rho = tr.done, 1.0
        if self.trace_cut == "after":
            reset = jnp.logical_or(tr.done, cut)
        elif self.trace_cut == "before":
            rho = 1.0 - cut.astype(self.dtype)
        if self.true_online:
            # f_old is last step's q(s′, ·) read at the action actually taken (not the
            # backup scalar), so the whole vector is cached: a′ may be chosen after the update.
            def boot(p):
                q2 = self.q(p, tr.s2)
                return S.BACKUPS[self.backup](q2, a2, eps), q2

            state, delta, value, grad, q2 = S.td_error(self, state, "q", tr, lambda p: self.predict(p, tr), boot, has_aux=True)
            state, dv = self.true_online_corr(state, value, state["q_fold"][tr.a], rho != 0, q2, ~reset)
            return state, Signal(delta, value, reset, rho, grad, dv)
        state, delta, value, grad = S.td_error(
            self, state, "q", tr, lambda p: self.predict(p, tr), lambda p: self.bootstrap(p, tr, a2, eps))
        return state, Signal(delta, value, reset, rho, grad)

    # ---- 2 terms ---------------------------------------------------------------
    def terms(self, state, tr, sig, key):
        return state, {"q": Term(sig.aux, sig.delta, sig.reset, sig.rho, corr=sig.corr)}, {}


def c51_project(next_probs, r, discount, atoms, v_min, v_max):
    """Project r + discount * atoms (with probabilities ``next_probs``) onto ``atoms``."""
    k = atoms.shape[0]
    dz = (v_max - v_min) / (k - 1)
    tz = jnp.clip(r + discount * atoms, v_min, v_max)
    b = (tz - v_min) / dz
    lo, hi = jnp.floor(b), jnp.ceil(b)
    w_lo = jnp.where(hi == lo, 1.0, hi - b)
    w_hi = jnp.where(hi == lo, 0.0, b - lo)
    m = jnp.zeros((k,), next_probs.dtype)
    m = m.at[lo.astype(jnp.int32)].add(next_probs * w_lo)
    m = m.at[hi.astype(jnp.int32)].add(next_probs * w_hi)
    return m


@register_agent("stream_c51")
class StreamC51(StreamQ):
    """Streaming C51 ("Revisiting Adam for streaming RL"): the net outputs logits
    [A, K] over fixed atoms in [``v_min``, ``v_max``] (``n_atoms``); the target
    distribution at a* = argmax q(s′,·) is projected onto the support and the loss is
    the cross-entropy.  The signal is that loss, descended with the operator (δ = -1)."""

    def __init__(self, cfg, spec):
        self.n_atoms = int(cfg.get("n_atoms", 200))
        self.v_min, self.v_max = num(cfg.get("v_min", -10.0)), num(cfg.get("v_max", 10.0))
        super().__init__(cfg, spec)
        self.atoms = jnp.linspace(self.v_min, self.v_max, self.n_atoms, dtype=self.dtype)

    def q_heads(self):
        return [self.spec.n_actions * self.n_atoms]

    def logits(self, params, obs):
        return nets.net_apply(self.nets["q"], params, obs)[0].reshape(self.spec.n_actions, self.n_atoms)

    def q(self, params, obs):
        return jax.nn.softmax(self.logits(params, obs)) @ self.atoms

    def signal(self, state, tr, a2, key):
        nl = self.logits(state["q"], tr.s2)
        a_star = jnp.argmax(jax.nn.softmax(nl) @ self.atoms)
        target = c51_project(jax.nn.softmax(nl[a_star]), tr.r, self.gamma * tr.cont, self.atoms, self.v_min, self.v_max)
        target = jax.lax.stop_gradient(target)

        def loss_fn(p):
            logp = jax.nn.log_softmax(self.logits(p, tr.s)[tr.a])
            return -jnp.sum(target * logp), jnp.exp(logp) @ self.atoms

        (loss, q_sa), grad = jax.value_and_grad(loss_fn, has_aux=True)(state["q"])
        return state, Signal(loss, q_sa, tr.done, 1.0, grad)

    def terms(self, state, tr, sig, key):
        return state, {"q": Term(sig.aux, -jnp.ones((), self.dtype), sig.reset)}, {}
