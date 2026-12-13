"""Block 1 of the framework: the learning signal.

One TD error for every value-based estimator::

    δ = r + γ·c·B[f](s′) − f(s, a)          with the value read through a map  Q = σ·f + μ

* ``BACKUPS``     B for discrete action values: what to bootstrap from at s′.
* value maps      ``reward_center_eta > 0``: differential TD (μ = a learned bias b);
                  ``popart_beta > 0``: PopArt (σ, μ from running target statistics).
* ``td_error``    computes δ, the prediction and its gradient under the active map.
* ``TDFunctions`` the same δ as functions of the parameters: re-evaluation after an
                  update and the forward-mode linearization (core/overshoot.py, the
                  implicit GLOBAL stages).

To try a new Bellman operator, register a backup; to try a new target normalization,
add a branch to ``td_error``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..config import num

BACKUPS: dict = {}


def register_backup(name: str):
    def deco(fn):
        BACKUPS[name] = fn
        return fn

    return deco


@register_backup("max")
def backup_max(q2, a2, eps):
    """Q-learning."""
    return jnp.max(q2)


@register_backup("sampled")
def backup_sampled(q2, a2, eps):
    """SARSA: the value of the action that will be taken."""
    return q2[a2]


@register_backup("expected")
def backup_expected(q2, a2, eps):
    """Expected SARSA under the ε-greedy behaviour policy."""
    return (1.0 - eps) * jnp.max(q2) + eps * jnp.mean(q2)


# ---------------------------------------------------------------- differential TD
# De Asis, Elsayed, He (arXiv 2605.04368, Alg. 1, "bias-unit" form).  Q = Q^Δ + b with a
# learned scalar b; the terminal uncentered value is 0, so
#     δ = [usual δ of Q^Δ] + b (γ(1-term) - 1).
# b moves with the critic's bounded step:  b += η α_eff δ   (or with its own trace
# z_b <- γλ z_b + 1 when ``bias_trace``).  No official code [step rule inferred].


def center_enabled(agent) -> bool:
    eta = agent.cfg.get("reward_center_eta", 0.0)
    return hasattr(eta, "aval") or float(eta) != 0.0   # a per-lane value keeps centering on


def center_offset(agent, state, cont):
    if not center_enabled(agent):
        return 0.0
    return state["center_b"] * (agent.gamma * cont - 1.0)


def update_center(agent, state, delta, step_size, reset):
    if not center_enabled(agent):
        return state
    eta = num(agent.cfg["reward_center_eta"])
    if agent.cfg.get("bias_trace", False):
        gl = agent.gamma * num(agent.cfg.get("lamda", 0.8))
        zb = gl * state["center_z"] + 1.0
        b = state["center_b"] + eta * step_size * delta * zb
        zb = jnp.where(reset, 0.0, zb)
    else:
        zb = state["center_z"]
        b = state["center_b"] + eta * step_size * delta
    return dict(state, center_b=b.astype(agent.dtype), center_z=zb.astype(agent.dtype))


# ---------------------------------------------------------------- PopArt
# van Hasselt et al. 2016, adapted to one transition per step [inferred; the baseline
# paper arXiv 2605.04368 gives no details].  The net outputs ñ; the value is σ ñ + μ.
#     μ <- (1-β) μ + β Y;  ν <- (1-β) ν + β Y²;  σ = sqrt(max(ν - μ², ε))
#     head rescaled so outputs are preserved; its trace rescaled too (popart_rescale_trace)
#     δ̃ = (Y - μ_new)/σ_new - ñ(s,a)


def popart_enabled(agent) -> bool:
    beta = agent.cfg.get("popart_beta", 0.0)
    return hasattr(beta, "aval") or float(beta) > 0.0


def popart_sigma(agent, mu, nu):
    return jnp.sqrt(jnp.maximum(nu - jnp.square(mu), num(agent.cfg.get("popart_eps", 1e-4))))


def unnormalize(agent, state, n):
    return popart_sigma(agent, state["popart_mu"], state["popart_nu"]) * n + state["popart_mu"]


def popart_step(agent, state, params, opt_state, y_raw):
    """Update the statistics with ``y_raw`` and rescale the output head (and its trace).
    Returns (params, opt_state, state, normalized target)."""
    beta = num(agent.cfg["popart_beta"])
    mu, nu = state["popart_mu"], state["popart_nu"]
    s_old = popart_sigma(agent, mu, nu)
    mu2 = (1.0 - beta) * mu + beta * y_raw
    nu2 = (1.0 - beta) * nu + beta * jnp.square(y_raw)
    s_new = popart_sigma(agent, mu2, nu2)
    ratio = (s_old / s_new).astype(agent.dtype)
    head = params["heads"][0]
    new_head = {"w": head["w"] * ratio, "b": ((s_old * head["b"] + mu - mu2) / s_new).astype(agent.dtype)}
    params = dict(params, heads=[new_head] + list(params["heads"][1:]))
    if agent.cfg.get("popart_rescale_trace", True):
        z = opt_state.z
        zh = z["heads"][0]
        z = dict(z, heads=[{"w": zh["w"] * ratio, "b": zh["b"] * ratio}] + list(z["heads"][1:]))
        opt_state = opt_state._replace(z=z)
    y_n = (y_raw - mu2) / s_new
    state = dict(state, popart_mu=mu2.astype(agent.dtype), popart_nu=nu2.astype(agent.dtype))
    return params, opt_state, state, y_n


def init_value_map(agent, state: dict) -> dict:
    """Add the state of the active value map (nothing when both are off)."""
    zero = jnp.zeros((), agent.dtype)
    if center_enabled(agent) and popart_enabled(agent):
        raise ValueError("PopArt and reward centering cannot be combined")
    if center_enabled(agent):
        state = dict(state, center_b=zero, center_z=zero)
    if popart_enabled(agent):
        state = dict(state, popart_mu=zero, popart_nu=jnp.ones((), agent.dtype))
    return state


# ---------------------------------------------------------------- the TD error


def td_error(agent, state, name, tr, predict, bootstrap):
    """δ for the estimator ``name``.  ``predict(params)`` is the scalar prediction f(s,a);
    ``bootstrap(params)`` is B[f](s′).  Returns (state, δ, value, ∇f) where ``value`` is
    the prediction in reward units (for logging)."""
    params = state[name]
    if popart_enabled(agent):
        boot = unnormalize(agent, state, jax.lax.stop_gradient(bootstrap(params)))
        y_raw = tr.r + agent.gamma * tr.cont * boot
        params, opt, state, y_n = popart_step(agent, state, params, state[name + "_opt"], y_raw)
        state = dict(state, **{name: params, name + "_opt": opt})
        f, grad = jax.value_and_grad(predict)(params)
        return state, y_n - f, unnormalize(agent, state, f), grad
    f, grad = jax.value_and_grad(predict)(params)
    boot = jax.lax.stop_gradient(bootstrap(params))
    delta = tr.r + agent.gamma * boot * tr.cont - f + center_offset(agent, state, tr.cont)
    return state, delta, f, grad


class TDFunctions:
    """The TD error of one transition as functions of the estimator's parameters.

    * ``delta(params, state)``  δ with the same target definition as ``td_error``
      (bootstrap from ``params``; ``state`` supplies the differential bias).
    * ``lin(params, tangent)``  <tangent, ∇f(s,a) − γ·c·∇B[f](s′)> by one forward-mode
      JVP at ``params``: minus the directional derivative of δ, differentiating through
      the bootstrap target as well.

    Not defined under PopArt (the target statistics move with every step)."""

    def __init__(self, agent, tr, predict, bootstrap):
        self.agent, self.tr, self.predict, self.bootstrap = agent, tr, predict, bootstrap

    def residual(self, params):
        return self.predict(params) - self.agent.gamma * self.tr.cont * self.bootstrap(params)

    def delta(self, params, state):
        return self.tr.r - self.residual(params) + center_offset(self.agent, state, self.tr.cont)

    def lin(self, params, tangent):
        return jax.jvp(self.residual, (params,), (tangent,))[1]
