"""Block 1 of the framework: the learning signal.

One TD error for every value-based estimator::

    δ = r + γ·c·B[f](s′) − f(s, a)          with the value read through a map  Q = σ·f + μ

* ``BACKUPS``     B for discrete action values: what to bootstrap from at s′.
* value maps      ``reward_center_eta > 0``: differential TD (μ = a learned bias b);
                  ``popart_beta > 0``: PopArt (σ, μ from running target statistics).
* value link      ``value_link: logistic``: Q = v_min + (v_max - v_min)·sigmoid(f), a
                  bounded (non-affine) map whose matching loss gives a bounded signal;
                  ``value_link: tanh``: the same map with unit slope at the centre and the
                  signal in value units (the step-matched control).
* ``td_error``    computes δ, the prediction and its gradient under the active map.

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


# ---------------------------------------------------------------- bounded value links
# ``value_link: logistic`` -- canonical-link TD (an ordinary GLM device, not a new method).
# The net outputs f; the value is v = v_min + R·p with p = sigmoid(f), R = v_max - v_min.
# With the target y = r + γ c B[v](s′) projected onto [v_min, v_max] and m = (y - v_min)/R,
# the matching loss is the 2-atom cross-entropy  L = -m log p - (1-m) log(1-p),  and
#     -∇L = (m - p) ∇f = ((y - v)/R) ∇f.
# So the signal is δ/R, in [-1, 1] without clipping, and the trace follows ∇f (the link's
# derivative cancels).  In expectation the signal is (E[y] - v)/R: the fixed point is E[y].
#
# Step identity (why this link is slow under an overshoot bound).  One step moves f by
# α·(δ/R)·<z, ∇f> and the value by dv/df = R·p(1-p) times that:  Δv = p(1-p)·α·δ·<z, ∇f>.
# R cancels.  Under ObGD with the bound active, α = 1/(κ·‖z‖₁) does not see the signal's
# scale (|δ/R| ≤ 1), so the logistic step is the linear TD(λ) step times p(1-p) ≤ 1/4:
# to first order it is the identity-link agent with κ multiplied by 1/(p(1-p)) ≥ 4, for
# every (v_min, v_max).  Bounding the signal this way buys nothing ObGD did not already
# give, and costs a factor of four or more in step size.
#
# ``value_link: tanh`` -- the step-matched control for that identity.  Same family,
# re-parameterized to unit slope:  v = c + h·tanh(f/h),  c = (v_max + v_min)/2,
# h = (v_max - v_min)/2  (= the logistic link applied to 4f/R), with the signal left in
# value units,  δ = y - v  (|δ| ≤ 2h after the projection of y).  The trace still follows
# ∇f, so one step moves the value by (1 - ((v-c)/h)²)·α·δ·<z, ∇f>: the identity-link step
# at the centre, shrinking only towards the edges, and exactly the identity link as h → ∞.
# In terms of losses: it is the 2-atom cross-entropy gradient taken with respect to f for
# the re-parameterized logit 4f/R, multiplied by the constant R²/4 = h².

LINKS = ("logistic", "tanh")


def link_kind(agent):
    """None, "logistic" or "tanh"."""
    kind = agent.cfg.get("value_link")
    if kind in (None, "identity"):
        return None
    if kind not in LINKS:
        raise ValueError(f"unknown value_link {kind!r}; available: 'logistic', 'tanh'")
    return kind


def link_enabled(agent) -> bool:
    return link_kind(agent) is not None


def link_range(agent):
    return num(agent.cfg.get("v_min", -10.0)), num(agent.cfg.get("v_max", 10.0))


def link_value(agent, f):
    """The value read through the link: v_min + (v_max - v_min)·sigmoid(f)  (logistic), or
    c + h·tanh(f/h) with c the midpoint and h the half-width  (tanh)."""
    lo, hi = link_range(agent)
    if link_kind(agent) == "tanh":
        c, h = 0.5 * (hi + lo), 0.5 * (hi - lo)
        return c + h * jnp.tanh(f / h)
    return lo + (hi - lo) * jax.nn.sigmoid(f)


def init_value_map(agent, state: dict) -> dict:
    """Add the state of the active value map (nothing when both are off)."""
    zero = jnp.zeros((), agent.dtype)
    if center_enabled(agent) and popart_enabled(agent):
        raise ValueError("PopArt and reward centering cannot be combined")
    if link_enabled(agent):
        if not getattr(agent, "value_link_ok", False):
            raise ValueError(f"value_link is not supported by {type(agent).__name__}")
        if center_enabled(agent) or popart_enabled(agent):
            raise ValueError("value_link cannot be combined with PopArt or reward centering")
    if center_enabled(agent):
        state = dict(state, center_b=zero, center_z=zero)
    if popart_enabled(agent):
        state = dict(state, popart_mu=zero, popart_nu=jnp.ones((), agent.dtype))
    return state


# ---------------------------------------------------------------- the TD error


def td_error(agent, state, name, tr, predict, bootstrap):
    """δ for the estimator ``name``.  ``predict(params)`` is the scalar prediction f(s,a);
    ``bootstrap(params)`` is B[f](s′).  Returns (state, δ, value, ∇f) where ``value`` is
    the prediction in reward units (for logging).

    Under ``value_link: logistic`` the contract differs: ``predict`` is the pre-link output
    f(s,a), ``bootstrap`` is already in value units (the agent applies the link before the
    backup), and the returned δ is the canonical signal (y - v)/(v_max - v_min).  Under
    ``value_link: tanh`` it is the same except that δ = y - v, in value units."""
    params = state[name]
    if link_enabled(agent):
        lo, hi = link_range(agent)
        f, grad = jax.value_and_grad(predict)(params)
        v = link_value(agent, f)
        y = tr.r + agent.gamma * tr.cont * jax.lax.stop_gradient(bootstrap(params))
        if agent.cfg.get("value_link_project", True):   # the 2-atom C51 projection of the target
            y = jnp.clip(y, lo, hi)
        if link_kind(agent) == "tanh":   # unit-slope link: the signal stays in value units
            return state, y - v, v, grad
        return state, (y - lo) / (hi - lo) - jax.nn.sigmoid(f), v, grad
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
