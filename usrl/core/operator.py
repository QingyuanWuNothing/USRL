"""Block 3 of the framework: ONE update operator for every estimator.

Given the gradient ``g`` of a prediction and a scalar signal ``δ`` (a TD error, or 1
for a plain loss gradient), one step is::

    δ̃  = error transforms(δ)                     ERROR    clip, adaptive_clip, normalize
    g̃  = P ⊙ g                                   INNER    per-weight scale *before* the trace
    z  ← ρ·γλ·z + g̃                              trace    ρ = 0 cuts it; λ = 0 means no trace
    u  = δ̃·z (+ P ⊙ extra)                       the raw update
    m  ← β₁·m + (1-β₁)·u                         momentum (off when β₁ = 0)
    θ  ← θ + lr · α · m ⊘ D                      OUTER    per-weight D;  GLOBAL  one scalar α
    z  ← 0 if reset

Each stage is a small registered function, so a new step-size idea is one function plus
a config entry.  ``PRESETS`` reproduces every optimizer in the repo exactly
(tests/test_operator.py).

A stage is ``make(**kwargs) -> (init(params) -> state, apply(state, ctx) -> (state, value))``.
``ctx`` is a dict holding everything computed so far in the step: ``g`` (gradient),
``delta_raw``, ``delta`` (after ERROR), ``z`` (trace), ``u`` (raw update), ``D`` (outer
scale or None), ``t`` (step count, from 1), ``gl`` (γλ), ``lr``, ``P`` (inner scale or
None), ``momentum`` and ``lin`` (the optional linearization of the TD error passed to
``update``: tangent -> <tangent, ∇f(s,a) − γ·c·∇B[f](s′)>, or None).
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

tmap = jax.tree_util.tree_map
leaves = jax.tree_util.tree_leaves

INNER: dict[str, Callable] = {}    # per-weight scale applied before the trace  -> pytree P or None
OUTER: dict[str, Callable] = {}    # per-weight divisor applied to the update   -> pytree D or None
GLOBAL: dict[str, Callable] = {}   # one scalar multiplier for the whole update -> scalar α
ERROR: dict[str, Callable] = {}    # transforms of the scalar signal δ          -> scalar


def register(table: dict, name: str):
    def deco(fn):
        table[name] = fn
        return fn

    return deco


def _zeros(params):
    return tmap(jnp.zeros_like, params)


def _dtype(params):
    return leaves(params)[0].dtype


def _pow(base, t):
    """base ** t in the dtype of the step count ``t`` (float32, or float64 under x64)."""
    return jnp.power(jnp.asarray(base, t.dtype), t)


def _dot_div(a, b, d):
    """Σ a·b / d over all leaves (d may be None)."""
    if d is None:
        return sum(jnp.sum(x * y) for x, y in zip(leaves(a), leaves(b)))
    return sum(jnp.sum(x * y / k) for x, y, k in zip(leaves(a), leaves(b), leaves(d)))


def _l1_div(z, d):
    if d is None:
        return sum(jnp.sum(jnp.abs(x)) for x in leaves(z))
    return sum(jnp.sum(jnp.abs(x / k)) for x, k in zip(leaves(z), leaves(d)))


def _no_state(params):
    return ()


def _scalar_state(params):
    return jnp.zeros((), _dtype(params))


# ---------------------------------------------------------------------------- ERROR


@register(ERROR, "clip")
def error_clip(c: float = 1.0):
    """δ clipped to [-c, c] (AQ(λ); also the derivative of a Huber loss)."""
    return _no_state, (lambda st, d, t: (st, jnp.clip(d, -c, c)))


@register(ERROR, "adaptive_clip")
def error_adaptive_clip(c: float = 20.0, beta: float = 0.9998):
    """|δ| capped at c times its running RMS; the raw δ enters the RMS first (Intentional)."""

    def apply(st, d, t):
        sq = beta * st + (1.0 - beta) * jnp.square(d)
        cap = c * jnp.sqrt(sq / (1.0 - _pow(beta, t)))
        return sq, jnp.sign(d) * jnp.minimum(jnp.abs(d), cap)

    return _scalar_state, apply


@register(ERROR, "normalize")
def error_normalize(beta: float = 0.9998, floor: float = 1e-12):
    """δ divided by a running mean of |δ| (Intentional's actor)."""

    def apply(st, d, t):
        a = beta * st + (1.0 - beta) * jnp.abs(d)
        return a, d / jnp.maximum(a / (1.0 - _pow(beta, t)), floor)

    return _scalar_state, apply


@register(ERROR, "scale")
def error_scale(factor: float = 1.0):
    return _no_state, (lambda st, d, t: (st, d * factor))


# ---------------------------------------------------------------------------- INNER


@register(INNER, "rms")
def inner_rms(beta: float = 0.999, eps: float = 1e-8):
    """FSD: P = 1/sqrt(EMA(g²)/(1-β^t) + ε), and 0 where no gradient has arrived yet."""

    def apply(m, ctx):
        m = tmap(lambda m, g: beta * m + (1.0 - beta) * jnp.square(g), m, ctx["g"])
        bc = 1.0 - _pow(beta, ctx["t"])
        return m, tmap(lambda m: jnp.where(m == 0, 0.0, 1.0 / jnp.sqrt(m / bc.astype(m.dtype) + eps)).astype(m.dtype), m)

    return _zeros, apply


# ---------------------------------------------------------------------------- OUTER


def _rms(source: str):
    def make(beta: float | None = 0.999, eps: float = 1e-8, bias_correction: bool = True, eps_inside: bool = False):
        """D = sqrt(EMA(x²)) with x = ``source``.  ``beta=None`` uses γλ (AQ(λ))."""

        def apply(v, ctx):
            b = ctx["gl"] if beta is None else beta
            v = tmap(lambda v, x: b * v + (1.0 - b) * jnp.square(x), v, ctx[source])
            bc = (1.0 - _pow(b, ctx["t"])) if bias_correction else jnp.ones((), ctx["t"].dtype)
            if eps_inside:
                return v, tmap(lambda v: jnp.sqrt(v / bc.astype(v.dtype) + eps), v)
            return v, tmap(lambda v: jnp.sqrt(v) / jnp.sqrt(bc).astype(v.dtype) + eps, v)

        return _zeros, apply

    return make


OUTER["rms_grad"] = _rms("g")      # second moment of the gradient  (Intentional, AQ(λ))
OUTER["rms_update"] = _rms("u")    # second moment of the update δz (Adam, adaptive ObGD)


@register(OUTER, "max_update")
def outer_max_update(beta: float = 0.99995, eps: float = 1e-8):
    """StreamingOptimizer: D = max(β·D, |u|) + ε, so each weight moves by less than lr."""

    def apply(v, ctx):
        v = tmap(lambda v, u: jnp.maximum(beta * v, jnp.abs(u)), v, ctx["u"])
        return v, tmap(lambda v: v + eps, v)

    return _zeros, apply


# ---------------------------------------------------------------------------- GLOBAL


@register(GLOBAL, "obgd")
def global_obgd(kappa: float = 2.0):
    """ObGD: shrink the step so the update cannot overshoot: 1/max(1, lr·κ·max(|δ|,1)·‖z ⊘ D‖₁)."""

    def apply(st, ctx):
        m = jnp.maximum(jnp.abs(ctx["delta"]), 1.0) * _l1_div(ctx["z"], ctx["D"]) * ctx["lr"] * kappa
        return st, jnp.where(m > 1.0, 1.0 / m, 1.0)

    return _no_state, apply


@register(GLOBAL, "intentional")
def global_intentional(eta: float = 0.25, use_sigma: bool = True, floor: float = 1e-8):
    """Intentional update: α = η / sqrt(σ̄ · <z, z ⊘ D>), with σ̄ a bias-corrected EMA
    (rate 1-γλ) of <g, g ⊘ D>: the prediction moves by about η of the signal."""

    def apply(sigma_raw, ctx):
        gl = ctx["gl"]
        sigma_t = _dot_div(ctx["g"], ctx["g"], ctx["D"])
        big_z = _dot_div(ctx["z"], ctx["z"], ctx["D"])
        sigma_raw = sigma_raw + (1.0 - gl) * (sigma_t - sigma_raw)
        sigma_bar = sigma_raw / (1.0 - _pow(gl, ctx["t"]))
        if use_sigma:
            return sigma_raw, eta / jnp.maximum(jnp.sqrt(sigma_bar * big_z), floor)
        return sigma_raw, eta / jnp.maximum(big_z, floor)

    return _scalar_state, apply


def state_contraction(ctx):
    """k_s = max(<w, g>, <g, P g>) with w = z ⊘ D the applied direction and P the metric
    of the step (inner scale and/or 1/D): a contraction estimate that reads s only."""
    wg = _dot_div(ctx["z"], ctx["g"], ctx["D"])
    pg = ctx["g"] if ctx.get("P") is None else tmap(lambda p, g: p * g, ctx["P"], ctx["g"])
    return jnp.maximum(wg, _dot_div(ctx["g"], pg, ctx["D"]))


def _implicit_parts(ctx, floor: str):
    """(k_floor, κ) for the implicit stages.  κ is one forward-mode JVP of
    θ -> f(s,a) − γ·c·B[f](s′) along w = z ⊘ D."""
    if ctx.get("lin") is None:
        raise ValueError("the implicit stages need the TD linearization: pass lin= to Operator.update "
                         "(stream_q and stream_ac do this for their critic)")
    if ctx.get("momentum"):
        raise ValueError("the implicit stages assume the applied direction is z ⊘ D: momentum is not supported")
    if floor not in ("state", "trace"):
        raise ValueError(f"floor must be 'state' or 'trace', got {floor!r}")
    w = ctx["z"] if ctx["D"] is None else tmap(lambda z, d: z / d, ctx["z"], ctx["D"])
    kappa = jnp.asarray(ctx["lin"](w), ctx["t"].dtype)
    k = state_contraction(ctx) if floor == "state" else _dot_div(ctx["z"], ctx["z"], ctx["D"])
    return jnp.asarray(k, ctx["t"].dtype), kappa


@register(GLOBAL, "implicit_state")
def global_implicit_state(eta: float = 0.5, floor: str = "state"):
    """Arm M of the "state-predictable implicit step" (REFUTED on toy problems, unvalidated
    on deep nets; kept so the claim can be re-tested):

        β = lr / (1 + lr·max(k_s, κ)/η),   k_s = max(<w, g>, <g, P g>),   κ = JVP along w.

    Algebra that does hold: β ≤ lr, β·max(k_s, κ) < η, and so the first-order
    xi = β·κ·δ̃/δ < η whenever κ ≥ 0 and |δ̃| ≤ |δ|.  What does not hold: with a trace
    (λ > 0) the state-only floor k_s does not stabilise linear TD(λ) at large lr
    (tests/test_overshoot.py documents a diverging case); ``floor="trace"`` replaces k_s
    by <z, z ⊘ D>, which is published implicit TD(λ) (Tamar et al. 2014; Kim et al. 2025)."""

    def apply(st, ctx):
        k, kappa = _implicit_parts(ctx, floor)
        return st, 1.0 / (1.0 + ctx["lr"] * jnp.maximum(k, kappa) / eta)

    return _no_state, apply


@register(GLOBAL, "implicit_jvp")
def global_implicit_jvp(eta: float = 0.5, b: float = 0.999, floor: str = "state", ratio_floor: float = 1e-12):
    """Arm P (REFUTED on toy problems, unvalidated on deep nets):

        β = lr / (1 + lr·k_s·r̄/η),   then   r̄ ← b·r̄ + (1−b)·max(κ/k_s, 1),   r̄₀ = 1.

    β depends on s and on the history only (this step's κ enters r̄ after β is fixed), so
    β ≤ lr and β·k_s ≤ η/r̄ ≤ η.  The bound on xi holds on average only.  The same
    weakness as arm M applies when a trace is used with ``floor="state"``."""

    def apply(rbar, ctx):
        k, kappa = _implicit_parts(ctx, floor)
        alpha = 1.0 / (1.0 + ctx["lr"] * k * rbar / eta)
        ratio = jnp.maximum(kappa / jnp.maximum(k, ratio_floor), 1.0)
        return (b * rbar + (1.0 - b) * ratio).astype(rbar.dtype), alpha

    return (lambda params: jnp.ones((), _dtype(params))), apply


# ---------------------------------------------------------------------------- the operator


class OpState(NamedTuple):
    z: dict            # eligibility trace
    m: dict | tuple    # momentum (() when off)
    t: jax.Array       # step count
    inner: object
    outer: object
    glob: object
    error: tuple


class Operator(NamedTuple):
    init: Callable
    update: Callable


def _build(table, spec):
    if spec is None:
        return None
    spec = dict(spec) if isinstance(spec, dict) else {"kind": spec}
    kind = spec.pop("kind")
    if kind not in table:
        raise KeyError(f"unknown stage {kind!r}; available: {sorted(table)}")
    return table[kind](**spec)


def make_operator(
    gamma: float = 0.99,
    lamda: float = 0.8,
    lr: float = 1.0,
    inner=None,
    outer=None,
    glob=None,
    error=(),
    momentum: float = 0.0,
) -> Operator:
    """Build an update operator.  ``inner`` / ``outer`` / ``glob`` are ``None``, a stage
    name, or ``{"kind": name, **kwargs}``; ``error`` is a list of such specs applied in
    order.  The returned ``update`` has the TraceOptimizer signature plus optional
    arguments: ``rho`` (multiplies the old trace: 0 cuts it *before* the new gradient is
    added), ``extra`` (a direction added to the raw update without entering the trace),
    ``lin`` (callable tangent -> <tangent, ∇f(s,a) − γ·c·∇B[f](s′)>, read by the implicit
    GLOBAL stages as ``ctx["lin"]``) and ``probe`` (True adds ``info["probe"]``: the applied
    displacement Δθ and the quantities the overshoot surrogates are built from, see
    core/overshoot.py)."""
    gl = gamma * lamda
    s_inner, s_outer, s_glob = _build(INNER, inner), _build(OUTER, outer), _build(GLOBAL, glob)
    s_error = [_build(ERROR, e) for e in (error or ())]

    def init(params):
        return OpState(
            z=_zeros(params),
            m=_zeros(params) if momentum else (),
            t=jnp.zeros((), jnp.int32),
            inner=s_inner[0](params) if s_inner else (),
            outer=s_outer[0](params) if s_outer else (),
            glob=s_glob[0](params) if s_glob else (),
            error=tuple(e[0](params) for e in s_error),
        )

    def update(state: OpState, params, grad, delta, reset=False, rho=1.0, extra=None, lin=None, probe=False):
        t = state.t + 1
        dt = _dtype(params)
        tf = t.astype(dt)
        ctx = {"g": grad, "delta_raw": delta, "t": tf, "gl": gl, "lr": lr, "P": None, "lin": lin, "momentum": momentum}

        # ERROR: shape the scalar signal
        d, err_states = jnp.asarray(delta, dt), []
        for (_, apply), st in zip(s_error, state.error):
            st, d = apply(st, d, tf)
            err_states.append(st)
        ctx["delta"] = d

        # INNER scale, then the trace
        inner_state, g = state.inner, grad
        if s_inner:
            inner_state, p = s_inner[1](state.inner, ctx)
            ctx["P"] = p
            g = tmap(lambda p, g: p * g, p, grad)
        z = tmap(lambda z, g: (rho * gl) * z + g, state.z, g)
        ctx["z"] = z

        # raw update
        u = tmap(lambda z: d.astype(z.dtype) * z, z)
        if extra is not None:   # a direction that skips the trace but keeps the inner scale
            if s_inner:
                extra = tmap(lambda p, e: p * e, p, extra)
            u = tmap(lambda u, e: u + e, u, extra)
        ctx["u"] = u

        # OUTER per-weight scale, momentum, GLOBAL scalar
        outer_state, big_d = state.outer, None
        if s_outer:
            outer_state, big_d = s_outer[1](state.outer, ctx)
        ctx["D"] = big_d
        m_state, step = state.m, u
        if momentum:
            m_state = tmap(lambda m, u: momentum * m + (1.0 - momentum) * u, state.m, u)
            bc1 = 1.0 - _pow(momentum, tf)
            step = tmap(lambda m: m / bc1.astype(m.dtype), m_state)
        glob_state, alpha = state.glob, jnp.ones((), dt)
        if s_glob:
            glob_state, alpha = s_glob[1](state.glob, ctx)
        scale = jnp.asarray(lr, dt) * alpha
        if big_d is None:
            params = tmap(lambda p, s: p + scale.astype(p.dtype) * s, params, step)
        else:
            params = tmap(lambda p, s, k: p + scale.astype(p.dtype) * s / k, params, step, big_d)

        keep = 1.0 - jnp.asarray(reset, jnp.float32)
        z = tmap(lambda z: z * keep.astype(z.dtype), z)
        info = {"step_size": scale.astype(jnp.float32), "trace_l1": _l1_div(ctx["z"], None).astype(jnp.float32)}   # trace before the reset
        if probe:
            info["probe"] = _probe(ctx, scale, step, params)
        return params, OpState(z, m_state, t, inner_state, outer_state, glob_state, tuple(err_states)), info

    return Operator(init, update)


def _probe(ctx, scale, step, params):
    """Logging-only quantities of one step (see core/overshoot.py)."""
    z, big_d = ctx["z"], ctx["D"]
    div = (lambda x: x) if big_d is None else (lambda x: tmap(lambda a, k: a / k, x, big_d))
    return {
        "dtheta": tmap(lambda p, s: scale.astype(p.dtype) * s, params, div(step)),   # θ⁺ − θ as applied
        "w": div(z),                                    # traced direction z ⊘ D (no δ, no step size)
        "delta": ctx["delta"],                          # δ̃ (after ERROR)
        "scale": scale,                                 # lr · α
        "z_l1": _l1_div(z, big_d),                      # ‖z ⊘ D‖₁        (ObGD)
        "zz": _dot_div(z, z, big_d),                    # <z, z ⊘ D>      (Intentional, implicit TD(λ))
        "gg": _dot_div(ctx["g"], ctx["g"], big_d),      # <g, g ⊘ D>      (Intentional's σ)
        "ks": state_contraction(ctx),                   # k_s             (state-only floor)
        "gl": jnp.asarray(ctx["gl"], scale.dtype),
        "t": ctx["t"],
    }


# Every optimizer in the repo as a configuration of the operator.
PRESETS: dict[str, dict] = {
    "sgd": {},
    "obgd": {"lr": 1.0, "glob": {"kind": "obgd", "kappa": 2.0}},
    "adaptive_obgd": {
        "lr": 1.0,
        "outer": {"kind": "rms_update", "beta": 0.999, "eps": 1e-8, "eps_inside": True},
        "glob": {"kind": "obgd", "kappa": 2.0},
    },
    "streaming_v3": {"lr": 1e-4, "outer": {"kind": "max_update", "beta": 0.99995, "eps": 1e-8}},
    "intentional": {
        "lr": 1.0,
        "outer": {"kind": "rms_grad", "beta": 0.999, "eps": 1e-8},
        "glob": {"kind": "intentional", "eta": 0.25},
        "error": [{"kind": "adaptive_clip", "c": 20.0, "beta": 0.9998}],
    },
    "intentional_policy": {
        "lr": 1.0,
        "outer": {"kind": "rms_grad", "beta": 0.999, "eps": 1e-8},
        "glob": {"kind": "intentional", "eta": 0.05},
        "error": [{"kind": "adaptive_clip", "c": 20.0, "beta": 0.9998}, {"kind": "normalize", "beta": 0.9998}],
    },
    "aq_lambda": {
        "lr": 4.6e-4,
        "outer": {"kind": "rms_grad", "beta": None, "eps": 0.1, "bias_correction": False},
        "error": [{"kind": "clip", "c": 1.0}],
    },
    "fsd": {"lr": 1e-4, "inner": {"kind": "rms", "beta": 0.999, "eps": 1e-8}},
    "adam": {"lamda": 0.0, "lr": 1e-3, "momentum": 0.9, "outer": {"kind": "rms_update", "beta": 0.999, "eps": 1e-8}},
}


def from_preset(preset: str = "sgd", defaults: dict | None = None, **overrides) -> Operator:
    """``make_operator`` from a named preset.  Precedence: ``overrides`` > preset >
    ``defaults``.  A dict override for a stage (``outer={"beta": 0.99}``) is merged into
    the preset's stage when it has no ``kind`` of its own."""
    if preset not in PRESETS:
        raise KeyError(f"unknown optimizer {preset!r}; available: {sorted(PRESETS)}")
    spec = dict(defaults or {})
    spec.update({k: (dict(v) if isinstance(v, dict) else v) for k, v in PRESETS[preset].items()})
    for k, v in overrides.items():
        if isinstance(v, dict) and "kind" not in v and isinstance(spec.get(k), dict):
            spec[k] = {**spec[k], **v}
        else:
            spec[k] = v
    return make_operator(**spec)
