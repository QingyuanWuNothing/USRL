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
scale or None), ``t`` (step count, from 1), ``gl`` (γλ), ``lr``.

One optional stage sits between the trace and the raw update: MIX (off unless ``mix`` is
given, and then the estimator must pass ``lin``, the linearisation of its TD error).  Its
only entry, ``drift_rayleigh``, is the drift-direction contraction diagnostic and the
EXPERIMENTAL governor built on it; see its docstring and docs/unified_framework.md §2.8.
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
MIX: dict[str, Callable] = {}      # direction mixing between trace and raw update -> MixStage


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


# ---------------------------------------------------------------------------- MIX


class Lin(NamedTuple):
    """Linearisation of a TD error δ = r + γ·c·B[f](s′) − f(s,a) at the current parameters,
    with d = ∇f(s,a) − γ·c·∇B[f](s′) = −∇δ the residual-gradient direction:
    ``jvp(v)`` = <d, v> (one forward-mode pass, no backward pass at s′); ``grad()`` = d."""

    jvp: Callable
    grad: Callable


def residual_lin(residual: Callable, params) -> Lin:
    """``Lin`` for ``residual(params) = f(s,a) − γ·c·B[f](s′)``."""
    return Lin(lambda v: jax.jvp(residual, (params,), (v,))[1], lambda: jax.grad(residual)(params))


class MixStage(NamedTuple):
    init: Callable     # params -> state
    gate: Callable     # (state, ctx) -> (state, phi, info); ctx adds "w0", "p_app", "lin"
    drift: Callable    # (state, old params, new params) -> state
    active: bool       # False: logging only, the update is untouched
    phi_force: float | None


@register(MIX, "drift_rayleigh")
def mix_drift_rayleigh(tau: float = 0.5, b_u: float = 0.99, b_q: float = 0.99, active: bool = False,
                       metric: str = "applied", phi_force: float | None = None):
    """Drift-direction contraction diagnostic, and (``active=True``) the EXPERIMENTAL
    governor that mixes Baird's residual-gradient direction into the update.

    State: ``ubar`` (EMA, rate 1-``b_u``, of the applied parameter change θ_new − θ_old) and
    three scalar EMAs (rate 1-``b_q``, started at 0, not bias-corrected).  With
    v = ubar/‖ubar‖, w0 the direction the operator applies before mixing (z, or z ⊘ D for
    an OUTER stage) and d = ∇f(s,a) − γ·c·∇B[f](s′)::

        a = <w0, v>      c = <d, v>  (one JVP)      c_P = <d, P ⊙ v>  (a second JVP)
        q_s  <- EMA(a·c)       Rayleigh quotient along the drift of A = E[w0 dᵀ], the linearised TD operator
        q_r  <- EMA(c²)        the same for the Euclidean residual-gradient operator E[d dᵀ]  (>= 0)
        q_rP <- EMA(c·c_P)     the same for the residual-gradient direction the operator would apply, E[(P ⊙ d) dᵀ]
        q_ref = q_rP ("applied") or q_r ("euclid")
        gate = q_s < τ·q_ref
        φ    = clip((τ·q_ref − q_s)/(q_ref − q_s), 0, 1) if gate and q_ref > q_s, else 0

    P is the per-weight scale of the applied direction: the INNER scale, 1/D of the OUTER
    stage (D previewed from the unmixed update), their product, or 1.  When P = 1 the two
    metrics coincide and the second JVP is skipped.  ``metric: euclid`` is the rule as
    proposed; it compares a P-scaled quantity with an unscaled one, so with a per-weight
    scale the mixed operator's quotient is not τ·q_r.  ``applied`` makes
    (1-φ)·q_s + φ·q_rP = τ·q_rP hold, at the price of a q_ref that can be negative (then φ = 0).

    Active: the raw update becomes δ̃·((1-φ)·z + φ·P_inner ⊙ d); d costs one backward pass at
    s′, taken under ``lax.cond(φ > 0)`` (a vmapped run evaluates both branches).  The trace
    keeps the plain semi-gradient.  ``phi_force`` fixes φ (tests; 1 = residual gradient).
    """
    if metric not in ("applied", "euclid"):
        raise ValueError(f"unknown metric {metric!r}")

    def init(params):
        zero = jnp.zeros((), _dtype(params))
        return {"ubar": _zeros(params), "qs": zero, "qr": zero, "qrp": zero}

    def gate(st, ctx):
        ubar, lin, dt = st["ubar"], ctx["lin"], st["qs"].dtype
        # v = ubar/‖ubar‖, computed through the max-abs so tiny drifts do not underflow
        top = jnp.max(jnp.stack([jnp.max(jnp.abs(x)) for x in leaves(ubar)]))
        safe = jnp.where(top > 0, top, 1.0)
        unit = tmap(lambda x: x / safe, ubar)
        norm = jnp.sqrt(_dot_div(unit, unit, None))
        inv = jnp.where(top > 0, 1.0 / jnp.where(norm > 0, norm, 1.0), 0.0)
        v = tmap(lambda x: x * inv.astype(x.dtype), unit)
        a = _dot_div(ctx["w0"], v, None).astype(dt)
        c = jnp.asarray(lin.jvp(v), dt)
        if metric == "applied" and ctx["p_app"] is not None:
            cp = jnp.asarray(lin.jvp(tmap(lambda p, x: p * x, ctx["p_app"], v)), dt)
        else:
            cp = c
        ema = lambda old, x: b_q * old + (1.0 - b_q) * x
        qs, qr, qrp = ema(st["qs"], a * c), ema(st["qr"], c * c), ema(st["qrp"], c * cp)
        ref = qrp if metric == "applied" else qr
        fire = qs < tau * ref
        den = ref - qs
        phi = jnp.where(fire & (den > 0), jnp.clip((tau * ref - qs) / jnp.where(den > 0, den, 1.0), 0.0, 1.0), 0.0)
        f32 = lambda x: jnp.asarray(x, jnp.float32)
        info = {"drift_qs": f32(qs), "drift_qr": f32(qr), "drift_qrp": f32(qrp), "drift_qs_inst": f32(a * c),
                "drift_qr_inst": f32(c * c), "drift_gate": f32(fire), "drift_phi": f32(phi),
                "drift_norm": f32(top * norm)}
        return dict(st, qs=qs.astype(dt), qr=qr.astype(dt), qrp=qrp.astype(dt)), phi.astype(dt), info

    def drift(st, old, new):
        return dict(st, ubar=tmap(lambda u, o, n: (b_u * u + (1.0 - b_u) * (n - o)).astype(u.dtype), st["ubar"], old, new))

    return MixStage(init, gate, drift, bool(active), phi_force)


# ---------------------------------------------------------------------------- the operator


class OpState(NamedTuple):
    z: dict            # eligibility trace
    m: dict | tuple    # momentum (() when off)
    t: jax.Array       # step count
    inner: object
    outer: object
    glob: object
    error: tuple
    mix: object = ()   # MIX stage state (() when off)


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
    mix=None,
) -> Operator:
    """Build an update operator.  ``inner`` / ``outer`` / ``glob`` are ``None``, a stage
    name, or ``{"kind": name, **kwargs}``; ``error`` is a list of such specs applied in
    order.  The returned ``update`` has the TraceOptimizer signature plus two optional
    arguments: ``rho`` (multiplies the old trace: 0 cuts it *before* the new gradient is
    added) and ``extra`` (a direction added to the raw update without entering the trace).
    With a ``mix`` stage, ``update`` also needs ``lin`` (a ``Lin``)."""
    gl = gamma * lamda
    s_inner, s_outer, s_glob = _build(INNER, inner), _build(OUTER, outer), _build(GLOBAL, glob)
    s_error = [_build(ERROR, e) for e in (error or ())]
    s_mix = _build(MIX, mix)

    def init(params):
        return OpState(
            z=_zeros(params),
            m=_zeros(params) if momentum else (),
            t=jnp.zeros((), jnp.int32),
            inner=s_inner[0](params) if s_inner else (),
            outer=s_outer[0](params) if s_outer else (),
            glob=s_glob[0](params) if s_glob else (),
            error=tuple(e[0](params) for e in s_error),
            mix=s_mix.init(params) if s_mix else (),
        )

    def update(state: OpState, params, grad, delta, reset=False, rho=1.0, extra=None, lin=None):
        t = state.t + 1
        dt = _dtype(params)
        tf = t.astype(dt)
        ctx = {"g": grad, "delta_raw": delta, "t": tf, "gl": gl, "lr": lr}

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
            g = tmap(lambda p, g: p * g, p, grad)
        z = tmap(lambda z, g: (rho * gl) * z + g, state.z, g)
        ctx["z"] = z

        # MIX (optional): measure the contraction along the drift; the governor mixes in d
        mix_state, mix_info, w = state.mix, {}, z
        if s_mix:
            if lin is None:
                raise ValueError("a mix stage needs the TD error's linearisation: pass lin=residual_lin(...)")
            w0, p_app = z, (p if s_inner else None)
            if s_outer:   # preview D from the unmixed update; the stage's state is not advanced here
                _, d0 = s_outer[1](state.outer, dict(ctx, u=tmap(lambda z: d.astype(z.dtype) * z, z)))
                w0 = tmap(lambda z, k: z / k, z, d0)
                p_app = tmap(lambda k: 1.0 / k, d0) if p_app is None else tmap(lambda p, k: p / k, p_app, d0)
            mix_state, phi, mix_info = s_mix.gate(state.mix, dict(ctx, w0=w0, p_app=p_app, lin=lin))
            if s_mix.active:
                if s_mix.phi_force is not None:
                    phi = jnp.full_like(phi, s_mix.phi_force)
                    mix_info = dict(mix_info, drift_phi=phi.astype(jnp.float32))

                def mixed(_):
                    r = lin.grad()
                    if s_inner:
                        r = tmap(lambda p, r: p * r, p, r)
                    return tmap(lambda z, r: (1.0 - phi).astype(z.dtype) * z + phi.astype(z.dtype) * r, z, r)

                if s_mix.phi_force is None:
                    w = jax.lax.cond(phi > 0, mixed, lambda _: z, None)
                elif s_mix.phi_force != 0:
                    w = mixed(None)
                ctx["z"] = w   # OUTER and GLOBAL stages bound the direction that is applied

        # raw update
        u = tmap(lambda z: d.astype(z.dtype) * z, w)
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
        old = params
        if big_d is None:
            params = tmap(lambda p, s: p + scale.astype(p.dtype) * s, params, step)
        else:
            params = tmap(lambda p, s, k: p + scale.astype(p.dtype) * s / k, params, step, big_d)
        if s_mix:
            mix_state = s_mix.drift(mix_state, old, params)

        keep = 1.0 - jnp.asarray(reset, jnp.float32)
        z_full = z
        z = tmap(lambda z: z * keep.astype(z.dtype), z)
        info = {"step_size": scale.astype(jnp.float32), "trace_l1": _l1_div(z_full, None).astype(jnp.float32), **mix_info}   # trace before the reset
        return params, OpState(z, m_state, t, inner_state, outer_state, glob_state, tuple(err_states), mix_state), info

    return Operator(init, update)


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
