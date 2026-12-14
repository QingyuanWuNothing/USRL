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

Two options extend the trace and the raw update for inside-placement operators (no
OUTER, no GLOBAL, no momentum); both are off by default::

    trace: dutch     k = clip(lr·<z, g>, 0, 1/γλ);  z ← ρ·γλ·z + (1 - ρ·γλ·k)·P ⊙ g
    corr = dV        u = (δ̃ + dv)·z - dv·P ⊙ g,   dv = dV capped at the ERROR bound

With linear features this is true-online TD(λ) (van Seijen et al. 2016) with the
per-weight step lr·P; ``corr`` is its V_old term, supplied by the agent.  The trace is
stored without the factor lr (as for FSD), so the dutch dot product carries it.

Each stage is a small registered function, so a new step-size idea is one function plus
a config entry.  ``PRESETS`` reproduces every optimizer in the repo exactly
(tests/test_operator.py).

A stage is ``make(**kwargs) -> (init(params) -> state, apply(state, ctx) -> (state, value))``.
``ctx`` is a dict holding everything computed so far in the step: ``g`` (gradient),
``delta_raw``, ``delta`` (after ERROR), ``z`` (trace), ``u`` (raw update), ``D`` (outer
scale or None), ``t`` (step count, from 1), ``gl`` (γλ), ``lr``, and ``diag``, a dict
a stage may write scalar diagnostics into (they are returned in the update's info).

An ERROR stage may return a third function ``bound(state, b, t) -> b'``: given that
|input| <= b, the bound on |output| under the stage's *new* state.  It is what caps
``corr``.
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


def _dot3(a, b, c):
    """Σ a·b·c over all leaves."""
    return sum(jnp.sum(x * y * w) for x, y, w in zip(leaves(a), leaves(b), leaves(c)))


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
    return _no_state, (lambda st, d, t: (st, jnp.clip(d, -c, c))), (lambda st, b, t: jnp.minimum(b, c))


@register(ERROR, "adaptive_clip")
def error_adaptive_clip(c: float = 20.0, beta: float = 0.9998):
    """|δ| capped at c times its running RMS; the raw δ enters the RMS first (Intentional)."""

    def apply(st, d, t):
        sq = beta * st + (1.0 - beta) * jnp.square(d)
        cap = c * jnp.sqrt(sq / (1.0 - _pow(beta, t)))
        return sq, jnp.sign(d) * jnp.minimum(jnp.abs(d), cap)

    def bound(sq, b, t):   # ``sq`` already holds this step's δ
        return jnp.minimum(b, c * jnp.sqrt(sq / (1.0 - _pow(beta, t))))

    return _scalar_state, apply, bound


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


def _nlms_guard(pbar, ctx, eta_n, guard):
    """Scale the unit-step P̄ by one scalar so that n = lr·<g, P̄ g>, the first-order
    relative change of the prediction at the current input, cannot exceed ``eta_n``.
    ``hard``: P = P̄ / max(1, n/η).  ``smooth``: P = P̄ / (1 + n/η).  n depends on the
    current input and the past only, never on the next state.  ``none``: P = P̄ (an
    ablation: the guard's diagnostics are logged but the step is not touched)."""
    n = jnp.asarray(ctx["lr"], ctx["t"].dtype) * _dot3(ctx["g"], pbar, ctx["g"])
    if guard == "hard":
        shrink = 1.0 / jnp.maximum(1.0, n / eta_n)
    elif guard == "smooth":
        shrink = 1.0 / (1.0 + n / eta_n)
    else:   # "none": the scale alone; n and the would-bind rate are still logged
        shrink = jnp.ones_like(n)
    ctx["diag"].update(guard_bind=(n > eta_n).astype(jnp.float32), guard_n=n.astype(jnp.float32))
    return tmap(lambda p: p * shrink.astype(p.dtype), pbar)


def _check_guard(eta_n, guard):
    if guard not in ("hard", "smooth", "none"):
        raise ValueError(f"guard must be 'hard', 'smooth' or 'none', got {guard!r}")
    if not hasattr(eta_n, "aval") and not 0.0 < float(eta_n) <= 1.0:   # a traced per-lane value is not checked
        raise ValueError(f"eta_n must be in (0, 1], got {eta_n!r}")


@register(INNER, "rms_nlms")
def inner_rms_nlms(beta: float = 0.999, eps: float = 1e-8, eta_n: float = 0.5, guard: str = "hard"):
    """FSD's RMS scale followed by the NLMS guard (``fsd_guard``; the RMS cells of the
    TO-BIT 2x2)."""
    _check_guard(eta_n, guard)
    init, rms = inner_rms(beta, eps)

    def apply(m, ctx):
        m, pbar = rms(m, ctx)
        return m, _nlms_guard(pbar, ctx, eta_n, guard)

    return init, apply


@register(INNER, "bmax_nlms")
def inner_bmax_nlms(beta: float = 0.9999, eta_n: float = 0.5, guard: str = "hard", floor: float = 1e-3,
                    floor_beta: float = 0.999):
    """The bounded max step of BMG / TO-BIT: P̄ = 1/M with M ← max(β·M, |g|, floor·ā), where ā is the
    bias-corrected running mean (rate ``floor_beta``) of the layer's mean |g|; then the
    NLMS guard.  The current |g| enters M before P̄ is formed, so |P̄ g| <= 1 for every
    weight, and the guard only shrinks.  P is 0 where M is still 0."""
    _check_guard(eta_n, guard)

    def init(params):
        return {"m": _zeros(params), "a": tmap(lambda p: jnp.zeros((), p.dtype), params)}

    def apply(st, ctx):
        bc = 1.0 - _pow(floor_beta, ctx["t"])
        a = tmap(lambda a, g: floor_beta * a + (1.0 - floor_beta) * jnp.mean(jnp.abs(g)).astype(a.dtype), st["a"], ctx["g"])
        m = tmap(lambda m, g, a: jnp.maximum(jnp.maximum(beta * m, jnp.abs(g)), floor * a / bc.astype(a.dtype)).astype(m.dtype),
                 st["m"], ctx["g"], a)
        pbar = tmap(lambda m: jnp.where(m == 0, 0.0, 1.0 / jnp.where(m == 0, 1.0, m)).astype(m.dtype), m)
        return {"m": m, "a": a}, _nlms_guard(pbar, ctx, eta_n, guard)

    return init, apply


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
    trace: str = "accumulating"   # "dutch": the agent should supply ``corr`` for value estimators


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
    trace: str = "accumulating",
    k_clip: bool = True,
    corr_cap: str = "error",
) -> Operator:
    """Build an update operator.  ``inner`` / ``outer`` / ``glob`` are ``None``, a stage
    name, or ``{"kind": name, **kwargs}``; ``error`` is a list of such specs applied in
    order.  The returned ``update`` has the TraceOptimizer signature plus two optional
    arguments: ``rho`` (multiplies the old trace: 0 cuts it *before* the new gradient is
    added) and ``extra`` (a direction added to the raw update without entering the trace).

    ``trace="dutch"`` uses the dutch trace (``k_clip=False`` drops the clip of k, which
    keeps the linear equivalence for any features but loses the per-weight bound), and
    enables the third optional argument ``corr``: the scalar dV = f_θ(x) - f_old of
    true-online TD(λ).  It is added after the ERROR stages, so their statistics see δ
    only, and capped (``corr_cap``) at the ERROR stages' current bound (``"error"``; no
    cap without a clipping stage), at |δ̃| (``"delta"``) or not at all (``"none"``)."""
    gl = gamma * lamda
    s_inner, s_outer, s_glob = _build(INNER, inner), _build(OUTER, outer), _build(GLOBAL, glob)
    s_error = [_build(ERROR, e) for e in (error or ())]
    if trace not in ("accumulating", "dutch"):
        raise ValueError(f"trace must be 'accumulating' or 'dutch', got {trace!r}")
    if corr_cap not in ("error", "delta", "none"):
        raise ValueError(f"corr_cap must be 'error', 'delta' or 'none', got {corr_cap!r}")
    dutch = trace == "dutch"
    if dutch and (s_outer or s_glob or momentum):
        raise ValueError("trace='dutch' needs the step size inside the trace: no outer, glob or momentum stage")
    if dutch and any(len(e) < 3 for e in s_error):
        raise ValueError("trace='dutch' supports only ERROR stages that bound the signal (clip, adaptive_clip)")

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

    def update(state: OpState, params, grad, delta, reset=False, rho=1.0, extra=None, corr=None):
        if corr is not None and not dutch:
            raise ValueError("corr needs trace='dutch'")
        t = state.t + 1
        dt = _dtype(params)
        tf = t.astype(dt)
        diag = {}
        ctx = {"g": grad, "delta_raw": delta, "t": tf, "gl": gl, "lr": lr, "diag": diag}

        # ERROR: shape the scalar signal
        d, err_states, d_bound = jnp.asarray(delta, dt), [], jnp.asarray(jnp.inf, dt)
        for stage, st in zip(s_error, state.error):
            st, d = stage[1](st, d, tf)
            if dutch:
                d_bound = stage[2](st, d_bound, tf)
            err_states.append(st)
        ctx["delta"] = d

        # INNER scale, then the trace
        inner_state, g = state.inner, grad
        if s_inner:
            inner_state, p = s_inner[1](state.inner, ctx)
            g = tmap(lambda p, g: p * g, p, grad)
        if dutch:
            # k = <z_prev, g> with the true trace lr·z: how much of the new gradient the
            # trace already covers.  Clipped so the dutch factor 1 - ρ·γλ·k stays in [0, 1].
            live = jnp.asarray(rho, dt) != 0
            k_raw = jnp.asarray(lr, dt) * _dot_div(state.z, grad, None)
            k_max = jnp.where(jnp.asarray(gl, dt) > 0, 1.0 / jnp.maximum(jnp.asarray(gl, dt), 1e-30), jnp.inf)
            k = jnp.clip(k_raw, 0.0, k_max) if k_clip else k_raw
            fac = (1.0 - rho * gl * k).astype(dt)
            z = tmap(lambda z, g: (rho * gl) * z + fac.astype(z.dtype) * g, state.z, g)
            diag.update(k=jnp.where(live, k_raw, 0.0).astype(jnp.float32),
                        k_lo=(live & (k_raw < 0.0)).astype(jnp.float32),
                        k_hi=(live & (k_raw > k_max)).astype(jnp.float32))
        else:
            z = tmap(lambda z, g: (rho * gl) * z + g, state.z, g)
        ctx["z"] = z

        # raw update
        if corr is None:
            u = tmap(lambda z: d.astype(z.dtype) * z, z)
        else:
            # true-online correction; with ρ = 0 the trace is P ⊙ g and the two dv terms cancel
            dv_raw = jnp.where(live, jnp.asarray(corr, dt), 0.0)
            cap = {"error": d_bound, "delta": jnp.abs(d), "none": jnp.asarray(jnp.inf, dt)}[corr_cap]
            dv = jnp.clip(dv_raw, -cap, cap)
            u = tmap(lambda z, g: (d + dv).astype(z.dtype) * z - dv.astype(z.dtype) * g, z, g)
            abs_d, abs_dv = jnp.abs(jnp.asarray(delta, dt)), jnp.abs(dv_raw)
            diag.update(abs_dv=abs_dv.astype(jnp.float32),
                        dv_bind=(abs_dv > cap).astype(jnp.float32),
                        dv_ratio=jnp.minimum(abs_dv / jnp.maximum(abs_d, 1e-12), 1e3).astype(jnp.float32),
                        dv_gt_1pct=(abs_dv > 1e-2 * abs_d).astype(jnp.float32))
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
        info.update(diag)
        return params, OpState(z, m_state, t, inner_state, outer_state, glob_state, tuple(err_states)), info

    return Operator(init, update, trace)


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
    # BMG (new, unvalidated): FSD with the RMS statistic replaced by a bounded leaky max
    # and an NLMS guard, in FSD's ordinary accumulating trace.  The max statistic gives a
    # several times smaller update than RMS at equal lr, hence lr 1e-3 (10x FSD's); compare
    # against FSD at lr 2e-4 .. 3e-4, not only at 1e-4.  ``inner={"guard": "none"}`` is
    # the max scale alone.
    "bmg": {"lr": 1e-3, "inner": {"kind": "bmax_nlms", "beta": 0.9999, "eta_n": 0.5, "guard": "hard"}},
    # FSD + guard (new, unvalidated): FSD exactly, plus the NLMS guard; FSD's own lr, so it
    # differs from ``fsd`` by the guard alone (bit-identical while the guard does not bind).
    "fsd_guard": {"lr": 1e-4, "inner": {"kind": "rms_nlms", "beta": 0.999, "eps": 1e-8, "eta_n": 0.5, "guard": "hard"}},
    # TO-BIT (screened negative at this lr; kept as the ablation of BMG): the same inner
    # stage inside a dutch trace; the agent adds the true-online correction.  ``tobit_rms``
    # is ``fsd_guard`` inside a dutch trace.  ``trace="accumulating"`` on ``tobit`` is ``bmg``
    # at lr 1e-4.
    "tobit": {"lr": 1e-4, "inner": {"kind": "bmax_nlms", "beta": 0.9999, "eta_n": 0.5, "guard": "hard"}, "trace": "dutch"},
    "tobit_rms": {"lr": 1e-4, "inner": {"kind": "rms_nlms", "beta": 0.999, "eps": 1e-8, "eta_n": 0.5, "guard": "hard"},
                  "trace": "dutch"},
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
