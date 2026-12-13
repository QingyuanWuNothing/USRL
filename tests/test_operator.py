"""The update operator against independent implementations: FSD step sizes, torch-style
Adam, the trace-cut and extra-direction arguments, and Huber loss as a clipped signal.
(ObGD, adaptive ObGD and the 2026 optimizer are checked against reference code in
test_core.py; Intentional and AQ(λ) in closed form in test_methods.py.)"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl.agents.gradient_td import step_sizes
from usrl.agents.baselines import adam_init, adam_update
from usrl.core.operator import from_preset, make_operator

STEPS = 40


def _sequence(seed=0):
    rng = np.random.default_rng(seed)
    params = {"a": jnp.asarray(rng.normal(size=(3, 4)), jnp.float32), "b": jnp.asarray(rng.normal(size=(5,)), jnp.float32)}
    seq = []
    for t in range(STEPS):
        g = {k: jnp.asarray(rng.normal(size=v.shape) * rng.uniform(0.1, 3.0), jnp.float32) for k, v in params.items()}
        seq.append((g, jnp.asarray(rng.normal() * rng.choice([0.1, 1.0, 30.0]), jnp.float32), bool(rng.random() < 0.15)))
    return params, seq


def _run(opt, params, seq):
    st, out = opt.init(params), []
    for g, d, reset in seq:
        params, st, _ = opt.update(st, params, g, d, reset)
        out.append(params)
    return out


def _assert_same(xs, ys, rtol=2e-4):
    for x, y in zip(xs, ys):
        for k in x:
            np.testing.assert_allclose(x[k], y[k], rtol=rtol, atol=1e-6)


def test_operator_matches_fsd():
    params, seq = _sequence(1)
    op = from_preset("fsd", gamma=0.99, lamda=0.8, lr=1e-4)
    new = _run(op, params, seq)
    m, z, p, ref = {k: jnp.zeros_like(v) for k, v in params.items()}, {k: jnp.zeros_like(v) for k, v in params.items()}, params, []
    for t, (g, d, reset) in enumerate(seq, 1):
        m, v = step_sizes("fsd", m, g, jnp.asarray(t), 1e-4, 0.999, 1e-8)
        z = {k: 0.99 * 0.8 * z[k] + v[k] * g[k] for k in z}
        p = {k: p[k] + d * z[k] for k in p}
        if reset:
            z = {k: jnp.zeros_like(x) for k, x in z.items()}
        ref.append(p)
    _assert_same(ref, new)


def test_operator_matches_adam():
    params, seq = _sequence(2)
    new = _run(from_preset("adam", lr=1e-3, momentum=0.9, outer={"eps": 1e-8}), params, seq)
    st, p, ref = adam_init(params), params, []
    for g, d, _ in seq:
        p, st = adam_update(st, p, {k: -d * g[k] for k in g}, 1e-3, 0.9, 0.999, 1e-8)
        ref.append(p)
    _assert_same(ref, new)


def test_rho_zero_cuts_the_trace_before_adding():
    params, seq = _sequence(3)
    op = make_operator(lr=0.1)
    st = op.init(params)
    for g, d, _ in seq[:3]:
        _, st, _ = op.update(st, params, g, d)
    g, d, _ = seq[3]
    p, st, _ = op.update(st, params, g, d, rho=0.0)
    np.testing.assert_allclose(p["a"], params["a"] + 0.1 * d * g["a"], rtol=1e-5)


def test_extra_direction_skips_the_trace_but_keeps_the_inner_scale():
    params, seq = _sequence(4)
    op = from_preset("fsd", lr=0.1, lamda=0.5, gamma=1.0)
    (g1, d1, _), (g2, d2, _) = seq[0], seq[1]
    e = {k: jnp.ones_like(v) for k, v in params.items()}
    p1, st, _ = op.update(op.init(params), params, g1, d1, extra=e)
    P1 = 1.0 / np.sqrt(np.square(g1["a"]) + 1e-8)   # bias-corrected second moment at t = 1 is g²
    np.testing.assert_allclose(p1["a"], params["a"] + 0.1 * (d1 * P1 * g1["a"] + P1), rtol=1e-4)
    p2, _, _ = op.update(st, p1, g2, d2)   # the extra direction left nothing in the trace
    m2 = 0.999 * 0.001 * np.square(g1["a"]) + 0.001 * np.square(g2["a"])
    P2 = 1.0 / np.sqrt(m2 / (1 - 0.999**2) + 1e-8)
    np.testing.assert_allclose(p2["a"], p1["a"] + 0.1 * d2 * (0.5 * P1 * g1["a"] + P2 * g2["a"]), rtol=1e-3)


def test_adam_with_clipped_signal_is_adam_on_the_huber_loss():
    """Streaming DQN: Smooth-L1 loss + Adam == the operator with error=clip and the Adam preset."""
    params, seq = _sequence(5)
    op = from_preset("adam", lr=1e-2, momentum=0.9, error=[{"kind": "clip", "c": 1.0}])
    huber = lambda d: jnp.where(jnp.abs(d) <= 1, 0.5 * d * d, jnp.abs(d) - 0.5)
    f = lambda p, x: jnp.sum(p["a"] * x["a"]) + jnp.sum(p["b"] * x["b"])
    st, p, ast, q = op.init(params), params, adam_init(params), params
    for x, y, _ in seq:   # x: features, y: target
        fv, g = jax.value_and_grad(f)(p, x)
        p, st, _ = op.update(st, p, g, y - fv)
        gl = jax.grad(lambda q_: huber(y - f(q_, x)))(q)
        q, ast = adam_update(ast, q, gl, 1e-2, 0.9, 0.999, 1e-8)
    _assert_same([p], [q], rtol=1e-3)
