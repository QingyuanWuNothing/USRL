"""Unit tests: JAX components vs. NumPy transcriptions of the official stream-x code."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl import nets
from usrl import normalizers as N
from usrl.core.operator import from_preset

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# NumPy references transcribed from mohmdelsayed/streaming-drl
# (their traces accumulate grad of -f and step p -= step * delta * e, which is
#  the same as accumulating grad f and stepping +; we use the latter.)
# ---------------------------------------------------------------------------


def ref_obgd(params, grads, deltas, resets, lr, gl, kappa):
    e = [np.zeros_like(p) for p in params]
    params = [p.copy() for p in params]
    for g, d, rst in zip(grads, deltas, resets):
        z_sum = 0.0
        for i in range(len(params)):
            e[i] = gl * e[i] + g[i]
            z_sum += np.abs(e[i]).sum()
        dot = max(abs(d), 1.0) * z_sum * lr * kappa
        step = lr / dot if dot > 1 else lr
        for i in range(len(params)):
            params[i] = params[i] + step * d * e[i]
            if rst:
                e[i] = np.zeros_like(e[i])
    return params


def ref_adaptive_obgd(params, grads, deltas, resets, lr, gl, kappa, beta2, eps):
    e = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    params = [p.copy() for p in params]
    for t, (g, d, rst) in enumerate(zip(grads, deltas, resets), start=1):
        z_sum = 0.0
        for i in range(len(params)):
            e[i] = gl * e[i] + g[i]
            v[i] = beta2 * v[i] + (1 - beta2) * (d * e[i]) ** 2
            vh = v[i] / (1 - beta2**t)
            z_sum += np.abs(e[i] / np.sqrt(vh + eps)).sum()
        dot = max(abs(d), 1.0) * z_sum * lr * kappa
        step = lr / dot if dot > 1 else lr
        for i in range(len(params)):
            vh = v[i] / (1 - beta2**t)
            params[i] = params[i] + step * d * e[i] / np.sqrt(vh + eps)
            if rst:
                e[i] = np.zeros_like(e[i])
    return params


def ref_streaming_v3(params, grads, deltas, resets, lr, gl, beta, eps):
    e = [np.zeros_like(p) for p in params]
    m = [np.zeros_like(p) for p in params]
    params = [p.copy() for p in params]
    for g, d, rst in zip(grads, deltas, resets):
        for i in range(len(params)):
            e[i] = gl * e[i] + g[i]
            m[i] = np.maximum(m[i] * beta, np.abs(e[i]) * abs(d))
            params[i] = params[i] + lr * d * e[i] / (m[i] + eps)
            if rst:
                e[i] = np.zeros_like(e[i])
    return params


def _random_problem(seed=0, T=25):
    rng = np.random.default_rng(seed)
    shapes = [(4, 3), (4,), (2, 4)]
    params = [rng.normal(size=s) for s in shapes]
    grads = [[rng.normal(size=s) for s in shapes] for _ in range(T)]
    deltas = list(rng.normal(scale=3.0, size=T))
    resets = list(rng.random(T) < 0.2)
    return params, grads, deltas, resets


def _run_jax(opt, params, grads, deltas, resets):
    p = {str(i): jnp.asarray(x) for i, x in enumerate(params)}
    st = opt.init(p)
    for g, d, r in zip(grads, deltas, resets):
        gj = {str(i): jnp.asarray(x) for i, x in enumerate(g)}
        p, st, _ = opt.update(st, p, gj, jnp.asarray(d), jnp.asarray(r))
    return [np.asarray(p[str(i)]) for i in range(len(params))]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_obgd_matches_reference(seed):
    params, grads, deltas, resets = _random_problem(seed)
    for lr, kappa in [(1.0, 2.0), (1.0, 3.0), (0.01, 2.0)]:
        ours = _run_jax(from_preset("obgd", lr=lr, gamma=0.99, lamda=0.8, glob={"kappa": kappa}), params, grads, deltas, resets)
        ref = ref_obgd(params, grads, deltas, resets, lr, 0.99 * 0.8, kappa)
        for a, b in zip(ours, ref):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1])
def test_adaptive_obgd_matches_reference(seed):
    params, grads, deltas, resets = _random_problem(seed)
    ours = _run_jax(from_preset("adaptive_obgd", lr=1.0, gamma=0.99, lamda=0.8), params, grads, deltas, resets)
    ref = ref_adaptive_obgd(params, grads, deltas, resets, 1.0, 0.99 * 0.8, 2.0, 0.999, 1e-8)
    for a, b in zip(ours, ref):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1])
def test_streaming_v3_matches_reference(seed):
    params, grads, deltas, resets = _random_problem(seed)
    ours = _run_jax(from_preset("streaming_v3", lr=3e-4, gamma=0.99, lamda=0.8), params, grads, deltas, resets)
    ref = ref_streaming_v3(params, grads, deltas, resets, 3e-4, 0.99 * 0.8, 0.99995, 1e-8)
    for a, b in zip(ours, ref):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14)


def test_streaming_v3_per_coordinate_bound():
    params, grads, deltas, resets = _random_problem(3, T=50)
    lr = 1e-2
    opt = from_preset("streaming_v3", lr=lr, gamma=0.99, lamda=0.8)
    p = {str(i): jnp.asarray(x) for i, x in enumerate(params)}
    st = opt.init(p)
    for g, d, r in zip(grads, deltas, resets):
        new, st, _ = opt.update(st, p, {str(i): jnp.asarray(x) for i, x in enumerate(g)}, jnp.asarray(d), jnp.asarray(r))
        for k in p:
            assert np.max(np.abs(np.asarray(new[k] - p[k]))) <= lr + 1e-12
        p = new


# ---------------------------------------------------------------------------
# Normalizers
# ---------------------------------------------------------------------------


class RefSampleMeanStd:
    def __init__(self, shape=()):
        self.mean, self.var, self.p, self.count = np.zeros(shape), np.ones(shape), np.ones(shape), 0

    def update(self, x):
        if self.count == 0:
            self.mean = x
            self.p = np.zeros_like(x)
        new_count = self.count + 1
        new_mean = self.mean + (x - self.mean) / new_count
        p = self.p + (x - self.mean) * (x - new_mean)
        self.var = 1 if new_count < 2 else p / (new_count - 1)
        self.mean, self.p, self.count = new_mean, p, new_count


def test_obs_norm_matches_reference():
    rng = np.random.default_rng(0)
    xs = rng.normal(3.0, 2.0, size=(50, 5))
    ref, st = RefSampleMeanStd((5,)), N.obs_norm_init((5,), dtype=jnp.float64)
    for x in xs:
        ref.update(x)
        expected = (x - ref.mean) / np.sqrt(ref.var + 1e-8)
        st, got = N.obs_norm_step(st, jnp.asarray(x))
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-10, atol=1e-12)


def test_obs_norm_shared_axis_matches_reference():
    rng = np.random.default_rng(1)
    xs = rng.integers(0, 255, size=(10, 4, 6, 6)).astype(float)
    ref, st = RefSampleMeanStd((6, 6)), N.obs_norm_init((4, 6, 6), shared_axis=0, dtype=jnp.float64)
    for x in xs:
        for frame in x:
            ref.update(frame)
        expected = (x - ref.mean[None]) / np.sqrt(ref.var[None] + 1e-8)
        st, got = N.obs_norm_step(st, jnp.asarray(x), shared_axis=0)
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("variant", ["2024", "2026"])
def test_reward_scaling_matches_reference(variant):
    rng = np.random.default_rng(2)
    rs = rng.normal(size=60)
    dones = rng.random(60) < 0.1
    stats, trace = RefSampleMeanStd(()), 0.0
    st = N.reward_scale_init(jnp.float64)
    for r, d in zip(rs, dones):
        if variant == "2024":
            trace = trace * 0.99 * (1 - d) + r
            stats.update(np.asarray(trace))
            expected = r / np.sqrt(stats.var + 1e-8)
        else:
            trace = trace * 0.99 + r
            stats.update(np.asarray(trace))
            expected = r / np.sqrt(stats.var + 1e-8)
            if d:
                trace = 0.0
        st, got = N.reward_scale_step(st, jnp.asarray(r), jnp.asarray(d), 0.99, variant)
        np.testing.assert_allclose(float(got), expected, rtol=1e-10)


# ---------------------------------------------------------------------------
# Networks and sparse initialization
# ---------------------------------------------------------------------------


def test_architecture_shapes():
    nd = nets.make_netdef("minatar_cnn", (10, 10, 4), [3], [128])
    assert nd.torso[1].n_in == 1024
    p = nets.init_net(jax.random.PRNGKey(0), nd)
    assert nets.net_apply(nd, p, jnp.zeros((10, 10, 4)))[0].shape == (3,)
    nd = nets.make_netdef("atari_cnn", (4, 84, 84), [6], [256])
    assert nd.torso[3].n_in == 256
    p = nets.init_net(jax.random.PRNGKey(0), nd)
    assert nets.net_apply(nd, p, jnp.zeros((4, 84, 84)))[0].shape == (6,)


def test_sparse_2024_row_counts():
    nd = nets.make_netdef("minatar_cnn", (10, 10, 4), [3], [128])
    p = nets.init_net(jax.random.PRNGKey(0), nd)
    (p,) = nets.sparse_init_per_layer(jax.random.PRNGKey(1), [p], 0.9)
    for layer in p["torso"] + p["heads"]:
        w = np.asarray(layer["w"]).reshape(layer["w"].shape[0], -1)
        expected_zeros = math.ceil(0.9 * w.shape[1])
        assert np.all((w == 0).sum(1) == expected_zeros)


def ref_erk(infos, target):
    target_nz = (1 - target) * sum(n for _, _, n in infos)
    dense, remaining, eps = set(), set(range(len(infos))), 0.0
    while remaining:
        nz_dense = sum(infos[i][2] for i in dense)
        sf = sum(infos[i][0] + infos[i][1] for i in remaining)
        eps = (target_nz - nz_dense) / max(sf, 1e-12)
        new = [i for i in remaining if eps * (infos[i][0] + infos[i][1]) / infos[i][2] >= 1.0]
        if not new:
            break
        dense.update(new)
        remaining.difference_update(new)
    return [0.0 if i in dense else 1 - eps * (fi + fo) / n for i, (fi, fo, n) in enumerate(infos)]


def test_sparse_2026_global_budget():
    # Stream-AC on a 17-dim MuJoCo task: actor (mu, std heads) + critic, jointly.
    pi = nets.make_netdef("mlp", (17,), [6, 6], [128, 128])
    v = nets.make_netdef("mlp", (17,), [1], [128, 128])
    ps = [nets.init_net(jax.random.PRNGKey(0), pi), nets.init_net(jax.random.PRNGKey(1), v)]
    shapes = [l["w"].shape for p in ps for l in p["torso"] + p["heads"]]
    sp = nets.erk_layer_sparsities(shapes, 0.95)
    ref = ref_erk([(s[1], s[0], s[0] * s[1]) for s in shapes], 0.95)
    np.testing.assert_allclose(sp, ref)
    out = nets.sparse_init_global(jax.random.PRNGKey(2), ps, 0.95)
    ws = [np.asarray(l["w"]) for p in out for l in p["torso"] + p["heads"]]
    for w, s in zip(ws, sp):
        assert np.all((w == 0).sum(1) == math.ceil(s * w.shape[1]))
    total = sum(w.size for w in ws)
    nonzero = sum((w != 0).sum() for w in ws)
    assert abs(nonzero / total - 0.05) < 0.02


def test_layer_norm_matches_torch_semantics():
    x = jnp.asarray(np.random.default_rng(0).normal(size=(3, 5, 5)))
    y = np.asarray(nets.layer_norm(x))
    xn = np.asarray(x)
    np.testing.assert_allclose(y, (xn - xn.mean()) / np.sqrt(xn.var() + 1e-5), rtol=1e-10)
