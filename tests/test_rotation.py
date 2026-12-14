"""Rotation logging, norm projection (NaP) and the rotation servo (usrl/core/rotation.py).

Tests whose name starts with ``test_report_`` print measurements (run with ``-s``) and
assert only that the numbers are finite: they document behaviour, they do not claim the
method works.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl import nets
from usrl.agents import EnvSpec, make_agent
from usrl.config import load_preset, resolve
from usrl.core import rotation as R
from usrl.core.operator import from_preset

tmap = jax.tree_util.tree_map
leaves = jax.tree_util.tree_leaves
F64 = jnp.float64


@pytest.fixture
def enable_x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def _net(arch="mlp", dtype=F64, seed=0):
    if arch == "mlp":
        nd = nets.make_netdef("mlp", (6,), [3], (16, 16))
        x = jax.random.normal(jax.random.PRNGKey(9), (6,), dtype)
    else:
        nd = nets.make_netdef("minatar_cnn", (10, 10, 4), [3], (16,))
        x = jax.random.normal(jax.random.PRNGKey(9), (10, 10, 4), dtype)
    # nonzero biases: with the repo's zero bias init a weight-only rescaling would look
    # like a symmetry, which it is not once the biases have moved
    p = nets.init_net(jax.random.PRNGKey(seed), nd, bias_init="torch", dtype=dtype)
    return nd, p, x


def _with_layer(p, l, layer):
    torso = list(p["torso"])
    torso[l] = layer
    return dict(p, torso=torso)


def _rel_change(nd, p, q, x):
    a, b = R.forward(nd, p, x), R.forward(nd, q, x)
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(a)))


# ------------------------------------------------------------------ the invariance group


@pytest.mark.parametrize("arch", ["mlp", "minatar_cnn"])
def test_scale_invariance_holds_for_whole_layer_only(arch, enable_x64):
    nd, p, x = _net(arch)
    for l in range(len(nd.torso)):
        layer = p["torso"][l]
        for c in (0.3, 3.0):
            # relied on: (W, b) -> c (W, b).  Exact up to the LayerNorm eps = 1e-5.
            # (measured here: at most 2.4e-4 relative, largest when the layer is scaled down)
            assert _rel_change(nd, p, _with_layer(p, l, R.scale(jnp.asarray(c), layer)), x) < 5e-4
            # not relied on, and not a symmetry: the weight without the bias ...
            assert _rel_change(nd, p, _with_layer(p, l, {"w": c * layer["w"], "b": layer["b"]}), x) > 5e-3
            # ... or per unit, here half of the units (LayerNorm normalizes over all units jointly)
            n = layer["w"].shape[0]
            unit = jnp.where(jnp.arange(n) < n // 2, c, 1.0)
            per_unit = {"w": layer["w"] * unit.reshape((-1,) + (1,) * (layer["w"].ndim - 1)), "b": layer["b"] * unit}
            assert _rel_change(nd, p, _with_layer(p, l, per_unit), x) > 5e-3
    # heads are not scale-invariant
    heads = [R.scale(jnp.asarray(3.0), p["heads"][0])]
    assert _rel_change(nd, p, dict(p, heads=heads), x) > 1e-1


def test_scale_invariance_needs_layer_norm(enable_x64):
    nd = nets.make_netdef("mlp", (6,), [3], (16, 16), layer_norm=False)
    p = nets.init_net(jax.random.PRNGKey(0), nd, bias_init="torch", dtype=F64)
    x = jax.random.normal(jax.random.PRNGKey(9), (6,), F64)
    assert R.sphere_layers(nd) == ()
    assert _rel_change(nd, p, _with_layer(p, 0, R.scale(jnp.asarray(3.0), p["torso"][0])), x) > 1e-1


def test_shift_gauge_dense_and_conv(enable_x64):
    """The ``center`` ablation removes exactly the shift directions that are symmetries:
    a common row and a common bias for dense layers, only a common bias for conv layers."""
    nd, p, x = _net("minatar_cnn")
    conv, dense = p["torso"][0], p["torso"][1]
    u = jax.random.normal(jax.random.PRNGKey(3), (dense["w"].shape[1],), F64)
    shifted = {"w": dense["w"] + u[None, :], "b": dense["b"] + 0.7}
    assert _rel_change(nd, p, _with_layer(p, 1, shifted), x) < 1e-6
    np.testing.assert_allclose(R.center(shifted)["w"], R.center(dense)["w"], atol=1e-12)
    assert _rel_change(nd, p, _with_layer(p, 0, {"w": conv["w"], "b": conv["b"] + 0.7}), x) < 1e-6
    assert _rel_change(nd, p, _with_layer(p, 0, {"w": conv["w"] + 0.05, "b": conv["b"]}), x) > 1e-3   # not a symmetry
    np.testing.assert_array_equal(R.center(conv)["w"], conv["w"])


def test_gradient_is_orthogonal_to_layer(enable_x64):
    """Consequence of the symmetry: <grad_l f, theta_l> = 0, so plain gradient steps are tangent."""
    nd, p, x = _net("mlp")
    g = jax.grad(lambda q: R.forward(nd, q, x)[0])(p)
    for l in range(len(nd.torso)):
        cos = R.dot(g["torso"][l], p["torso"][l]) / (R.norm(g["torso"][l]) * R.norm(p["torso"][l]))
        assert abs(float(cos)) < 1e-3


# ------------------------------------------------------------------ geometry


@pytest.mark.parametrize("arch", ["mlp", "minatar_cnn"])
def test_projection_tangent_retraction(arch, enable_x64):
    nd, p, x = _net(arch)
    key = jax.random.PRNGKey(4)
    for l in range(len(nd.torso)):
        theta = p["torso"][l]
        radius = R.norm(theta)
        moved = tmap(lambda a, k=key: 1.1 * a + 0.3 * jax.random.normal(k, a.shape, a.dtype) * jnp.abs(a).mean(), theta)
        # projection: norm fixed, direction (hence the function) unchanged
        proj = R.project(moved, radius)
        np.testing.assert_allclose(float(R.norm(proj)), float(radius), rtol=1e-12)
        assert _rel_change(nd, _with_layer(p, l, moved), _with_layer(p, l, proj), x) < 1e-3
        assert float(R.rotation(moved, proj)) < 1e-7
        # tangent projection removes the radial component and nothing else
        delta = tmap(lambda a, b: a - b, moved, theta)
        d = R.tangent(delta, theta)
        assert abs(float(R.dot(d, theta))) < 1e-12 * float(R.norm(d) * radius)
        assert float(R.radial_share(delta, theta)) > 1e-4 and float(R.radial_share(d, theta)) < 1e-20
        np.testing.assert_allclose(float(R.dot(d, d) + R.dot(delta, theta) ** 2 / radius**2), float(R.dot(delta, delta)), rtol=1e-10)
        # retraction: exact norm, and a rotation of exactly arctan(|d| / R)
        new = R.retract(theta, d, radius)
        np.testing.assert_allclose(float(R.norm(new)), float(radius), rtol=1e-12)
        np.testing.assert_allclose(float(R.rotation(theta, new)), float(jnp.arctan(R.norm(d) / radius)), rtol=1e-9)


def test_rotation_is_accurate_for_tiny_angles_in_float32():
    nd, p, _ = _net("mlp", jnp.float32)
    theta = p["torso"][1]
    d = R.tangent(tmap(lambda a: jnp.ones_like(a), theta), theta)
    for angle in (1e-2, 1e-4, 1e-6):
        step = R.scale(jnp.float32(angle) * R.norm(theta) / R.norm(d), d)
        new = tmap(jnp.add, theta, step)
        np.testing.assert_allclose(float(R.rotation(theta, new)), angle, rtol=2e-2)


def test_sparse_zeros_stay_zero_under_sphere_stage():
    """Weights that are zero and that the optimizer does not move stay exactly zero."""
    nd = nets.make_netdef("mlp", (6,), [3], (16, 16))
    p = nets.apply_init_scheme(jax.random.PRNGKey(1), [nets.init_net(jax.random.PRNGKey(0), nd)], "sparse_2024", 0.9)[0]
    mask = tmap(lambda a: a != 0, p)
    new = tmap(lambda a, m: a + 1e-2 * m * jnp.sign(a), p, mask)
    z = tmap(lambda a, m: m * jnp.ones_like(a), p, mask)
    for mode in ("project", "tangent", "servo"):
        rot = R.Rotation({"sphere": mode, "sphere_kwargs": {"transport_trace": True}})
        _, rs = rot.init(nd, p)
        out, z2, _, _ = rot.step("q", nd, rs, p, new, z)
        for l in range(2):
            for k in ("w", "b"):
                assert not np.any(np.asarray(out["torso"][l][k])[~np.asarray(mask["torso"][l][k])])
                assert not np.any(np.asarray(z2["torso"][l][k])[~np.asarray(mask["torso"][l][k])])
        for a, b in zip(leaves(out["heads"]), leaves(new["heads"])):   # heads untouched
            np.testing.assert_array_equal(a, b)


def test_dense_radius_rescales_without_changing_the_function(enable_x64):
    nd, p, x = _net("mlp")
    p = nets.apply_init_scheme(jax.random.PRNGKey(1), [p], "sparse_2024", 0.9)[0]
    q, rs = R.Rotation({"sphere": "project", "sphere_kwargs": {"radius": "dense"}}).init(nd, p)
    for l in range(2):
        np.testing.assert_allclose(float(R.norm(q["torso"][l])), np.sqrt(16 / 3.0), rtol=1e-12)
        np.testing.assert_allclose(float(rs.radius[l]), np.sqrt(16 / 3.0), rtol=1e-12)
    assert _rel_change(nd, p, q, x) < 1e-3
    # the reference value is the norm of an unsparsified default init (zero biases)
    dense = nets.init_net(jax.random.PRNGKey(5), nets.make_netdef("mlp", (64,), [3], (512,)), dtype=F64)
    np.testing.assert_allclose(float(R.norm(dense["torso"][0])), R.dense_radius(dense["torso"][0]), rtol=2e-2)


# ------------------------------------------------------------------ the stage on a synthetic stream


def _synthetic(mode, kwargs, steps, scale_fn, seed=0, dtype=jnp.float32):
    """Feed ``Rotation.step`` proposals ``theta + scale_fn(t, l) * noise`` and return the
    per-step info plus the final (params, trace, state)."""
    nd, p, _ = _net("mlp", dtype, seed)
    rot = R.Rotation({"sphere": mode, "rotation_log": True, "sphere_kwargs": kwargs})
    p, rs = rot.init(nd, p)
    z0 = tmap(jnp.ones_like, p)

    def body(carry, t):
        p, z, rs = carry
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed + 100), t), 4)
        torso = [tmap(lambda a, k=keys[l], l=l: a + jnp.asarray(scale_fn(t, l)).astype(a.dtype) * jax.random.normal(jax.random.fold_in(k, a.ndim), a.shape, a.dtype), layer)
                 for l, layer in enumerate(p["torso"])]
        new = dict(p, torso=torso)
        z = tmap(lambda a: 0.8 * a + 1.0, z)
        out, z, rs, info = rot.step("q", nd, rs, p, new, z)
        return (out, z, rs), info

    (p, z, rs), info = jax.jit(lambda c: jax.lax.scan(body, c, jnp.arange(1, steps + 1)))((p, z0, rs))
    return nd, p, z, rs, {k: np.asarray(v) for k, v in info.items()}


def test_servo_holds_the_target_rotation_at_steady_state():
    """Layers whose proposals differ 30x in size, and whose size also fluctuates 4x from
    step to step, all end up with RMS rotation omega."""
    omega = 1e-3
    size = lambda t, l: jnp.asarray([3e-5, 1e-3])[l] * (1.0 + 3.0 * (t % 7 == 0))
    nd, p, z, rs, info = _synthetic("servo", {"omega": omega, "s_min": 1e-3, "s_max": 1e3, "omega_max_ratio": 100.0}, 6000, size)
    for l in range(2):
        rms = np.sqrt(np.mean(info[f"q_L{l}_rot"][3000:] ** 2))
        np.testing.assert_allclose(rms, omega, rtol=0.05)
        assert info[f"q_L{l}_cap"][3000:].sum() == 0
        np.testing.assert_allclose(info[f"q_L{l}_norm"], float(rs.radius[l]), rtol=1e-5)   # radius never drifts
        assert info[f"q_L{l}_radial"].max() < 1.0
        # transport: the trace is tangent at the new point
        zl, th = z["torso"][l], p["torso"][l]
        assert abs(float(R.dot(zl, th))) < 1e-4 * float(R.norm(zl) * R.norm(th))
    # the two layers needed very different gains to get there
    assert np.median(info["q_L0_gain"][3000:]) > 10 * np.median(info["q_L1_gain"][3000:])


def test_servo_gain_respects_clip_and_cap():
    omega = 1e-3
    # (a) proposals far too small / far too large for the clip: the gain sits on the bound
    size = lambda t, l: jnp.asarray([1e-7, 1e-1])[l]
    _, _, _, _, info = _synthetic("servo", {"omega": omega, "s_min": 0.5, "s_max": 4.0, "omega_max_ratio": 1e9}, 500, size)
    for l in range(2):
        g = info[f"q_L{l}_gain"]
        assert g[0] == 1.0                              # first step: no statistics yet, the optimizer's own step
        assert g.min() >= 0.5 and g.max() <= 4.0
    np.testing.assert_allclose(info["q_L0_gain"][10:], 4.0)
    np.testing.assert_allclose(info["q_L1_gain"][10:], 0.5)
    assert np.sqrt(np.mean(info["q_L0_rot"][10:] ** 2)) < 0.01 * omega      # s_max reached: target NOT met
    # (b) a 1000x spike every 500 steps: no step rotates by more than arctan(omega_max)
    size = lambda t, l: 1e-4 * (1.0 + 999.0 * (t % 500 == 0))
    kw = {"omega": omega, "s_min": 1e-3, "s_max": 1e3, "omega_max_ratio": 10.0, "beta": 0.99}
    _, _, _, _, info = _synthetic("servo", kw, 2000, size)
    for l in range(2):
        rot, cap = info[f"q_L{l}_rot"], info[f"q_L{l}_cap"]
        assert rot.max() <= np.arctan(10.0 * omega) * (1 + 1e-3)
        assert cap[499::500].all() and cap.sum() >= 4
        np.testing.assert_allclose(rot[499::500], np.arctan(10.0 * omega), rtol=1e-3)
    # without the cap the same spikes rotate the layer much further
    _, _, _, _, free = _synthetic("servo", dict(kw, omega_max_ratio=1e9), 2000, size)
    assert free["q_L1_rot"].max() > 10 * info["q_L1_rot"].max()


def test_servo_schedule():
    rot = R.Rotation({"sphere": "servo", "sphere_kwargs": {"omega": 2e-3, "schedule_p": 0.5, "T0": 100.0, "f_min": 0.25}})
    t = jnp.asarray([0.0, 300.0, 1e9])
    np.testing.assert_allclose(rot.omega_t(t), [2e-3, 1e-3, 5e-4], rtol=1e-6)
    const = R.Rotation({"sphere": "servo", "sphere_kwargs": {"omega": 2e-3}})
    np.testing.assert_allclose(const.omega_t(t), 2e-3, rtol=1e-6)


def test_project_arm_leaves_a_radial_trace_unless_transported():
    size = lambda t, l: 1e-3
    for transport in (False, True):
        _, p, z, rs, info = _synthetic("project", {"transport_trace": transport}, 50, size)
        for l in range(2):
            np.testing.assert_allclose(float(R.norm(p["torso"][l])), float(rs.radius[l]), rtol=1e-6)
            cos = abs(float(R.dot(z["torso"][l], p["torso"][l]) / (R.norm(z["torso"][l]) * R.norm(p["torso"][l]))))
            assert (cos < 1e-5) if transport else (cos > 1e-3)


def test_config_validation():
    with pytest.raises(ValueError):
        R.Rotation({"sphere": "sphere"})
    with pytest.raises(ValueError):
        R.Rotation({"sphere": "servo", "sphere_kwargs": {"omga": 1e-3}})
    with pytest.raises(ValueError):
        R.Rotation({"sphere": "servo", "sphere_kwargs": {"s_min": 2.0, "s_max": 1.0}})
    off = R.Rotation({})
    assert not off.active and off.mode is None and not off.log


# ------------------------------------------------------------------ agents


def _agent_cfg(method, **over):
    cfg = dict(resolve(load_preset(method), "classic", "CartPole-v1")["agent_cfg"], total_steps=1000)
    cfg.update(over)
    return cfg


def _rollout(method, steps=300, seed=0, **over):
    """A fixed stream of transitions (the same for every configuration) through
    ``agent.update``: returns (final state, actions, summed info)."""
    spec = EnvSpec((4,), "discrete", n_actions=2, time_limit=500)
    ag = make_agent(load_preset(method)["agent"], _agent_cfg(method, **over), spec)
    st = ag.init(jax.random.PRNGKey(seed))
    obs = jax.random.normal(jax.random.PRNGKey(seed + 1), (steps + 1, 4))
    rew = jax.random.normal(jax.random.PRNGKey(seed + 2), (steps,))
    if steps == 0:
        return st, None, {}
    st, s0 = ag.reset_obs(st, obs[0])
    st, a0 = ag.act(st, s0, jax.random.PRNGKey(seed + 3))

    def body(carry, i):
        st, s, a = carry
        term = (i % 37) == 36
        st, s2, r = ag.observe(st, obs[i + 1], rew[i], term, False)
        st, a2, info = ag.update(st, s, a, r, s2, term, False, jax.random.fold_in(jax.random.PRNGKey(seed + 4), i))
        return (st, s2, a2), (a2, info)

    (st, _, _), (actions, info) = jax.jit(lambda c: jax.lax.scan(body, c, jnp.arange(steps)))((st, s0, a0))
    return st, np.asarray(actions), {k: np.asarray(v) for k, v in info.items()}


def _same(a, b):
    la, lb = leaves(a), leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


@pytest.mark.parametrize("method", ["stream_q_2026", "stream_ac_2026", "stream_q_2024"])
def test_logging_does_not_change_training(method):
    base, a0, i0 = _rollout(method)
    logged, a1, i1 = _rollout(method, rotation_log=True)
    assert set(base) == set(logged)                      # logging adds no learner state
    assert _same(base, logged), "parameters or optimizer state differ with logging on"
    np.testing.assert_array_equal(a0, a1)
    est = [n[: -len("_step_size")] for n in i0 if n.endswith("_step_size")]
    new = set(i1) - set(i0)
    assert new == {f"{e}_L{l}_{c}" for e in est for l in (0, 1) for c in ("norm", "rot", "radial")}
    for k in new:
        assert np.all(np.isfinite(i1[k])) and i1[k].shape == (300,)
    for e in est:
        assert i1[f"{e}_L1_rot"].max() > 0 and i1[f"{e}_L1_norm"].min() > 0
        assert 0.0 <= i1[f"{e}_L1_radial"].min() and i1[f"{e}_L1_radial"].max() <= 1.0 + 1e-6


@pytest.mark.parametrize("base,arms", [("stream_q_2026", ["stream_q_nap", "stream_q_servo"]), ("stream_ac_2026", ["stream_ac_nap", "stream_ac_servo"])])
def test_arms_off_reproduce_the_base_preset(base, arms):
    ref, a_ref, i_ref = _rollout(base)
    for arm in arms:
        cfg_arm = _agent_cfg(arm)
        assert {k: v for k, v in cfg_arm.items() if k not in ("sphere", "sphere_kwargs")} == _agent_cfg(base)
        off, a_off, i_off = _rollout(arm, sphere=None)
        assert _same(ref, off) and set(i_off) == set(i_ref)
        np.testing.assert_array_equal(a_ref, a_off)
        on, a_on, _ = _rollout(arm)
        assert not _same({k: ref[k] for k in ref}, {k: on[k] for k in ref})      # the arm does something


@pytest.mark.parametrize("method", ["stream_q_nap", "stream_q_servo", "stream_ac_nap", "stream_ac_servo"])
def test_new_presets_run_and_keep_the_radius(method):
    st0, _, _ = _rollout(method, steps=0)
    st, actions, info = _rollout(method, steps=400, rotation_log=True)
    assert all(np.all(np.isfinite(np.asarray(x))) for x in leaves(st) if jnp.issubdtype(x.dtype, jnp.floating))
    assert all(np.all(np.isfinite(v)) for v in info.values())
    for name in [k[:-4] for k in st if k.endswith("_rot")]:
        for l, radius in enumerate(st[name + "_rot"].radius):
            np.testing.assert_allclose(float(R.norm(st[name]["torso"][l])), float(radius), rtol=1e-5)
            np.testing.assert_allclose(float(R.norm(st0[name]["torso"][l])), float(radius), rtol=1e-6)   # the initial norm
            np.testing.assert_allclose(info[f"{name}_L{l}_norm"], float(radius), rtol=1e-5)
        assert int(st[name + "_rot"].t) == 400
        if method.endswith("servo"):
            g, capped = info[f"{name}_L1_gain"], info[f"{name}_L1_cap"] > 0
            assert g.max() <= 10.0 + 1e-6
            assert g[~capped].min() >= 0.1 - 1e-6        # the hard cap may take the gain below s_min
            assert info[f"{name}_L1_rot"].max() <= np.arctan(10 * 3e-4) * (1 + 1e-3)


@pytest.mark.parametrize("name,arch,kind", [("stream_ac", "mlp", "continuous"), ("stream_q", "minatar_cnn", "discrete"), ("stream_rac", "mlp", "continuous")])
def test_sphere_stage_vmapped_on_other_agents(name, arch, kind):
    shape = (10, 10, 4) if arch == "minatar_cnn" else (5,)
    spec = EnvSpec(shape, kind, n_actions=3, action_dim=2, time_limit=100)
    cfg = dict(total_steps=100, arch=arch, hidden=[16] if arch == "minatar_cnn" else [16, 16], sphere="servo", rotation_log=True,
               init="dense")   # the sparse init would zero these small layers entirely (radius 0: skipped)
    ag = make_agent(name, cfg, spec)
    n = 3
    st = jax.vmap(ag.init)(jax.random.split(jax.random.PRNGKey(0), n))
    s = jax.random.normal(jax.random.PRNGKey(5), (n,) + shape)
    st, a = jax.vmap(ag.act)(st, s, jax.random.split(jax.random.PRNGKey(1), n))
    f = jax.jit(jax.vmap(ag.update))
    for i in range(5):
        st, a, info = f(st, s, a, jnp.ones(n), s, jnp.zeros(n, bool), jnp.zeros(n, bool), jax.random.split(jax.random.PRNGKey(2 + i), n))
    assert all(np.all(np.isfinite(np.asarray(v))) for v in info.values())
    assert any(k.endswith("_L0_gain") for k in info)
    for est in ag.ops:
        for l, radius in enumerate(st[est + "_rot"].radius):
            np.testing.assert_allclose(jax.vmap(R.norm)(st[est]["torso"][l]), radius, rtol=1e-5)


def test_all_zero_layer_is_left_to_the_optimizer():
    """The 2026 sparse init zeroes both torso layers of a 32-unit MLP entirely: radius 0.
    The sphere stage must skip such layers (no division by zero) and change nothing."""
    ref, a_ref, _ = _rollout("stream_q_2026", steps=100, hidden=[32, 32])
    for arm in ("stream_q_nap", "stream_q_servo"):
        st0, _, _ = _rollout(arm, steps=0, hidden=[32, 32])
        assert [float(r) for r in st0["q_rot"].radius] == [0.0, 0.0]
        st, a, info = _rollout(arm, steps=100, hidden=[32, 32], rotation_log=True)
        assert all(np.all(np.isfinite(np.asarray(x))) for x in leaves(st) if jnp.issubdtype(x.dtype, jnp.floating))
        assert all(np.all(np.isfinite(v)) for v in info.values())
        for x, y in zip(leaves(st["q"]), leaves(ref["q"])):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)
        np.testing.assert_array_equal(a, a_ref)


@pytest.mark.parametrize("arm", ["stream_q_nap", "stream_q_servo"])
def test_dense_radius_keeps_an_all_zero_layer_disabled(arm):
    """``radius: dense`` must not give an all-zero layer a positive radius: its first
    nonzero update would be scaled up to the full dense radius."""
    kw = dict(hidden=[32, 32], sphere_kwargs={"radius": "dense"})
    ref, a_ref, _ = _rollout("stream_q_2026", steps=100, hidden=[32, 32])
    st0, _, _ = _rollout(arm, steps=0, **kw)
    assert [float(r) for r in st0["q_rot"].radius] == [0.0, 0.0]
    st, a, _ = _rollout(arm, steps=100, **kw)
    for x, y in zip(leaves(st["q"]), leaves(ref["q"])):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(a, a_ref)


# ------------------------------------------------------------------ reports (not claims)


def _quiet_phase(mode, kwargs, quiet_scale, seed, phase=(4000, 12000)):
    """Semi-synthetic stream: the real StreamingOptimizer operator on a LayerNorm MLP, with
    gradients of the output at random inputs and a signal delta that is pure zero-mean
    noise.  Phase 1 has |delta| ~ 1; in the quiet phase delta is ``quiet_scale`` times
    smaller (no reward, only bootstrap noise).  Returns, for the last torso layer: the mean
    rotation per step late in phase 1 and in the last quarter of the quiet phase, the
    rotation path length and the net displacement angle over the quiet phase, and the
    largest gain."""
    nd = nets.make_netdef("mlp", (6,), [1], (32, 32))
    p = nets.apply_init_scheme(jax.random.PRNGKey(seed + 1), [nets.init_net(jax.random.PRNGKey(seed), nd)], "sparse_2026", 0.9)[0]
    op = from_preset("streaming_v3", defaults={"gamma": 0.99, "lamda": 0.8}, lr=1e-3)
    rot = R.Rotation({"sphere": mode, "rotation_log": True, "sphere_kwargs": kwargs})
    rs = None
    if rot.mode is not None:
        p, rs = rot.init(nd, p)
    n1, n2 = phase

    def body(carry, t):
        p, opt, rs = carry
        kx, kd = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed + 7), t))
        x = jax.random.normal(kx, (6,))
        g = jax.grad(lambda q: nets.net_apply(nd, q, x)[0][0])(p)
        delta = jax.random.normal(kd, ()) * jnp.where(t > n1, quiet_scale, 1.0)
        new, opt, _ = op.update(opt, p, g, delta)
        out, z, rs2, info = rot.step("v", nd, rs, p, new, opt.z)
        if rot.mode is not None:
            opt, rs = opt._replace(z=z), rs2
        return (out, opt, rs), (info["v_L1_rot"], info.get("v_L1_gain", jnp.float32(1.0)), out["torso"][1])

    run = jax.jit(lambda c: jax.lax.scan(body, c, jnp.arange(1, n1 + n2 + 1)))
    _, (rots, gains, thetas) = run((p, op.init(p), rs))
    rots, gains = np.asarray(rots), np.asarray(gains)
    start = tmap(lambda a: a[n1 - 1], thetas)
    end = tmap(lambda a: a[-1], thetas)
    return {"busy_rot": float(rots[n1 // 2:n1].mean()), "late_rot": float(rots[-(n2 // 4):].mean()), "quiet_path": float(rots[n1:].sum()),
            "quiet_net": float(R.rotation(start, end)), "max_gain": float(gains[n1:].max())}


ARMS = {
    "baseline": (None, {}),
    "project (NaP)": ("project", {}),
    "tangent": ("tangent", {}),
    "servo s_max=10": ("servo", {"s_max": 10.0}),
    "servo s_max=1e6 (unclipped)": ("servo", {"s_max": 1e6, "s_min": 1e-6}),
}


def test_report_servo_amplifies_noise_in_a_quiet_phase(capsys):
    """REPORTS the red team's concern; asserts nothing about the outcome.  When the signal
    is pure noise and becomes 30x smaller, a per-weight-normalised optimizer's steps
    shrink with it.  The servo raises its gain to keep rotating at omega, so it moves the
    weights on noise; the clip s_max bounds the factor."""
    omega_runs = _quiet_phase(None, {}, 1.0 / 30.0, 0)
    omega = omega_runs["busy_rot"]                      # servo target matched to the baseline's busy-phase rotation
    rows = {}
    for label, (mode, kw) in ARMS.items():
        kw = dict(kw, omega=omega) if mode == "servo" else kw
        res = [_quiet_phase(mode, kw, 1.0 / 30.0, seed) for seed in (0, 1)]
        rows[label] = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    ref = rows["project (NaP)"]
    with capsys.disabled():
        print(f"\n[report] quiet phase (delta is noise, 30x smaller), 12000 steps, last LayerNorm layer, 2 seeds, omega = {omega:.2e}")
        print(f"{'arm':30s} {'busy rot/step':>14s} {'late quiet rot':>15s} {'quiet path':>11s} {'quiet net':>10s} {'max gain':>9s} {'late / NaP':>11s} {'path / NaP':>11s} {'net / NaP':>10s}")
        for label, r in rows.items():
            print(f"{label:30s} {r['busy_rot']:14.3e} {r['late_rot']:15.3e} {r['quiet_path']:11.4f} {r['quiet_net']:10.4f} {r['max_gain']:9.1f} "
                  f"{r['late_rot'] / ref['late_rot']:11.2f} {r['quiet_path'] / ref['quiet_path']:11.2f} {r['quiet_net'] / ref['quiet_net']:10.2f}")
    assert all(np.isfinite(v) for r in rows.values() for v in r.values())
    assert rows["servo s_max=10"]["max_gain"] <= 10.0 + 1e-5       # the clip is the only guarantee tested here


def test_report_layer_norm_growth_in_a_short_run(tmp_path, capsys):
    """Step 0 in miniature: stream_q_2026 on CartPole for a few thousand steps with logging
    on.  REPORTS whether the layer norms grow; a run this short cannot decide the question."""
    pd = pytest.importorskip("pandas")
    from usrl.runner import run

    steps = 6000
    out = run("stream_q_2026", "CartPole-v1", [0, 1], total_steps=steps, out_dir=str(tmp_path), log_interval=1000,
              verbose=False, overrides=["agent.rotation_log=true"], device="cpu")
    d = pd.read_csv(out / "diagnostics.csv")
    cols = ["q_L0_norm", "q_L1_norm", "q_L0_rot", "q_L1_rot", "q_L0_radial", "q_L1_radial"]
    assert set(cols) <= set(d.columns) and np.isfinite(d[cols].to_numpy()).all()
    mean = d.groupby("step")[cols].mean()
    with capsys.disabled():
        print(f"\n[report] stream_q_2026, CartPole-v1, {steps} steps, 2 seeds (interval means)")
        print(mean.to_string(float_format=lambda v: f"{v:.3e}"))
        for l in (0, 1):
            first, last = mean[f"q_L{l}_norm"].iloc[0], mean[f"q_L{l}_norm"].iloc[-1]
            r0, r1 = mean[f"q_L{l}_rot"].iloc[0], mean[f"q_L{l}_rot"].iloc[-1]
            print(f"[report] layer {l}: norm {first:.4f} -> {last:.4f} ({last / first:.4f}x), rotation/step {r0:.2e} -> {r1:.2e} ({r1 / r0:.2f}x)")


@pytest.mark.parametrize("method", ["stream_q_nap", "stream_q_servo", "stream_ac_nap", "stream_ac_servo"])
def test_new_presets_run_end_to_end(method, tmp_path):
    import json

    from usrl.runner import run

    out = run(method, "CartPole-v1", [0, 1], suite="classic", total_steps=1000, out_dir=str(tmp_path), log_interval=500,
              verbose=False, overrides=["agent.rotation_log=true"], device="cpu")
    status = json.loads((out / "status.json").read_text())
    assert status["finished"] and status["step"] == 1000 and status["diverged"] == {}
