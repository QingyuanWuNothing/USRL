"""Rotation logging and norm projection (NaP) as a reference arm (usrl/core/rotation.py).

The ``tangent`` and ``servo`` modes were removed after the first GPU screen (see
docs/unified_framework.md, section 2.8); their tests went with them and
``test_removed_modes_and_options_are_rejected`` pins the removal.

Tests whose name starts with ``test_report_`` print measurements (run with ``-s``) and
assert only that the numbers are finite: they document behaviour, they do not claim
anything about returns.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl import nets
from usrl.agents import EnvSpec, make_agent
from usrl.config import load_preset, resolve
from usrl.core import rotation as R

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
    """The shift directions that are symmetries: a common row and a common bias for dense
    layers, only a common bias for conv layers."""
    nd, p, x = _net("minatar_cnn")
    conv, dense = p["torso"][0], p["torso"][1]
    u = jax.random.normal(jax.random.PRNGKey(3), (dense["w"].shape[1],), F64)
    shifted = {"w": dense["w"] + u[None, :], "b": dense["b"] + 0.7}
    assert _rel_change(nd, p, _with_layer(p, 1, shifted), x) < 1e-6
    assert _rel_change(nd, p, _with_layer(p, 0, {"w": conv["w"], "b": conv["b"] + 0.7}), x) < 1e-6
    assert _rel_change(nd, p, _with_layer(p, 0, {"w": conv["w"] + 0.05, "b": conv["b"]}), x) > 1e-3   # not a symmetry


def test_gradient_is_orthogonal_to_layer(enable_x64):
    """Consequence of the symmetry: <grad_l f, theta_l> = 0, so plain gradient steps are tangent."""
    nd, p, x = _net("mlp")
    g = jax.grad(lambda q: R.forward(nd, q, x)[0])(p)
    for l in range(len(nd.torso)):
        cos = R.dot(g["torso"][l], p["torso"][l]) / (R.norm(g["torso"][l]) * R.norm(p["torso"][l]))
        assert abs(float(cos)) < 1e-3


# ------------------------------------------------------------------ geometry


@pytest.mark.parametrize("arch", ["mlp", "minatar_cnn"])
def test_projection_and_tangent(arch, enable_x64):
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
        # a tangent step followed by the projection rotates by exactly arctan(|d| / R)
        new = R.project(tmap(jnp.add, theta, d), radius)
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
    for transport in (False, True):
        rot = R.Rotation({"sphere": "project", "sphere_kwargs": {"transport_trace": transport}})
        _, rs = rot.init(nd, p)
        out, z2, _ = rot.step("q", nd, rs, p, new, z)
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
    # logging only: ``radius: dense`` is an option of the projection, so nothing is rescaled
    # and the reference radius is the norm at initialization
    q, rs = R.Rotation({"rotation_log": True, "sphere_kwargs": {"radius": "dense"}}).init(nd, p)
    assert _same(p, q)
    for l in range(2):
        np.testing.assert_allclose(float(rs.radius[l]), float(R.norm(p["torso"][l])), rtol=1e-12)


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
        out, z, info = rot.step("q", nd, rs, p, new, z)
        return (out, z, rs), info

    (p, z, rs), info = jax.jit(lambda c: jax.lax.scan(body, c, jnp.arange(1, steps + 1)))((p, z0, rs))
    return nd, p, z, rs, {k: np.asarray(v) for k, v in info.items()}


def test_log_columns_on_a_synthetic_stream():
    """Logging only: ``_norm_ratio`` is ``||theta|| / R`` with R the norm at step 0, and the
    stream is not touched.  With the projection it is 1 and ``_norm`` is R."""
    size = lambda t, l: jnp.asarray([1e-3, 3e-2])[l]
    nd, p0, _ = _net("mlp", jnp.float32)
    r0 = [float(R.norm(layer)) for layer in p0["torso"]]
    _, p, z, rs, info = _synthetic(None, {}, 200, size)
    assert set(info) == {f"q_L{l}_{c}" for l in (0, 1) for c in ("norm", "norm_ratio", "rot", "radial")}
    for l in range(2):
        np.testing.assert_allclose(float(rs.radius[l]), r0[l], rtol=1e-6)
        np.testing.assert_allclose(info[f"q_L{l}_norm_ratio"], info[f"q_L{l}_norm"] / r0[l], rtol=1e-5)
        np.testing.assert_allclose(info[f"q_L{l}_norm"][-1], float(R.norm(p["torso"][l])), rtol=1e-6)
    assert info["q_L1_norm_ratio"][-1] > 1.05 > info["q_L0_norm_ratio"][-1]      # random steps add up radially
    _, p, z, rs, proj = _synthetic("project", {}, 200, size)
    for l in range(2):
        np.testing.assert_allclose(proj[f"q_L{l}_norm_ratio"], 1.0, rtol=1e-5)
        np.testing.assert_allclose(proj[f"q_L{l}_norm"], r0[l], rtol=1e-5)
        assert proj[f"q_L{l}_rot"].min() > 0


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
        R.Rotation({"sphere": "project", "sphere_kwargs": {"raduis": "dense"}})
    with pytest.raises(ValueError):
        R.Rotation({"sphere": "project", "sphere_kwargs": {"radius": "unit"}})
    off = R.Rotation({})
    assert not off.active and off.mode is None and not off.log
    nap = R.Rotation({"sphere": "project"})
    assert nap.active and nap.mode == "project" and not nap.transport and nap.radius == "init"
    assert R.Rotation({"sphere": "none", "rotation_log": True}).mode is None


@pytest.mark.parametrize("cfg", [
    {"sphere": "servo"}, {"sphere": "tangent"},
    {"sphere": "project", "sphere_kwargs": {"omega": 3e-4}},
    {"sphere": "project", "sphere_kwargs": {"s_min": 0.1, "s_max": 10.0}},
    {"sphere": "project", "sphere_kwargs": {"center": True}},
])
def test_removed_modes_and_options_are_rejected(cfg):
    """The servo and tangent modes and every servo option are gone, loudly: an old config
    must not silently run as something else."""
    with pytest.raises(ValueError):
        R.Rotation(cfg)
    assert R.MODES == (None, "none", "project")
    assert R.RotState._fields == ("radius",)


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
    init, _, _ = _rollout(method, steps=0, rotation_log=True)
    base, a0, i0 = _rollout(method)
    logged, a1, i1 = _rollout(method, rotation_log=True)
    est = [n[: -len("_step_size")] for n in i0 if n.endswith("_step_size")]
    # the only state logging adds is the reference radii, which nothing but the log reads
    assert set(logged) - set(base) == {e + "_rot" for e in est} and set(base) <= set(logged)
    assert _same(base, {k: logged[k] for k in base}), "parameters or optimizer state differ with logging on"
    np.testing.assert_array_equal(a0, a1)
    new = set(i1) - set(i0)
    assert new == {f"{e}_L{l}_{c}" for e in est for l in (0, 1) for c in ("norm", "norm_ratio", "rot", "radial")}
    for k in new:
        assert np.all(np.isfinite(i1[k])) and i1[k].shape == (300,)
    for k in i0:
        np.testing.assert_array_equal(i0[k], i1[k])
    for e in est:
        assert i1[f"{e}_L1_rot"].max() > 0 and i1[f"{e}_L1_norm"].min() > 0
        assert 0.0 <= i1[f"{e}_L1_radial"].min() and i1[f"{e}_L1_radial"].max() <= 1.0 + 1e-6
        for l in (0, 1):
            # the radius is the norm at initialization and never changes ...
            r0 = float(R.norm(init[e]["torso"][l]))
            np.testing.assert_allclose(float(logged[e + "_rot"].radius[l]), r0, rtol=1e-6)
            if r0 == 0:     # an all-zero layer (stream_q_2024's first classic-control layer): no radius, ratio logged as 0
                assert method == "stream_q_2024" and l == 0
                np.testing.assert_array_equal(i1[f"{e}_L{l}_norm_ratio"], 0.0)
                continue
            # ... and norm_ratio is the layer norm in units of it
            np.testing.assert_allclose(i1[f"{e}_L{l}_norm_ratio"], i1[f"{e}_L{l}_norm"] / r0, rtol=1e-5)
            np.testing.assert_allclose(i1[f"{e}_L{l}_norm_ratio"][-1], float(R.norm(logged[e]["torso"][l])) / r0, rtol=1e-5)


def test_logging_with_dense_radius_option_leaves_the_initial_parameters():
    """``sphere_kwargs.radius`` belongs to the projection: with logging only, init returns
    the parameters of the base preset."""
    base, _, _ = _rollout("stream_q_2026", steps=0)
    logged, _, _ = _rollout("stream_q_2026", steps=0, rotation_log=True, sphere_kwargs={"radius": "dense"})
    assert _same(base, {k: logged[k] for k in base})


def _common(method):
    return load_preset(method)["common"]


def _suites(method):
    return load_preset(method)["suites"]


def test_presets_differ_from_their_base_by_the_stated_keys_only():
    """Each preset of this study is its base plus the keys named in its header; the
    step-size change and the projection are separate presets, so a screen can tell them apart."""
    base = _common("stream_q_2026")
    for m in ("stream_q_2026_rotlog", "stream_q_2026_lr10", "stream_q_nap", "stream_q_nap_lr10", "stream_q_nap_lr10_dense"):
        assert _suites(m) == _suites("stream_q_2026") and load_preset(m)["agent"] == "stream_q"
    assert _suites("stream_ac_nap") == _suites("stream_ac_2026")
    lr10 = dict(base, optimizer_kwargs={"lr": 3.0e-3, "outer": {"beta": 0.99995}}, rotation_log=True)
    assert base["optimizer_kwargs"] == {"lr": 3.0e-4, "outer": {"beta": 0.99995}}
    assert _common("stream_q_2026_rotlog") == dict(base, rotation_log=True)
    assert _common("stream_q_2026_lr10") == lr10
    assert _common("stream_q_nap") == dict(base, sphere="project", sphere_kwargs={"transport_trace": False})
    assert _common("stream_q_nap_lr10") == dict(lr10, sphere="project", sphere_kwargs={"transport_trace": False, "radius": "init"})
    assert _common("stream_q_nap_lr10_dense") == dict(lr10, sphere="project", sphere_kwargs={"transport_trace": False, "radius": "dense"})
    assert _common("stream_ac_nap") == dict(_common("stream_ac_2026"), sphere="project", sphere_kwargs={"transport_trace": False})


@pytest.mark.parametrize("logged,base,over", [
    ("stream_q_2026_rotlog", "stream_q_2026", {}),
    ("stream_q_2026_lr10", "stream_q_2026", {"optimizer_kwargs": {"lr": 3.0e-3, "outer": {"beta": 0.99995}}}),
])
def test_logging_presets_train_like_their_unlogged_base(logged, base, over):
    ref, a_ref, _ = _rollout(base, **over)
    st, a, info = _rollout(logged)
    assert _same(ref, {k: st[k] for k in ref})
    np.testing.assert_array_equal(a, a_ref)
    assert "q_L1_norm_ratio" in info


@pytest.mark.parametrize("base,arms", [("stream_q_2026", ["stream_q_nap"]), ("stream_ac_2026", ["stream_ac_nap"]),
                                       ("stream_q_2026_lr10", ["stream_q_nap_lr10", "stream_q_nap_lr10_dense"])])
def test_arms_off_reproduce_the_base_preset(base, arms):
    ref, a_ref, i_ref = _rollout(base)
    for arm in arms:
        cfg_arm = _agent_cfg(arm)
        assert {k: v for k, v in cfg_arm.items() if k not in ("sphere", "sphere_kwargs")} == _agent_cfg(base)
        off, a_off, i_off = _rollout(arm, sphere=None)
        assert _same({k: ref[k] for k in ref}, {k: off[k] for k in ref}) and set(i_off) == set(i_ref)
        np.testing.assert_array_equal(a_ref, a_off)
        on, a_on, _ = _rollout(arm)
        assert not _same({k: ref[k] for k in ref}, {k: on[k] for k in ref})      # the arm does something


NAP_PRESETS = ["stream_q_nap", "stream_ac_nap", "stream_q_nap_lr10", "stream_q_nap_lr10_dense"]


@pytest.mark.parametrize("method", NAP_PRESETS)
def test_nap_presets_run_and_keep_the_radius(method):
    st0, _, _ = _rollout(method, steps=0)
    st, actions, info = _rollout(method, steps=400, rotation_log=True)
    assert all(np.all(np.isfinite(np.asarray(x))) for x in leaves(st) if jnp.issubdtype(x.dtype, jnp.floating))
    assert all(np.all(np.isfinite(v)) for v in info.values())
    assert not any(k.endswith(("_gain", "_cap")) for k in info)
    names = [k[:-4] for k in st if k.endswith("_rot")]
    assert names
    for name in names:
        for l, radius in enumerate(st[name + "_rot"].radius):
            np.testing.assert_allclose(float(R.norm(st[name]["torso"][l])), float(radius), rtol=1e-5)
            np.testing.assert_allclose(float(R.norm(st0[name]["torso"][l])), float(radius), rtol=1e-6)   # the initial norm
            np.testing.assert_allclose(info[f"{name}_L{l}_norm"], float(radius), rtol=1e-5)
            np.testing.assert_allclose(info[f"{name}_L{l}_norm_ratio"], 1.0, rtol=1e-5)
            if method.endswith("_dense"):
                np.testing.assert_allclose(float(radius), np.sqrt(128 / 3.0), rtol=1e-6)


def test_dense_radius_divides_the_rotation_per_step():
    """Why the dense-radius arm is the step-size control of the projection: with the norm
    fixed, the same optimizer steps rotate a layer by about R_init / R_dense as much.
    (Not exact after the first step: the two runs then see different parameters.)"""
    _, _, a = _rollout("stream_q_nap_lr10", steps=1)
    _, _, b = _rollout("stream_q_nap_lr10_dense", steps=1)
    st0, _, _ = _rollout("stream_q_nap_lr10", steps=0)
    for l in (0, 1):
        r_init, r_dense = float(st0["q_rot"].radius[l]), np.sqrt(128 / 3.0)
        assert r_dense > 2 * r_init
        np.testing.assert_allclose(b[f"q_L{l}_rot"][0] / a[f"q_L{l}_rot"][0], r_init / r_dense, rtol=0.05)


@pytest.mark.parametrize("name,arch,kind", [("stream_ac", "mlp", "continuous"), ("stream_q", "minatar_cnn", "discrete"), ("stream_rac", "mlp", "continuous")])
def test_sphere_stage_vmapped_on_other_agents(name, arch, kind):
    shape = (10, 10, 4) if arch == "minatar_cnn" else (5,)
    spec = EnvSpec(shape, kind, n_actions=3, action_dim=2, time_limit=100)
    cfg = dict(total_steps=100, arch=arch, hidden=[16] if arch == "minatar_cnn" else [16, 16], sphere="project", rotation_log=True,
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
    assert any(k.endswith("_L0_norm_ratio") for k in info)
    for est in ag.ops:
        for l, radius in enumerate(st[est + "_rot"].radius):
            np.testing.assert_allclose(jax.vmap(R.norm)(st[est]["torso"][l]), radius, rtol=1e-5)


def test_all_zero_layer_is_left_to_the_optimizer():
    """The 2026 sparse init zeroes both torso layers of a 32-unit MLP entirely: radius 0.
    The sphere stage must skip such layers (no division by zero) and change nothing."""
    for arm in ("stream_q_nap", "stream_q_nap_lr10"):
        ref, a_ref, _ = _rollout("stream_q_2026" if arm == "stream_q_nap" else "stream_q_2026_lr10", steps=100, hidden=[32, 32])
        st0, _, _ = _rollout(arm, steps=0, hidden=[32, 32])
        assert [float(r) for r in st0["q_rot"].radius] == [0.0, 0.0]
        st, a, info = _rollout(arm, steps=100, hidden=[32, 32], rotation_log=True)
        assert all(np.all(np.isfinite(np.asarray(x))) for x in leaves(st) if jnp.issubdtype(x.dtype, jnp.floating))
        assert all(np.all(np.isfinite(v)) for v in info.values())
        for x, y in zip(leaves(st["q"]), leaves(ref["q"])):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)
        np.testing.assert_array_equal(a, a_ref)
        for l in (0, 1):                                  # no radius to divide by: the ratio is logged as 0
            np.testing.assert_array_equal(info[f"q_L{l}_norm_ratio"], 0.0)
    # the same with logging only
    _, _, info = _rollout("stream_q_2026_rotlog", steps=100, hidden=[32, 32])
    assert all(np.all(np.isfinite(v)) for v in info.values())
    np.testing.assert_array_equal(info["q_L1_norm_ratio"], 0.0)


@pytest.mark.parametrize("arm", ["stream_q_nap", "stream_q_nap_lr10_dense"])
def test_dense_radius_keeps_an_all_zero_layer_disabled(arm):
    """``radius: dense`` must not give an all-zero layer a positive radius: its first
    nonzero update would be scaled up to the full dense radius."""
    kw = dict(hidden=[32, 32], sphere_kwargs={"radius": "dense"})
    ref, a_ref, _ = _rollout("stream_q_2026" if arm == "stream_q_nap" else "stream_q_2026_lr10", steps=100, hidden=[32, 32])
    st0, _, _ = _rollout(arm, steps=0, **kw)
    assert [float(r) for r in st0["q_rot"].radius] == [0.0, 0.0]
    st, a, _ = _rollout(arm, steps=100, **kw)
    for x, y in zip(leaves(st["q"]), leaves(ref["q"])):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(a, a_ref)


# ------------------------------------------------------------------ reports (not claims)


def test_report_layer_norm_growth_in_a_short_run(tmp_path, capsys):
    """The diagnostic in miniature: CartPole for a few thousand steps at the preset step size
    and at 10x.  REPORTS the layer norms in units of their initial value; a run this short
    cannot decide anything about returns."""
    pd = pytest.importorskip("pandas")
    from usrl.runner import run

    steps = 6000
    cols = [f"q_L{l}_{c}" for l in (0, 1) for c in ("norm", "norm_ratio", "rot", "radial")]
    for method in ("stream_q_2026_rotlog", "stream_q_2026_lr10"):
        out = run(method, "CartPole-v1", [0, 1], total_steps=steps, out_dir=str(tmp_path), log_interval=1000, verbose=False, device="cpu")
        d = pd.read_csv(out / "diagnostics.csv")
        assert set(cols) <= set(d.columns) and np.isfinite(d[cols].to_numpy()).all()
        mean = d.groupby("step")[cols].mean()
        with capsys.disabled():
            print(f"\n[report] {method}, CartPole-v1, {steps} steps, 2 seeds (interval means)")
            print(mean.to_string(float_format=lambda v: f"{v:.3e}"))
            for l in (0, 1):
                r0, r1 = mean[f"q_L{l}_rot"].iloc[0], mean[f"q_L{l}_rot"].iloc[-1]
                print(f"[report] layer {l}: norm / initial norm in the last interval {mean[f'q_L{l}_norm_ratio'].iloc[-1]:.4f}, "
                      f"rotation/step {r0:.2e} -> {r1:.2e} ({r1 / r0:.2f}x)")


@pytest.mark.parametrize("method", NAP_PRESETS + ["stream_q_2026_rotlog", "stream_q_2026_lr10"])
def test_new_presets_run_end_to_end(method, tmp_path):
    import json

    from usrl.runner import run

    out = run(method, "CartPole-v1", [0, 1], suite="classic", total_steps=1000, out_dir=str(tmp_path), log_interval=500,
              verbose=False, overrides=["agent.rotation_log=true"], device="cpu")
    status = json.loads((out / "status.json").read_text())
    assert status["finished"] and status["step"] == 1000 and status["diverged"] == {}
