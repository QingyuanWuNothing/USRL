"""Closed-form checks of the follow-up streaming methods' update rules."""

import jax
import jax.numpy as jnp
import numpy as np

from usrl.agents import EnvSpec, make_agent
from usrl.agents.q import c51_project
from usrl.core.operator import from_preset
from usrl.core.signals import center_offset, popart_step, unnormalize

SPEC = EnvSpec(obs_shape=(4,), action_kind="discrete", n_actions=2, suite="classic", env_id="CartPole-v1")


def test_c51_projection_conserves_mass_and_mean():
    atoms = jnp.linspace(-10.0, 10.0, 51)
    p = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(0), (51,)) * 0.1)
    m = c51_project(p, 0.37, 0.5, atoms, -10.0, 10.0)
    assert np.isclose(float(m.sum()), 1.0, atol=1e-5)
    # no clipping happens for discount 0.5, so the mean is exactly r + γ E[z]
    assert np.isclose(float(m @ atoms), 0.37 + 0.5 * float(p @ atoms), atol=1e-4)


def test_intentional_first_step_moves_linear_prediction_by_eta_delta():
    opt = from_preset("intentional", gamma=0.99, lamda=0.0)
    w = {"w": jnp.array([0.3, -0.2, 0.1])}
    x = jnp.array([1.0, 2.0, -0.5])
    st = opt.init(w)
    delta = jnp.asarray(0.8)
    w2, st, _ = opt.update(st, w, {"w": x}, delta, False)
    assert np.isclose(float(w2["w"] @ x - w["w"] @ x), 0.25 * 0.8, rtol=1e-3)


def test_aq_lambda_step():
    opt = from_preset("aq_lambda", lr=0.1, gamma=0.5, lamda=0.5)
    w = {"w": jnp.zeros(2)}
    g = {"w": jnp.array([1.0, -2.0])}
    w2, st, _ = opt.update(opt.init(w), w, g, jnp.asarray(5.0), False)  # δ clipped to 1
    v = 0.75 * jnp.square(g["w"])
    np.testing.assert_allclose(w2["w"], 0.1 * 1.0 * g["w"] / (jnp.sqrt(v) + 0.1), rtol=1e-5)


def test_differential_offset_bias_unit_form():
    class A:
        gamma = 0.9
        cfg = {"reward_center_eta": 1.0}

    st = {"center_b": jnp.asarray(2.0)}
    assert float(center_offset(A, st, 0.0)) == -2.0          # terminal: δ = r - b - Q^Δ(s,a)
    assert np.isclose(float(center_offset(A, st, 1.0)), -0.2)  # (γ - 1) b


def test_qrc_sgd_lambda0_is_tdc():
    cfg = {"total_steps": 100, "step_rule": "sgd", "lr": 0.1, "h_lr": 0.05, "lamda": 0.0, "act_first": False,
           "reg": "weights", "beta_reg": 1.0, "normalize_obs": False, "reward_scaling": None, "init": "dense",
           "arch": "mlp", "hidden": [8]}
    agent = make_agent("stream_qrc", cfg, SPEC)
    st = agent.init(jax.random.PRNGKey(0))
    st["h"] = jax.tree_util.tree_map(lambda x: x + 0.3, st["h"])
    s, s2 = jnp.array([0.1, -0.3, 0.5, 0.2]), jnp.array([0.4, 0.1, -0.2, 0.3])
    a, r = 1, 0.7
    w, h = st["q"], st["h"]
    q = lambda p, o: agent.q(p, o)
    a_star = int(jnp.argmax(q(w, s2)))
    delta = r + 0.99 * q(w, s2)[a_star] - q(w, s)[a]
    H = q(h, s)[a]
    g = jax.grad(lambda p: q(p, s)[a])(w)
    gn = jax.grad(lambda p: q(p, s2)[a_star])(w)
    gh = jax.grad(lambda p: q(p, s)[a])(h)
    w_exp = jax.tree_util.tree_map(lambda p, g, gn: p + 0.1 * (delta * g - 0.99 * H * gn), w, g, gn)
    h_exp = jax.tree_util.tree_map(lambda p, gh: p + 0.05 * ((delta - H) * gh - p), h, gh)
    st2, _, _ = agent.update(st, s, a, r, s2, False, False, jax.random.PRNGKey(1))
    for x, y in zip(jax.tree_util.tree_leaves(st2["q"]), jax.tree_util.tree_leaves(w_exp)):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6)
    for x, y in zip(jax.tree_util.tree_leaves(st2["h"]), jax.tree_util.tree_leaves(h_exp)):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6)


def test_fsd_step_size_zero_where_no_gradient():
    from usrl.agents.gradient_td import step_sizes

    g = {"w": jnp.array([0.0, 2.0])}
    m, v = step_sizes("fsd", {"w": jnp.zeros(2)}, g, jnp.asarray(1), 1e-4, 0.999, 1e-8)
    assert float(v["w"][0]) == 0.0
    assert np.isclose(float(v["w"][1]), 1e-4 / np.sqrt(4.0 + 1e-8))


def test_popart_preserves_outputs_and_normalizes_target():

    cfg = {"total_steps": 100, "popart_beta": 0.1, "optimizer": "obgd", "optimizer_kwargs": {"lr": 1.0},
           "normalize_obs": False, "reward_scaling": None, "init": "dense", "arch": "mlp", "hidden": [8]}
    agent = make_agent("stream_q", cfg, SPEC)
    st = agent.init(jax.random.PRNGKey(0))
    st = dict(st, popart_mu=jnp.asarray(0.5), popart_nu=jnp.asarray(2.0))
    st["q_opt"] = st["q_opt"]._replace(z=jax.tree_util.tree_map(jnp.ones_like, st["q_opt"].z))
    s = jnp.array([0.1, -0.3, 0.5, 0.2])
    before = unnormalize(agent, st, agent.q(st["q"], s))
    params, opt, st2, y_n = popart_step(agent, st, st["q"], st["q_opt"], jnp.asarray(30.0))
    after = unnormalize(agent, st2, agent.q(params, s))
    np.testing.assert_allclose(after, before, rtol=1e-5)
    assert np.isclose(float(unnormalize(agent, st2, y_n)), 30.0, rtol=1e-5)
    ratio = float(params["heads"][0]["w"][0, 0] / st["q"]["heads"][0]["w"][0, 0])
    assert np.isclose(float(opt.z["heads"][0]["w"][0, 0]), ratio, rtol=1e-5)   # trace rescaled alike
    assert ratio < 1.0  # a large target widens sigma
