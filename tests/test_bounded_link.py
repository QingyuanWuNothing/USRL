"""Bounded value links for Stream Q(λ): ``value_link: logistic`` (canonical-link TD(λ), kept
as a diagnostic) and ``value_link: tanh`` (the same link with unit slope and the signal in
value units: the step-matched control).

History.  This file first covered three arms: (a) logistic TD(λ), (b) Stream Q(λ) with an
untraced C51 auxiliary head, (c) budgeted shift-trace C51(λ).  After the 30-seed screen
(b) and (c) were removed from the code base together with their tests; (a) stays, and the
tests below add the step identity that explains its result and the tanh control.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from usrl.agents import EnvSpec, make_agent
from usrl.core import signals as S

tmap = jax.tree_util.tree_map
leaves = jax.tree_util.tree_leaves
SPEC = EnvSpec(obs_shape=(4,), action_kind="discrete", n_actions=3)
PLAIN = dict(total_steps=1000, hidden=[16], normalize_obs=False, reward_scaling=None, init="dense")


def _stream(n, seed=0, n_actions=3, r_scale=0.3, p_term=0.1):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=4).astype(np.float32), int(rng.integers(n_actions)), float(rng.normal() * r_scale),
             rng.normal(size=4).astype(np.float32), bool(rng.random() < p_term)) for _ in range(n)]


def _run(agent, stream, state=None, seed=0):
    state = agent.init(jax.random.PRNGKey(seed)) if state is None else state
    update, infos = jax.jit(agent.update), []
    for i, (s, a, r, s2, term) in enumerate(stream):
        state, _, info = update(state, s, a, r, s2, term, False, jax.random.PRNGKey(i))
        infos.append(info)
    return state, infos


# ============================================================ (a) logistic TD(λ)

LINK = dict(PLAIN, value_link="logistic", v_min=-1.0, v_max=3.0, optimizer="sgd", gamma=0.9, act_first=False)


@pytest.mark.parametrize("r", [0.4, 50.0, -50.0])   # the last two put the target outside the support
def test_logistic_update_is_the_two_atom_cross_entropy_gradient(r):
    lr = 0.1
    ag = make_agent("stream_q", dict(LINK, lamda=0.0, optimizer_kwargs={"lr": lr}), SPEC)
    st = ag.init(jax.random.PRNGKey(0))
    s, s2, a = jnp.array([0.1, -0.3, 0.5, 0.2]), jnp.array([0.4, 0.1, -0.2, 0.3]), 1
    w = st["q"]
    lo, hi = -1.0, 3.0
    y = jnp.clip(r + 0.9 * jnp.max(lo + (hi - lo) * jax.nn.sigmoid(ag.q_raw(w, s2))), lo, hi)   # projected target
    m = (y - lo) / (hi - lo)                                                                    # mass on the atom v_max

    def cross_entropy(p):   # two atoms {v_min, v_max} with logits {0, f}
        logp = jax.nn.log_softmax(jnp.stack([jnp.zeros(()), ag.q_raw(p, s)[a]]))
        return -((1.0 - m) * logp[0] + m * logp[1])

    expected = tmap(lambda p, g: p - lr * g, w, jax.grad(cross_entropy)(w))
    st2, _, info = ag.update(st, s, a, r, s2, False, False, jax.random.PRNGKey(1))
    for x, e in zip(leaves(st2["q"]), leaves(expected), strict=True):
        np.testing.assert_allclose(x, e, rtol=1e-5, atol=1e-7)
    assert float(info["abs_td"]) <= 1.0


def test_logistic_signal_is_bounded_by_one_without_clipping():
    stream = _stream(200, seed=3, r_scale=30.0)   # targets far outside [-1, 3]
    ag = make_agent("stream_q", dict(LINK, lamda=0.8, optimizer_kwargs={"lr": 0.05}), SPEC)
    st, infos = _run(ag, stream)
    sig = np.array([float(i["abs_td"]) for i in infos])
    assert np.all(np.isfinite(sig)) and sig.max() <= 1.0
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves(st["q"]))
    # The bound rests on projecting the target onto the support (the 2-atom C51 projection).
    # With the raw target, as the idea's text has it, the "bounded" signal is not bounded:
    raw = make_agent("stream_q", dict(LINK, lamda=0.8, optimizer_kwargs={"lr": 0.05}, value_link_project=False), SPEC)
    _, infos = _run(raw, stream)
    assert max(float(i["abs_td"]) for i in infos) > 1.0


def test_logistic_actions_and_bootstrap_use_the_linked_value():
    ag = make_agent("stream_q", dict(LINK, backup="expected", epsilon_start=0.5, epsilon_end=0.5), SPEC)
    st = ag.init(jax.random.PRNGKey(0))
    st["q"] = tmap(lambda x: 3.0 * x, st["q"])          # spread the outputs so the link is visibly nonlinear
    s, s2 = jnp.array([0.1, -0.3, 0.5, 0.2]), jnp.array([1.4, 0.1, -1.2, 0.3])
    f2 = ag.q_raw(st["q"], s2)
    v2 = -1.0 + 4.0 * jax.nn.sigmoid(f2)
    np.testing.assert_allclose(ag.q(st["q"], s2), v2, rtol=1e-6)
    assert float(v2.min()) >= -1.0 and float(v2.max()) <= 3.0
    tr = type("T", (), {"s": s, "a": 1, "s2": s2})
    boot = ag.bootstrap(st["q"], tr, None, 0.5)
    np.testing.assert_allclose(boot, 0.5 * v2.max() + 0.5 * v2.mean(), rtol=1e-6)        # mean of linked values,
    assert abs(float(boot) - float(-1.0 + 4.0 * jax.nn.sigmoid(0.5 * f2.max() + 0.5 * f2.mean()))) > 1e-3  # not the link of the mean
    # the differentiated prediction is the pre-link output
    np.testing.assert_allclose(ag.predict(st["q"], tr), ag.q_raw(st["q"], s)[1], rtol=1e-6)
    _, a = ag.act(dict(st, t=jnp.asarray(10**6)), s2, jax.random.PRNGKey(0))
    assert ag.epsilon(10**6) == 0.5 and int(jnp.argmax(v2)) == int(jnp.argmax(f2))


def test_value_link_is_rejected_where_it_is_not_implemented():
    for name, extra in [("stream_c51", {}), ("stream_q", {"popart_beta": 0.1}), ("stream_q", {"reward_center_eta": 1.0})]:
        with pytest.raises(ValueError):
            make_agent(name, dict(LINK, **extra), SPEC).init(jax.random.PRNGKey(0))
    with pytest.raises(ValueError):
        make_agent("stream_q", dict(LINK, value_link="probit"), SPEC)
    for name, extra in [("stream_c51", {}), ("stream_q", {"popart_beta": 0.1})]:
        with pytest.raises(ValueError):
            make_agent(name, dict(LINK, value_link="tanh", **extra), SPEC).init(jax.random.PRNGKey(0))


CHAIN_GAMMA = 0.9


def _chain_agent(name, n, **kw):
    """A tabular agent: one-hot observations, no hidden layer, zero-initialized table."""
    cfg = dict(total_steps=10**6, arch="mlp", hidden=[], init="dense", normalize_obs=False, reward_scaling=None,
               gamma=CHAIN_GAMMA, optimizer="sgd", optimizer_kwargs={"lr": 1.0}, act_first=False, trace_cut="none",
               epsilon_start=0.0, epsilon_end=0.0)
    cfg.update(kw)
    ag = make_agent(name, cfg, EnvSpec(obs_shape=(n,), action_kind="discrete", n_actions=1))
    st = ag.init(jax.random.PRNGKey(0))
    return ag, dict(st, q=tmap(jnp.zeros_like, st["q"]))


def _chain_step(ag, n, st, i, r):
    """One transition i -> i+1 of the n-state chain (terminal after state n-1).  The shared
    bias of the linear layer is put back to zero so the function stays tabular."""
    eye = jnp.eye(n)
    st, _, info = ag.update(st, eye[i], 0, r, eye[jnp.minimum(i + 1, n - 1)], i == n - 1, False, jax.random.PRNGKey(0))
    head = st["q"]["heads"][0]
    return dict(st, q=dict(st["q"], heads=[dict(head, b=jnp.zeros_like(head["b"]))])), info


def _chain_values(ag, n, params):
    return jax.vmap(lambda o: ag.q(params, o)[0])(jnp.eye(n))


@pytest.mark.parametrize("link,bound", [("logistic", 1.0), ("tanh", 4.0)])   # bound on |signal|: 1, or v_max - v_min
@pytest.mark.parametrize("lamda", [0.8, 0.95])
def test_linked_td_lambda_fixed_point_is_the_expected_target(lamda, link, bound):
    """Tabular chain, reward Bernoulli(0.2) on every step (mean 0.2, median 0), λ > 0, constant
    step size: the values, averaged over the second half of the run, are E[return]."""
    n, p, episodes = 5, 0.2, 20000
    ag, st = _chain_agent("stream_q", n, value_link=link, v_min=-1.0, v_max=3.0, lamda=lamda, optimizer_kwargs={"lr": 0.5})

    np.testing.assert_allclose(_chain_values(ag, n, st["q"]), 1.0)   # starts at the midpoint of the support, far from the answer

    def episode(st, key):
        rewards = jax.random.bernoulli(key, p, (n,)).astype(jnp.float32)
        st, info = jax.lax.scan(lambda st, x: _chain_step(ag, n, st, *x), st, (jnp.arange(n), rewards))
        return st, (_chain_values(ag, n, st["q"]), info["abs_td"].max())

    _, (values, sig) = jax.jit(lambda st: jax.lax.scan(episode, st, jax.random.split(jax.random.PRNGKey(0), episodes)))(st)
    true = p * (1.0 - CHAIN_GAMMA ** (n - np.arange(n))) / (1.0 - CHAIN_GAMMA)
    mean = np.asarray(values[episodes // 2:].mean(0))
    print(f"{link} TD({lamda}) chain: mean value {np.round(mean, 4)}, E[return] {np.round(true, 4)}, max |signal| {float(sig.max()):.3f}")
    np.testing.assert_allclose(mean, true, atol=0.03)
    assert float(sig.max()) <= bound


# ============================================================ the step identity under ObGD

OBGD = dict(PLAIN, optimizer="obgd", optimizer_kwargs={"lr": 1.0, "glob": {"kappa": 2.0}}, gamma=0.9, lamda=0.0, act_first=False)
S1, A1 = jnp.array([0.7, -1.3, 0.5, 1.2]), 1


def _one_terminal_step(cfg, params, r):
    """Parameter change of one ObGD step on the terminal transition (S1, A1, r), from ``params``."""
    ag = make_agent("stream_q", cfg, SPEC)
    st = dict(ag.init(jax.random.PRNGKey(0)), q=params)
    st2, _, info = ag.update(st, S1, A1, r, S1, True, False, jax.random.PRNGKey(1))
    assert float(info["q_step_size"]) < 1.0, "the test needs ObGD's bound to be active"
    return tmap(lambda new, old: new - old, st2["q"], params), ag


@pytest.mark.parametrize("lo,hi", [(-10.0, 10.0), (-40.0, 40.0), (-1.0, 3.0)])
@pytest.mark.parametrize("delta", [0.6, -0.3])
def test_logistic_step_under_obgd_is_the_linear_step_times_p_one_minus_p(lo, hi, delta):
    """The finding of the 30-seed screen in one step.  With ObGD's bound active and the same
    TD error δ = y - v (|δ| ≤ 1), the logistic link's parameter step is the identity link's
    divided by R = v_max - v_min, and dv/df = R·p(1-p): the value moves by p(1-p) ≤ 1/4 of
    the linear step, for every range."""
    lin = make_agent("stream_q", OBGD, SPEC)
    params = lin.init(jax.random.PRNGKey(0))["q"]
    f0 = lin.q(params, S1)[A1]
    step_lin, _ = _one_terminal_step(OBGD, params, float(f0 + delta))                      # y = r, so δ = delta

    cfg = dict(OBGD, value_link="logistic", v_min=lo, v_max=hi)
    v0 = make_agent("stream_q", cfg, SPEC).q(params, S1)[A1]
    step_log, ag = _one_terminal_step(cfg, params, float(v0 + delta))                      # the same δ in value units
    assert max(float(jnp.abs(e).max()) for e in leaves(step_lin)) > 1e-3     # the steps are far above that tolerance
    for x, e in zip(leaves(step_log), leaves(step_lin), strict=True):
        # atol: the step is a float32 difference of parameters, amplified here by R
        np.testing.assert_allclose(np.asarray(x) * (hi - lo), np.asarray(e), rtol=2e-4, atol=2e-7 * (hi - lo))

    p = jax.nn.sigmoid(f0)
    slope = jax.grad(lambda f: S.link_value(ag, f))(f0)
    np.testing.assert_allclose(slope, (hi - lo) * p * (1.0 - p), rtol=1e-5)
    assert float(slope) / (hi - lo) <= 0.25 + 1e-6          # value step / linear value step, to first order


@pytest.mark.parametrize("lo,hi", [(-10.0, 10.0), (-1.0, 3.0)])
def test_tanh_step_under_obgd_is_the_linear_step_at_the_centre(lo, hi):
    """The control: with the same δ the tanh link's parameter step IS the identity link's,
    and dv/df = 1 - ((v-c)/h)², which is 1 at the centre of the range."""
    lin = make_agent("stream_q", OBGD, SPEC)
    params = lin.init(jax.random.PRNGKey(0))["q"]
    f0 = lin.q(params, S1)[A1]
    step_lin, _ = _one_terminal_step(OBGD, params, float(f0 + 0.6))
    cfg = dict(OBGD, value_link="tanh", v_min=lo, v_max=hi)
    v0 = make_agent("stream_q", cfg, SPEC).q(params, S1)[A1]
    step_tanh, ag = _one_terminal_step(cfg, params, float(v0 + 0.6))
    for x, e in zip(leaves(step_tanh), leaves(step_lin), strict=True):
        np.testing.assert_allclose(x, e, rtol=2e-4, atol=1e-7)
    c, h = 0.5 * (hi + lo), 0.5 * (hi - lo)
    slope = jax.grad(lambda f: S.link_value(ag, f))
    np.testing.assert_allclose(slope(f0), 1.0 - jnp.square((v0 - c) / h), rtol=1e-5)
    np.testing.assert_allclose(slope(0.0), 1.0, rtol=1e-6)
    np.testing.assert_allclose(S.link_value(ag, 0.0), c, atol=1e-6)


# ============================================================ the tanh link


def test_tanh_link_is_bounded_and_is_the_logistic_link_at_unit_slope():
    lo, hi = -1.0, 3.0
    tanh = make_agent("stream_q", dict(PLAIN, value_link="tanh", v_min=lo, v_max=hi), SPEC)
    logi = make_agent("stream_q", dict(PLAIN, value_link="logistic", v_min=lo, v_max=hi), SPEC)
    f = jnp.linspace(-50.0, 50.0, 401)
    v = S.link_value(tanh, f)
    assert float(v.min()) >= lo and float(v.max()) <= hi
    np.testing.assert_allclose(v, S.link_value(logi, 4.0 * f / (hi - lo)), rtol=1e-5, atol=1e-5)
    assert S.link_kind(tanh) == "tanh" and S.link_kind(logi) == "logistic"
    assert S.link_kind(make_agent("stream_q", PLAIN, SPEC)) is None


def test_tanh_signal_is_in_value_units_and_bounded_by_the_range():
    lo, hi = -1.0, 3.0
    cfg = dict(PLAIN, value_link="tanh", v_min=lo, v_max=hi, optimizer="sgd", optimizer_kwargs={"lr": 0.05}, gamma=0.9, lamda=0.0)
    ag = make_agent("stream_q", cfg, SPEC)
    st = ag.init(jax.random.PRNGKey(0))
    s2 = jnp.array([0.4, 0.1, -0.2, 0.3])
    for r in (0.4, 50.0, -50.0):
        y = jnp.clip(r + 0.9 * jnp.max(ag.q(st["q"], s2)), lo, hi)
        v = ag.q(st["q"], S1)[A1]
        g = jax.grad(lambda p: ag.q_raw(p, S1)[A1])(st["q"])
        st2, _, info = ag.update(st, S1, A1, r, s2, False, False, jax.random.PRNGKey(1))
        np.testing.assert_allclose(info["abs_td"], abs(y - v), rtol=1e-5)
        for x, p, gg in zip(leaves(st2["q"]), leaves(st["q"]), leaves(g), strict=True):   # θ + α (y - v) ∇f, no link derivative
            np.testing.assert_allclose(x, p + 0.05 * (y - v) * gg, rtol=1e-5, atol=1e-7)
    stream = _stream(200, seed=3, r_scale=30.0)   # targets far outside the range
    st, infos = _run(make_agent("stream_q", dict(cfg, lamda=0.8), SPEC), stream)
    sig = np.array([float(i["abs_td"]) for i in infos])
    assert np.all(np.isfinite(sig)) and sig.max() <= hi - lo + 1e-5
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves(st["q"]))


@pytest.mark.parametrize("backup", ["max", "expected"])
def test_tanh_link_with_a_huge_range_is_stream_q(backup):
    """h → ∞: the signal, the value and the gradient are the identity link's on every step,
    and so are the parameters after a traced ObGD run (up to float rounding)."""
    base = dict(OBGD, lamda=0.8, backup=backup, epsilon_start=0.3, epsilon_end=0.3)
    stream = _stream(60, seed=1)
    lin = make_agent("stream_q", base, SPEC)
    big = make_agent("stream_q", dict(base, value_link="tanh", v_min=-1e6, v_max=1e6), SPEC)
    st_l, info_l = _run(lin, stream)
    st_b, info_b = _run(big, stream)
    np.testing.assert_allclose([float(i["abs_td"]) for i in info_b], [float(i["abs_td"]) for i in info_l], rtol=1e-3, atol=1e-4)
    for x, e in zip(leaves(st_b["q"]), leaves(st_l["q"]), strict=True):
        np.testing.assert_allclose(x, e, rtol=1e-3, atol=1e-4)
    for x, e in zip(leaves(st_b["q_opt"].z), leaves(st_l["q_opt"].z), strict=True):
        np.testing.assert_allclose(x, e, rtol=1e-3, atol=1e-4)


# ============================================================ presets


def _preset(name):
    from pathlib import Path

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "methods" / f"{name}.yaml").read_text())
    cfg.pop("source")
    return cfg


def test_presets_differ_from_stream_q_2024_only_in_the_stated_keys():
    """The comparisons are only as clean as the presets: each is stream_q_2024 plus the keys
    it is about, so that a difference in return cannot come from anything else."""
    base = _preset("stream_q_2024")
    for name, link in [("logistic_q_lambda", "logistic"), ("tanh_q_lambda", "tanh")]:
        cfg = _preset(name)
        assert {k: cfg["common"].pop(k) for k in ("value_link", "v_min", "v_max")} == {"value_link": link, "v_min": -10.0, "v_max": 10.0}
        assert cfg == base, name
    k8 = _preset("stream_q_2024_kappa8")
    assert k8["common"]["optimizer_kwargs"] == {"lr": 1.0, "glob": {"kappa": 8.0}}
    k8["common"]["optimizer_kwargs"] = base["common"]["optimizer_kwargs"]
    assert k8 == base


@pytest.mark.parametrize("method", ["logistic_q_lambda", "tanh_q_lambda", "stream_q_2024_kappa8"])
def test_preset_short_run_is_finite(method, tmp_path):
    """A short CPU run of each preset through the real runner (the GPU smoke test covers the
    other suites): it finishes, nothing is non-finite, diagnostics are logged."""
    import json

    import pandas as pd

    from usrl.runner import run

    out = run(method, "CartPole-v1", [0, 1], suite="classic", total_steps=400, out_dir=str(tmp_path),
              log_interval=100, verbose=False, device="cpu")
    status = json.loads((out / "status.json").read_text())
    assert status["finished"] and status["step"] == 400
    assert status["diverged"] == {}, f"non-finite state or actions: {status['diverged']}"
    diag = pd.read_csv(out / "diagnostics.csv")
    assert np.all(np.isfinite(diag.to_numpy(dtype=float)))
    if method == "logistic_q_lambda":
        assert diag["abs_td"].max() <= 1.0 and diag["value"].abs().max() <= 10.0
    if method == "tanh_q_lambda":
        assert diag["abs_td"].max() <= 20.0 and diag["value"].abs().max() <= 10.0
