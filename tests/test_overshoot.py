"""Overshoot measurement pass (core/overshoot.py) and the control preset.

The diagnostic is checked against its definition: realized xi = (δ − δ⁺)/δ versus the
forward-mode prediction, exactly for linear values and to first order for a LayerNorm
MLP; switching it on must not change training.  The two step-size arms this file used to
test (``implicit_state``, ``implicit_jvp``) were removed after the first screen: the
tests check that they and their plumbing are gone, that ``intentional_q_eta06`` is
``intentional_q`` with one constant changed, and one test keeps the counterexample that
is the recorded reason the state-only floor is not safe (traced linear TD)."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from usrl.agents import EnvSpec, make_agent
from usrl.config import load_preset, resolve
from usrl.core import overshoot as O
from usrl.core import signals as S
from usrl.core.agent import Transition
from usrl.core.operator import make_operator, state_contraction

SPEC = EnvSpec((4,), "discrete", n_actions=3, suite="classic", env_id="CartPole-v1")
OPTIMIZERS = {"sgd": {"lr": 1e-2}, "obgd": {}, "streaming_v3": {}, "fsd": {}, "intentional": {}}


@pytest.fixture
def x64():
    enable = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable(True):
        yield


def _agent(name, optimizer, hidden, kwargs=None, x64=True, **cfg):
    cfg = dict(total_steps=1000, optimizer=optimizer, optimizer_kwargs=kwargs or {}, hidden=hidden, x64=x64,
               init="dense", normalize_obs=False, reward_scaling=None, overshoot_diagnostics=True, **cfg)
    return make_agent(name, cfg, SPEC)


def _transitions(agent, n, seed=0, obs_scale=1.0, p_term=0.1):
    rng = np.random.default_rng(seed)
    for i in range(n):
        s, s2 = (jnp.asarray(rng.normal(size=4) * obs_scale, agent.dtype) for _ in range(2))
        term = jnp.asarray(rng.random() < p_term)
        yield Transition(s, int(rng.integers(3)), float(rng.normal()), s2, term, jnp.asarray(False), term,
                         agent.continuation(term, jnp.asarray(False))), jax.random.PRNGKey(i)


def _steps(agent, n, seed=0, **kw):
    """Drive ``Agent.update`` and return, per step, the unmasked values of the shadow
    update (``overshoot.shadow_step``) together with the logged info."""
    state, out = agent.init(jax.random.PRNGKey(seed)), []
    for tr, key in _transitions(agent, n, seed, **kw):
        pre, a2 = agent.next_action(state, tr, key) if agent.act_first else (state, None)
        values = O.shadow_step(agent, pre, tr, a2, key)
        if agent.critic == "q":   # did the bootstrap action change between θ and θ⁺?
            values["argmax_moved"] = bool(jnp.argmax(agent.q(values["theta"], tr.s2)) != jnp.argmax(agent.q(values["theta_new"], tr.s2)))
        state, _, info = agent.update(state, tr.s, tr.a, tr.r, tr.s2, tr.terminated, tr.truncated, key)
        # the shadow update is the real one
        for x, y in zip(jax.tree_util.tree_leaves(values["theta_new"]), jax.tree_util.tree_leaves(state[agent.critic])):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-6, atol=1e-9)
        values["xi_jvp"] = values["pred"]["jvp"]
        out.append({**values, "info": info, "cont": float(tr.cont)})
    return out


# ------------------------------------------------------------------ the diagnostic


@pytest.mark.parametrize("optimizer", sorted(OPTIMIZERS))
@pytest.mark.parametrize("name,extra", [("stream_q", {"backup": "sampled"}), ("stream_ac", {})], ids=["q_sarsa", "ac"])
def test_linear_value_jvp_xi_is_exact(x64, name, extra, optimizer):
    """Linear f, λ = 0.8: the first-order xi IS the realized xi, for every optimizer preset
    (inside and outside placement, with and without a GLOBAL stage or ERROR transform)."""
    agent = _agent(name, optimizer, [], OPTIMIZERS[optimizer], lamda=0.8, **extra)
    steps = _steps(agent, 40)
    assert any(abs(float(s["xi"])) > 1e-4 for s in steps)   # the update did something
    for s in steps:
        assert abs(float(s["xi"] - s["xi_jvp"])) < 1e-10
        # and, with no momentum or untraced term, the applied step is step·δ̃·z ⊘ D
        p = s["probe"]
        assert abs(float(s["xi_jvp"] - p["scale"] * p["delta"] * s["kappa"] / s["delta"])) < 1e-10


def test_linear_value_with_differential_bias_is_exact(x64):
    agent = _agent("stream_ac", "obgd", [], lamda=0.8, reward_center_eta=1.0)
    for s in _steps(agent, 40):
        assert abs(float(s["xi"] - s["xi_jvp"])) < 1e-10


def test_max_backup_is_exact_only_while_the_bootstrap_action_stays(x64):
    """Known limit, not a bug: with B = max the TD error is piecewise linear in θ even for
    a linear q.  The prediction is exact on steps where argmax q(s′,·) is unchanged and is
    off when the update moves it."""
    agent = _agent("stream_q", "obgd", [], lamda=0.8, backup="max")
    steps = _steps(agent, 60)
    moved = [s for s in steps if s["argmax_moved"]]
    kept = [s for s in steps if not s["argmax_moved"]]
    assert moved and kept
    assert max(abs(float(s["xi"] - s["xi_jvp"])) for s in kept) < 1e-10
    assert max(abs(float(s["xi"] - s["xi_jvp"])) for s in moved) > 1e-4


@pytest.mark.parametrize("activation", ["tanh", "leaky_relu"])
def test_layernorm_mlp_agrees_to_first_order(x64, activation):
    """LayerNorm MLP: |xi − xi_jvp| is second order in the step, so halving the step size
    divides it by about 4 while xi itself halves."""
    errs, xis = [], []
    for lr in (4e-3, 2e-3, 1e-3):
        agent = _agent("stream_ac", "sgd", [16, 16], {"lr": lr}, lamda=0.0, layer_norm=True, activation=activation)
        s = _steps(agent, 1)[0]   # one step from the same initial parameters
        errs.append(abs(float(s["xi"] - s["xi_jvp"])))
        xis.append(abs(float(s["xi"])))
    assert xis[-1] > 1e-6 and errs[-1] > 0
    for a, b in zip(errs, errs[1:]):
        assert 3.5 < a / b < 4.5, errs
    for a, b in zip(xis, xis[1:]):
        assert 1.9 < a / b < 2.1, xis
    assert errs[-1] < 0.05 * xis[-1]


def _preset_cfg(method, **extra):
    r = resolve(load_preset(method), "classic", "CartPole-v1")
    return r["agent"], dict(r["agent_cfg"], total_steps=1000, x64=False, **extra)


@pytest.mark.parametrize("method", ["stream_q_2026", "stream_ac_2026", "intentional_q", "intentional_ac", "q_lambda_fsd"])
def test_diagnostics_do_not_change_training(method):
    """Same parameters, operator state and actions, bit for bit, over 300 jitted steps of
    the real preset (float32), with the diagnostics on and off."""
    spec = EnvSpec((4,), "discrete", n_actions=2, suite="classic", env_id="CartPole-v1")
    runs = []
    for on in (False, True):
        name, cfg = _preset_cfg(method, overshoot_diagnostics=on)
        agent = make_agent(name, cfg, spec)
        state = agent.init(jax.random.PRNGKey(0))
        rng = np.random.default_rng(0)
        obs = jnp.asarray(rng.normal(size=(301, 4)), jnp.float32)
        rew = jnp.asarray(rng.normal(size=300), jnp.float32)
        term = jnp.asarray(rng.random(300) < 0.05)
        state, a0 = agent.act(state, obs[0], jax.random.PRNGKey(1))

        def step(carry, x):
            state, a = carry
            s, s2, r, done, i = x
            state, a2, info = agent.update(state, s, a, r, s2, done, jnp.asarray(False), jax.random.fold_in(jax.random.PRNGKey(2), i))
            return (state, a2), (a2, info)

        (state, _), (actions, info) = jax.jit(lambda st, a: jax.lax.scan(
            step, (st, a), (obs[:-1], obs[1:], rew, term, jnp.arange(300))))(state, a0)
        runs.append((state, actions, info))
    (s_off, a_off, i_off), (s_on, a_on, i_on) = runs
    assert "overshoot_sigma" in s_on and "overshoot_sigma" not in s_off
    np.testing.assert_array_equal(np.asarray(a_off), np.asarray(a_on))
    for k in s_off:
        for x, y in zip(jax.tree_util.tree_leaves(s_off[k]), jax.tree_util.tree_leaves(s_on[k])):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=k)
    for k in i_off:   # the existing diagnostics are unchanged too
        np.testing.assert_array_equal(np.asarray(i_off[k]), np.asarray(i_on[k]), err_msg=k)
    assert set(i_on) - set(i_off) == set(O.COLUMNS)
    assert all(np.isfinite(np.asarray(i_on[k])).all() for k in O.COLUMNS)


def test_diagnostics_off_by_default_and_rejected_where_undefined():
    name, cfg = _preset_cfg("stream_q_2026")
    assert not make_agent(name, cfg, SPEC).overshoot_diagnostics
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError, match="PopArt"):
        make_agent("stream_q", dict(cfg, overshoot_diagnostics=True, popart_beta=1e-3, reward_scaling=None), SPEC).init(key)
    with pytest.raises(ValueError, match="stream_q and stream_ac"):
        make_agent("stream_c51", dict(cfg, overshoot_diagnostics=True), SPEC).init(key)
    with pytest.raises(ValueError, match="stream_q and stream_ac"):
        make_agent("stream_qrc", dict(cfg, overshoot_diagnostics=True, gradient_barrier=None), SPEC).init(key)


def test_masking_of_zero_td_error(x64):
    """δ = 0 exactly (zero weights, zero reward): the step is masked, nothing is NaN."""
    agent = _agent("stream_ac", "obgd", [])
    state = agent.init(jax.random.PRNGKey(0))
    state = dict(state, v=jax.tree_util.tree_map(jnp.zeros_like, state["v"]))
    s = jnp.ones(4)
    _, _, info = agent.update(state, s, 0, 0.0, s, jnp.asarray(False), jnp.asarray(False), jax.random.PRNGKey(1))
    assert float(info["ov_valid"]) == 0.0
    assert all(np.isfinite(float(info[k])) for k in O.COLUMNS)
    assert all(float(info[k]) == 0.0 for k in O.COLUMNS if k.startswith(("ov_xi", "ov_rate_xi", "ov_rate_jvp", "ov_rate_obgd")))


def test_surrogates_match_the_stages_they_stand_for(x64):
    """ObGD's and Intentional's surrogates are the quantities those GLOBAL stages bound or
    fix: under ObGD the surrogate is min(M, 1) ≤ 1; under Intentional (no ERROR clip
    active) it is η·|δ̃/δ|·sign = η."""
    agent = _agent("stream_ac", "obgd", [], lamda=0.8)
    for s in _steps(agent, 30, obs_scale=3.0):
        p = s["probe"]
        m = 1.0 * 2.0 * max(abs(float(p["delta"])), 1.0) * float(p["z_l1"])   # ObGD's M at lr = 1
        assert np.isclose(float(s["pred"]["obgd"]), min(m, 1.0), rtol=1e-12)
    agent = _agent("stream_ac", "intentional", [], {"glob": {"eta": 0.25}}, lamda=0.8)
    for s in _steps(agent, 30):
        np.testing.assert_allclose(s["info"]["ov_xi_int"], 0.25, rtol=1e-5)


def _obgd_case(obs_scale):
    agent = _agent("stream_ac", "obgd", [], lamda=0.8)
    rows = []
    for s in _steps(agent, 200, obs_scale=obs_scale, p_term=0.0):
        rows.append((abs(float(s["xi_jvp"])), float(s["pred"]["obgd"]), float(s["info"]["ov_rate_obgd_violated"])))
    return np.asarray(rows)


def test_obgd_surrogate_bounds_xi_only_under_its_gradient_assumption(x64):
    """ObGD bounds |xi| by step·κ·max(|δ|,1)·‖z‖₁ assuming ‖∇v(s) − γ∇v(s′)‖∞ ≤ κ·max(|δ|,1)
    (κ = 2).  For a linear v that gradient is x − γx′.  Inputs of size ~0.3 satisfy the
    assumption and the bound holds on every step; inputs of size ~30 violate it and the
    bound fails on a measurable fraction of steps (the diagnostic's ov_rate_obgd_violated)."""
    small, large = _obgd_case(0.3), _obgd_case(30.0)
    assert (small[:, 0] <= small[:, 1] + 1e-12).all() and small[:, 2].sum() == 0
    violated = large[:, 0] > large[:, 1]
    assert violated.mean() > 0.05, violated.mean()
    np.testing.assert_array_equal(violated, large[:, 2] == 1.0)   # the logged indicator is this event
    print(f"\nObGD bound violated on {violated.mean():.1%} of steps with |x| ~ 30 "
          f"(max |xi_jvp| / bound = {np.max(large[:, 0] / large[:, 1]):.2f}); 0% with |x| ~ 0.3")


# ------------------------------------------------------------------ removed arms, control


def test_implicit_arms_and_their_plumbing_are_removed():
    """The two step-size arms are gone: no stage, no preset, no ``lin`` argument.  The
    operator's ``update`` is main's signature plus the logging-only ``probe``."""
    import inspect

    from usrl.core.agent import Term
    from usrl.core.operator import GLOBAL

    assert not {"implicit_state", "implicit_jvp"} & set(GLOBAL)
    assert Term._fields == ("grad", "delta", "reset", "rho", "extra")
    assert list(inspect.signature(make_operator().update).parameters) == [
        "state", "params", "grad", "delta", "reset", "rho", "extra", "probe"]
    assert not hasattr(S.TDFunctions, "lin")
    for method in ("implicit_q_lambda_state", "implicit_q_lambda_jvp"):
        with pytest.raises(Exception):
            load_preset(method)


def test_control_preset_is_intentional_q_with_eta_only_changed():
    """``intentional_q_eta06`` is a retuned baseline: on every suite it resolves to
    ``intentional_q`` except for the GLOBAL stage's η (0.6 instead of 0.25)."""
    base, ctrl = load_preset("intentional_q"), load_preset("intentional_q_eta06")
    assert set(base["suites"]) == set(ctrl["suites"])
    for suite in base["suites"]:
        b, c = resolve(base, suite, "x"), resolve(ctrl, suite, "x")
        assert b["agent"] == c["agent"]
        assert b["agent_cfg"]["optimizer_kwargs"] == {"glob": {"eta": 0.25}}
        assert c["agent_cfg"]["optimizer_kwargs"] == {"glob": {"eta": 0.6}}
        strip = lambda r: {k: v for k, v in r["agent_cfg"].items() if k != "optimizer_kwargs"}
        assert strip(b) == strip(c)
        assert {k: v for k, v in b.items() if k not in ("agent_cfg", "source", "method_source")} == \
               {k: v for k, v in c.items() if k not in ("agent_cfg", "source", "method_source")}


@pytest.mark.parametrize("method,eta", [("intentional_q", 0.25), ("intentional_q_eta06", 0.6)])
def test_eta_equiv_reads_back_the_intentional_target(method, eta):
    """The diagnostic's ``ov_xi_int`` (``eta_equiv`` in the analysis) is η·δ̃/δ under an
    Intentional preset: exactly η on steps where the error clip is inactive, never above."""
    name, cfg = _preset_cfg(method, overshoot_diagnostics=True)
    agent = make_agent(name, dict(cfg, hidden=[32, 32]), SPEC)
    unclipped = 0
    for s in _steps(agent, 60):
        if abs(float(s["delta"])) <= 1e-6:
            continue
        ratio = float(s["probe"]["delta"]) / float(s["delta"])
        assert 0.0 < ratio <= 1.0 + 1e-6
        np.testing.assert_allclose(float(s["info"]["ov_xi_int"]), eta * ratio, rtol=2e-4)
        unclipped += ratio > 1.0 - 1e-6
    assert unclipped > 10


# ---- the recorded reason the state-only floor was dropped ---------------------------


def _mrp(seed, n=10, d=4):
    rng = np.random.default_rng(seed)
    P = rng.random((n, n)) ** 3
    P /= P.sum(1, keepdims=True)
    return P, rng.normal(size=(n, d)), rng.normal(size=n)


def _td_lambda_fixed_point(P, X, r, gamma, lam):
    n = len(r)
    evals, evecs = np.linalg.eig(P.T)
    mu = np.real(evecs[:, np.argmax(np.real(evals))])
    mu /= mu.sum()
    M = np.linalg.inv(np.eye(n) - gamma * lam * P)
    A = X.T @ np.diag(mu) @ M @ (np.eye(n) - gamma * P) @ X
    v = np.linalg.solve(np.eye(n) - gamma * P, r)
    w = np.linalg.solve(A, X.T @ np.diag(mu) @ M @ r)
    return w, (lambda w: float(np.sqrt(mu @ (X @ w - v) ** 2)))


def _linear_td(P, X, r, floor, lr, eta=0.5, gamma=0.9, lam=0.8, steps=20_000):
    """On-policy linear TD(λ), w ← w + β·δ·z.  ``floor=None``: β = lr.  Otherwise the
    removed rule, written out here because the repo no longer has it:
    β = lr/(1 + lr·max(k, κ)/η) with κ = <z, x − γx′> and k = max(<z, x>, <x, x>)
    (``"state"``, which is ``operator.state_contraction``) or k = <z, z> (``"trace"``).
    Returns (averaged iterate, max |w|)."""
    Xj, rj, logits = jnp.asarray(X), jnp.asarray(r), jnp.log(jnp.asarray(P))

    def step(carry, key):
        w, z, s, total, peak = carry
        s2 = jax.random.categorical(key, logits[s])
        x, x2 = Xj[s], Xj[s2]
        delta = rj[s] + gamma * w @ x2 - w @ x
        z = gamma * lam * z + x
        beta = lr
        if floor is not None:
            k = state_contraction({"z": {"w": z}, "g": {"w": x}, "D": None, "P": None}) if floor == "state" else z @ z
            beta = lr / (1.0 + lr * jnp.maximum(k, z @ (x - gamma * x2)) / eta)
        w = w + beta * delta * z
        return (w, z, s2, total + w, jnp.maximum(peak, jnp.max(jnp.abs(w)))), None

    w0 = jnp.zeros(X.shape[1])
    carry = (w0, w0, 0, w0, jnp.zeros(()))
    (_, _, _, total, peak), _ = jax.jit(lambda c: jax.lax.scan(step, c, jax.random.split(jax.random.PRNGKey(0), steps)))(carry)
    return np.asarray(total) / steps, float(peak)


def test_state_only_floor_diverges_on_traced_linear_td(x64):
    """THE COUNTEREXAMPLE BEHIND THE REMOVAL.  On-policy linear TD(0.8) on a random
    10-state MRP (d = 4, γ = 0.9, η = 0.5): plain TD at a small step reaches the TD(λ)
    fixed point, while the removed rule with the state-only floor k_s blows up at
    lr = 100 and at lr = 1, although it includes the measured contraction κ.  The floor
    that is stable is <z, z>, i.e. published implicit TD(λ).  (Replaces the test of the
    same counterexample that drove the removed GLOBAL stages through the operator.)"""
    P, X, r = _mrp(1)
    w_fp, rmsve = _td_lambda_fixed_point(P, X, r, 0.9, 0.8)
    base = rmsve(w_fp)
    w_td, _ = _linear_td(P, X, r, None, 0.005)
    assert abs(rmsve(w_td) - base) < 0.1 * base
    report = [f"TD(λ) fixed point RMSVE {base:.3f}; plain TD lr=0.005 {rmsve(w_td):.3f}"]
    for lr in (100.0, 1.0):
        w, peak = _linear_td(P, X, r, "state", lr)
        report.append(f"state floor lr={lr:g}: max|w| {peak:.3g}")
        assert not np.isfinite(peak) or peak > 1e6, (lr, peak)                 # diverges
    w, peak = _linear_td(P, X, r, "trace", 100.0)
    report.append(f"trace floor lr=100: RMSVE {rmsve(w):.3f}, max|w| {peak:.3g}")
    assert np.isfinite(peak) and peak < 100 and rmsve(w) < 2.0 * base          # the published rule is stable
    print("\n" + "\n".join(report))


# ------------------------------------------------------------------ runner and analysis


def _cpu_run(tmp_path, name, overrides, method="stream_q_2026"):
    from usrl import runner

    return runner.run(method, "JAX/CartPole-v1", [0, 1], total_steps=192, out_dir=str(tmp_path), run_name=name,
                      overrides=["env.max_episode_steps=8", "agent.hidden=[16,16]"] + overrides, log_interval=64,
                      verbose=False, device="cpu")


def test_columns_reach_diagnostics_csv_and_runs_are_unchanged(tmp_path):
    off = _cpu_run(tmp_path, "off", [])
    on = _cpu_run(tmp_path, "on", ["agent.overshoot_diagnostics=true"])
    d_off, d_on = pd.read_csv(off / "diagnostics.csv"), pd.read_csv(on / "diagnostics.csv")
    assert set(d_on.columns) - set(d_off.columns) == set(O.COLUMNS)
    assert len(d_on) == 6 and np.isfinite(d_on[list(O.COLUMNS)].to_numpy()).all()
    assert (d_on["ov_valid"] > 0.9).all() and (d_on["ov_d2"] > 0).all()
    pd.testing.assert_frame_equal(d_off, d_on[d_off.columns])                      # shared columns: identical
    assert (off / "episodes.csv").read_bytes() == (on / "episodes.csv").read_bytes()

    from usrl.analysis import overshoot as A

    table = A.summarize(A.load(tmp_path))
    assert len(table) == 1 and table.iloc[0]["run"].endswith("on")
    for k in O.SURROGATES:
        assert f"mean_{k}" in table.columns and f"rmse_{k}" in table.columns and f"corr_{k}" in table.columns
    assert 0.0 <= table.iloc[0]["rate_kappa_neg"] <= 1.0
    text = A.format_table(table)
    assert "xi_jvp" in text and "eta_equiv" in text and "blow-ups" in text
    assert table.iloc[0]["phase"] == "all" and table.iloc[0]["seeds_blowup"] == 0
    assert np.isclose(table.iloc[0]["eta_equiv"], table.iloc[0]["mean_int"])
    split = A.summarize(A.load(tmp_path), split_step=64)                           # intervals end at 64, 128, 192
    assert list(split["phase"]) == ["step<=64", "step>64"]
    assert A.main([str(tmp_path), "--split-step", "64"]) == 0


def test_analysis_recovers_known_statistics(tmp_path):
    """The helper's correlation and RMSE, computed from interval means of moments, equal
    the per-step statistics over valid steps."""
    from usrl.analysis import overshoot as A

    rng = np.random.default_rng(0)
    n, valid = 4000, rng.random(4000) < 0.8
    xi = rng.normal(0.1, 0.3, n) * valid
    pred = {k: (xi * s + rng.normal(0, e, n)) * valid for k, s, e in
            [("jvp", 1.0, 0.01), ("obgd", 3.0, 0.5), ("int", 0.5, 0.2), ("zz", 2.0, 0.3), ("ks", 0.2, 0.3)]}
    step = {k: np.zeros(n) for k in O.COLUMNS}
    step.update(ov_valid=valid.astype(float), ov_xi=xi, ov_xi_sq=xi**2, ov_d2=np.ones(n), ov_d_real=xi, ov_d_jvp=pred["jvp"])
    for k, p in pred.items():
        step[f"ov_xi_{k}"], step[f"ov_xi_{k}_sq"], step[f"ov_xi_{k}_x"] = p, p**2, p * xi
    frame = pd.DataFrame(step).groupby(np.arange(n) // 500).mean()   # interval means, as the runner writes them
    frame.insert(0, "seed", 0)
    frame.insert(0, "step", (frame.index + 1) * 500)
    row = A.summarize(frame.assign(method="m", env="e", run="r", hidden="[8]")).iloc[0]
    for k, p in pred.items():
        assert np.isclose(row[f"corr_{k}"], np.corrcoef(xi[valid], p[valid])[0, 1], atol=1e-9)
        assert np.isclose(row[f"rmse_{k}"], np.sqrt(np.mean((xi[valid] - p[valid]) ** 2)), atol=1e-9)
        assert np.isclose(row[f"mean_{k}"], p[valid].mean(), atol=1e-9)
    assert np.isclose(row["mean_xi"], xi[valid].mean(), atol=1e-9)
    assert np.isclose(row["valid"], valid.mean())
    assert np.isclose(row["eta_equiv"], pred["int"][valid].mean(), atol=1e-9)
    assert np.isclose(row["obgd_over_xi"], pred["obgd"][valid].mean() / xi[valid].mean(), atol=1e-9)
    assert "seeds_blowup" not in row                       # no abs_td / value column in this frame


def test_analysis_splits_phases_and_counts_blowups():
    """``--split-step`` reports the two phases separately, and the blow-up count reads
    ``abs_td`` / ``value`` (a failure the xi columns do not show): one seed whose value
    estimate reaches 1e5 while its xi stays small is counted, per phase."""
    from usrl.analysis import overshoot as A

    rows = []
    for seed in (0, 1, 2):
        for i, step in enumerate((100, 200, 300, 400)):
            row = {k: 0.0 for k in O.COLUMNS}
            row.update(ov_valid=1.0, ov_d2=1.0, ov_xi=0.3 if step <= 200 else 0.1, ov_xi_int=0.6, ov_xi_obgd=3.0,
                       ov_rate_xi_gt1=0.02 if step <= 200 else 0.0, abs_td=0.1, value=-2.0)
            if seed == 1 and step == 300:
                row.update(abs_td=40.0, value=-1e5)
            if seed == 2 and step == 400:
                row.update(abs_td=np.nan)
            rows.append(dict(row, step=step, seed=seed, method="m", env="e", run="r", hidden="[8]"))
    frame = pd.DataFrame(rows)
    whole = A.summarize(frame).iloc[0]
    assert whole["phase"] == "all" and whole["seeds"] == 3 and whole["seeds_blowup"] == 2
    assert whole["max_value"] == 1e5 and np.isinf(whole["max_abs_td"])
    assert np.isclose(whole["eta_equiv"], 0.6) and np.isclose(whole["obgd_over_xi"], 3.0 / 0.2)
    assert A.summarize(frame, blowup=1e6).iloc[0]["seeds_blowup"] == 1          # only the non-finite seed
    early, late = (r for _, r in A.summarize(frame, split_step=200).iterrows())
    assert (early["phase"], late["phase"]) == ("step<=200", "step>200")
    assert np.isclose(early["mean_xi"], 0.3) and np.isclose(late["mean_xi"], 0.1)
    assert np.isclose(early["rate_xi_gt1"], 0.02) and late["rate_xi_gt1"] == 0.0
    assert early["seeds_blowup"] == 0 and late["seeds_blowup"] == 2
    text = A.format_table(A.summarize(frame, split_step=200))
    assert "[step<=200]" in text and "seeds above threshold 2/3" in text
