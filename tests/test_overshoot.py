"""Overshoot measurement pass (core/overshoot.py) and the implicit GLOBAL stages.

The diagnostic is checked against its definition: realized xi = (δ − δ⁺)/δ versus the
forward-mode prediction, exactly for linear values and to first order for a LayerNorm
MLP; switching it on must not change training.  The method arms (``implicit_state``,
``implicit_jvp``) are checked for the algebra they do satisfy, and one test documents
the known counterexample that refuted them as a stabiliser (traced linear TD)."""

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


# ------------------------------------------------------------------ the method arms


def _random_ctx(rng, outer=True, kappa=None):
    tree = lambda scale=1.0: {"a": jnp.asarray(rng.normal(size=(3, 4)) * scale), "b": jnp.asarray(rng.normal(size=5) * scale)}
    g, z = tree(), tree(2.0)
    diff = tree()   # stands for g − γ·c·∇B[f](s′)
    lin = (lambda v: sum(jnp.sum(x * y) for x, y in zip(jax.tree_util.tree_leaves(v), jax.tree_util.tree_leaves(diff))))
    if kappa is not None:
        lin = lambda v: jnp.asarray(kappa)
    D = jax.tree_util.tree_map(lambda x: jnp.abs(x) + 0.1, tree()) if outer else None
    return {"g": g, "z": z, "D": D, "P": None, "lin": lin, "momentum": 0.0, "lr": float(10 ** rng.uniform(-3, 3)),
            "t": jnp.asarray(1.0), "gl": 0.72}


@pytest.mark.parametrize("floor", ["state", "trace"])
def test_arm_m_algebra(x64, floor):
    """β ≤ lr;  β·max(k, κ) < η;  hence first-order xi = β·κ < η when κ ≥ 0 (and β·κ ≤ 0
    when κ < 0: no step size repairs that, the stage only refuses to enlarge the step)."""
    from usrl.core.operator import GLOBAL, _dot_div, tmap

    rng, eta = np.random.default_rng(0), 0.5
    _, apply = GLOBAL["implicit_state"](eta=eta, floor=floor)
    seen_neg = seen_pos = 0
    for i in range(200):
        ctx = _random_ctx(rng, outer=bool(i % 2))
        _, alpha = apply((), ctx)
        beta = ctx["lr"] * float(alpha)
        w = ctx["z"] if ctx["D"] is None else tmap(lambda z, d: z / d, ctx["z"], ctx["D"])
        kappa = float(ctx["lin"](w))
        k = float(state_contraction(ctx)) if floor == "state" else float(_dot_div(ctx["z"], ctx["z"], ctx["D"]))
        assert k >= 0 and 0 < beta <= ctx["lr"]
        assert beta * max(k, kappa) < eta
        if kappa >= 0:
            seen_pos += 1
            assert 0 <= beta * kappa < eta
        else:
            seen_neg += 1
            assert beta * kappa < 0
    assert seen_neg > 20 and seen_pos > 20


def test_arm_p_algebra(x64):
    """β is fixed before this step's κ is seen (so it reads s and the history only);
    β ≤ lr and β·k_s ≤ η/r̄ ≤ η;  r̄ ≥ 1 is an EMA of max(κ/k_s, 1) started at 1."""
    from usrl.core.operator import GLOBAL

    rng, eta, b = np.random.default_rng(1), 0.5, 0.9
    init, apply = GLOBAL["implicit_jvp"](eta=eta, b=b)
    rbar = init({"a": jnp.zeros(3)})
    assert float(rbar) == 1.0
    for i in range(200):
        ctx = _random_ctx(rng, outer=bool(i % 2))
        k = float(state_contraction(ctx))
        new_rbar, alpha = apply(rbar, ctx)
        for other in (-3.0, 0.0, 50.0 * k):   # β does not depend on the sampled next state
            _, alpha_other = apply(rbar, dict(ctx, lin=lambda v, c=other: jnp.asarray(c)))
            assert float(alpha_other) == float(alpha)
        beta = ctx["lr"] * float(alpha)
        assert 0 < beta <= ctx["lr"] and beta * k * float(rbar) < eta
        assert float(new_rbar) >= 1.0
        rbar = new_rbar
    new_rbar, _ = apply(jnp.asarray(1.0), dict(ctx, lin=lambda v: jnp.asarray(3.0 * k)))
    assert np.isclose(float(new_rbar), b + (1 - b) * 3.0)


def test_implicit_stages_need_the_linearization_and_no_momentum():
    w = {"w": jnp.ones(3)}
    for kind in ("implicit_state", "implicit_jvp"):
        op = make_operator(glob=kind)
        with pytest.raises(ValueError, match="lin="):
            op.update(op.init(w), w, w, jnp.asarray(1.0))
        op = make_operator(glob=kind, momentum=0.9)
        with pytest.raises(ValueError, match="momentum"):
            op.update(op.init(w), w, w, jnp.asarray(1.0), lin=lambda v: jnp.sum(v["w"]))


def test_eta_one_trace_floor_without_bootstrap_is_implicit_td(x64):
    """γ = 0 (κ = <z, x>), λ = 0, η = 1, any floor: β = lr/(1 + lr·‖x‖²), the implicit
    (proximal) step of Tamar et al. 2014 / Kim et al. 2025."""
    rng = np.random.default_rng(0)
    x, w = jnp.asarray(rng.normal(size=5)), {"w": jnp.asarray(rng.normal(size=5))}
    for kind in ("implicit_state", "implicit_jvp"):
        for floor in ("state", "trace"):
            op = make_operator(gamma=0.0, lamda=0.0, lr=7.0, glob={"kind": kind, "eta": 1.0, "floor": floor})
            _, _, info = op.update(op.init(w), w, {"w": x}, jnp.asarray(0.3), lin=lambda v: v["w"] @ x)
            np.testing.assert_allclose(info["step_size"], 7.0 / (1.0 + 7.0 * float(x @ x)), rtol=1e-6)


@pytest.mark.parametrize("method", ["implicit_q_lambda_state", "implicit_q_lambda_jvp"])
def test_implicit_presets_keep_the_first_order_xi_below_eta(method):
    """The arms inside stream_q (float32, LayerNorm MLP): step sizes stay finite and below
    lr, and arm M's first-order xi stays below η on steps with κ ≥ 0."""
    name, cfg = _preset_cfg(method, overshoot_diagnostics=True)
    agent = make_agent(name, dict(cfg, hidden=[32, 32]), SPEC)
    lr, eta = cfg["optimizer_kwargs"]["lr"], cfg["optimizer_kwargs"]["glob"]["eta"]
    seen = 0
    for s in _steps(agent, 60):
        p = s["probe"]
        assert 0 < float(p["scale"]) <= lr
        if method.endswith("state") and float(s["kappa"]) >= 0 and abs(float(s["delta"])) > 1e-6:
            seen += 1
            assert float(s["xi_jvp"]) < eta + 1e-5
    assert seen > 10 or method.endswith("jvp")


# ---- known weakness -------------------------------------------------------------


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


def _linear_td(P, X, r, glob, lr, gamma=0.9, lam=0.8, steps=20_000):
    """On-policy linear TD(λ) through the operator; returns (averaged iterate, max |w|)."""
    op = make_operator(gamma=gamma, lamda=lam, lr=lr, glob=glob)
    Xj, rj, logits = jnp.asarray(X), jnp.asarray(r), jnp.log(jnp.asarray(P))

    def step(carry, key):
        w, st, s, total, peak = carry
        s2 = jax.random.categorical(key, logits[s])
        x, x2 = Xj[s], Xj[s2]
        delta = rj[s] + gamma * w["w"] @ x2 - w["w"] @ x
        w, st, _ = op.update(st, w, {"w": x}, delta, lin=lambda v: v["w"] @ (x - gamma * x2))
        return (w, st, s2, total + w["w"], jnp.maximum(peak, jnp.max(jnp.abs(w["w"])))), None

    w0 = {"w": jnp.zeros(X.shape[1])}
    carry = (w0, op.init(w0), 0, w0["w"], jnp.zeros(()))
    (_, _, _, total, peak), _ = jax.jit(lambda c: jax.lax.scan(step, c, jax.random.split(jax.random.PRNGKey(0), steps)))(carry)
    return np.asarray(total) / steps, float(peak)


def test_known_weakness_state_floor_diverges_on_traced_linear_td(x64):
    """DOCUMENTS A KNOWN WEAKNESS (the red team's counterexample), it does not defend the
    method.  On-policy linear TD(0.8) on a random 10-state MRP (d = 4, γ = 0.9, η = 0.5):
    plain TD at a small step reaches the TD(λ) fixed point, while both arms with the
    state-only floor k_s blow up at lr = 100 and at lr = 1.  The floor that is stable is
    <z, z> (``floor="trace"``), i.e. published implicit TD(λ), and it does not need κ."""
    P, X, r = _mrp(1)
    w_fp, rmsve = _td_lambda_fixed_point(P, X, r, 0.9, 0.8)
    base = rmsve(w_fp)
    w_td, _ = _linear_td(P, X, r, None, 0.005)
    assert abs(rmsve(w_td) - base) < 0.1 * base
    report = [f"TD(λ) fixed point RMSVE {base:.3f}; plain TD lr=0.005 {rmsve(w_td):.3f}"]
    for kind in ("implicit_state", "implicit_jvp"):
        for lr in (100.0, 1.0):
            w, peak = _linear_td(P, X, r, {"kind": kind, "eta": 0.5}, lr)
            report.append(f"{kind} floor=state lr={lr:g}: max|w| {peak:.3g}")
            assert not np.isfinite(peak) or peak > 1e6, (kind, lr, peak)        # diverges
        w, peak = _linear_td(P, X, r, {"kind": kind, "eta": 0.5, "floor": "trace"}, 100.0)
        report.append(f"{kind} floor=trace lr=100: RMSVE {rmsve(w):.3f}, max|w| {peak:.3g}")
        assert np.isfinite(peak) and peak < 100 and rmsve(w) < 2.0 * base       # the published rule is stable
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
    assert "xi_jvp" in A.format_table(table)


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
