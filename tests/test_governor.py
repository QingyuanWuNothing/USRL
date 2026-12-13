"""Drift-direction contraction diagnostic (supported) and the EXPERIMENTAL governor.

The MIX stage ``drift_rayleigh`` of the update operator (core/operator.py) measures, with
one JVP per step, Rayleigh quotients of the linearised TD operator along the EMA of the
applied parameter change; the governor mixes Baird's residual-gradient direction into the
update while the quotient signals expansion.

Exact checks: the JVP against closed-form quadratic forms, logging leaves training
untouched, forced mixing coefficients.  The toy problems (Baird's counterexample, a
convergent off-policy problem, a healthy on-policy one) run the real operator in float64
and PRINT what they measure (``pytest -s -k governor``); they assert only what held on
every seed and setting tried.  ``REPORT`` collects the printed numbers.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl.agents import EnvSpec, make_agent
from usrl.core.operator import make_operator, residual_lin

jax.config.update("jax_enable_x64", True)

tmap = jax.tree_util.tree_map
leaves = jax.tree_util.tree_leaves
F64 = jnp.float64
REPORT: list[str] = []


def report(line):
    REPORT.append(line)
    print("[governor] " + line)


# ----------------------------------------------------------------------- exact checks


def _linear_problem(seed=0, n=6):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=n), rng.normal(size=n), rng.normal(size=n), rng.normal(size=n), rng.normal(size=n))


@pytest.mark.parametrize("lamda", [0.0, 0.8])
def test_jvp_quotients_match_closed_form_for_linear_features(lamda):
    """q_s = uᵀ(z dᵀ)u / uᵀu and q_r = uᵀ(d dᵀ)u / uᵀu for the sampled transition, with u
    the drift EMA, z the trace and d = x − γx′ (float64, 1e-10)."""
    gamma, alpha, b_u, b_q = 0.9, 0.05, 0.7, 0.9
    w, x0, x1, x2, _ = _linear_problem()
    op = make_operator(gamma=gamma, lamda=lamda, lr=alpha, mix={"kind": "drift_rayleigh", "b_u": b_u, "b_q": b_q})
    params = {"w": jnp.asarray(w, F64)}
    st = op.init(params)
    ubar, z, qs, qr = np.zeros_like(w), np.zeros_like(w), 0.0, 0.0
    for t, (x, xn, r) in enumerate([(x0, x1, 0.3), (x1, x2, -0.7), (x2, x0, 1.1)]):
        res = lambda p, x=x, xn=xn: p["w"] @ x - gamma * (p["w"] @ xn)
        delta = r - res(params)
        new, st, info = op.update(st, params, {"w": jnp.asarray(x, F64)}, delta, False, lin=residual_lin(res, params))
        # closed form (NumPy)
        z = gamma * lamda * z + x
        d = x - gamma * xn
        uu = ubar @ ubar
        qs_inst = (ubar @ np.outer(z, d) @ ubar) / uu if uu > 0 else 0.0
        qr_inst = (ubar @ np.outer(d, d) @ ubar) / uu if uu > 0 else 0.0
        qs, qr = b_q * qs + (1 - b_q) * qs_inst, b_q * qr + (1 - b_q) * qr_inst
        w_new = np.asarray(params["w"]) + alpha * float(delta) * z
        ubar = b_u * ubar + (1 - b_u) * (w_new - np.asarray(params["w"]))
        np.testing.assert_allclose(np.asarray(new["w"]), w_new, rtol=0, atol=1e-12)   # logging only
        np.testing.assert_allclose(np.asarray(st.mix["ubar"]["w"]), ubar, rtol=0, atol=1e-12)
        for got, want in [(st.mix["qs"], qs), (st.mix["qr"], qr), (st.mix["qrp"], qr)]:
            assert abs(float(got) - want) < 1e-10
        if t > 0:
            assert abs(qs_inst) > 1e-3   # the check is not vacuous
        # the float32 diagnostics carry the same numbers
        np.testing.assert_allclose(float(info["drift_qs_inst"]), qs_inst, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(float(info["drift_qr_inst"]), qr_inst, rtol=1e-5, atol=1e-6)
        params = new


def test_applied_metric_uses_the_per_weight_scale():
    """With an OUTER stage the applied direction is z ⊘ D: q_s = <z/D, v><d, v> and
    q_rP = <d/D, v><d, v>, with D previewed from the unmixed update; q_r stays Euclidean."""
    gamma, b_q = 0.9, 0.5
    w, x0, x1, x2, u0 = _linear_problem(1)
    op = make_operator(gamma=gamma, lamda=0.0, lr=0.1, outer={"kind": "max_update", "beta": 0.9, "eps": 1e-8},
                       mix={"kind": "drift_rayleigh", "b_q": b_q})
    params = {"w": jnp.asarray(w, F64)}
    st = op.init(params)
    st = st._replace(mix=dict(st.mix, ubar={"w": jnp.asarray(u0, F64)}), outer={"w": jnp.asarray(np.abs(x2), F64)})
    res = lambda p: p["w"] @ x0 - gamma * (p["w"] @ x1)
    delta = 0.4 - res(params)
    _, st2, _ = op.update(st, params, {"w": jnp.asarray(x0, F64)}, delta, False, lin=residual_lin(res, params))
    big_d = np.maximum(0.9 * np.abs(x2), np.abs(float(delta) * x0)) + 1e-8
    v, d = u0 / np.linalg.norm(u0), x0 - gamma * x1
    assert abs(float(st2.mix["qs"]) - (1 - b_q) * ((x0 / big_d) @ v) * (d @ v)) < 1e-10
    assert abs(float(st2.mix["qrp"]) - (1 - b_q) * ((d / big_d) @ v) * (d @ v)) < 1e-10
    assert abs(float(st2.mix["qr"]) - (1 - b_q) * (d @ v) ** 2) < 1e-10


@pytest.mark.parametrize("lamda", [0.0, 0.8])
def test_forced_mixing_coefficient(lamda):
    """φ = 1 is the residual-gradient update θ += α δ (∇f − γ∇f′), whatever the trace
    holds; φ = 0 is the base update; the trace is the plain semi-gradient trace in both."""
    gamma, alpha = 0.9, 0.05
    w, x0, x1, x2, _ = _linear_problem(2)
    base = make_operator(gamma=gamma, lamda=lamda, lr=alpha)
    ops = {phi: make_operator(gamma=gamma, lamda=lamda, lr=alpha,
                              mix={"kind": "drift_rayleigh", "active": True, "phi_force": phi}) for phi in (0.0, 1.0)}
    p = {k: {"w": jnp.asarray(w, F64)} for k in ("base", 0.0, 1.0)}
    st = {"base": base.init(p["base"]), **{k: ops[k].init(p[k]) for k in ops}}
    w_rg = w.copy()
    for x, xn, r in [(x0, x1, 0.3), (x1, x2, -0.7), (x2, x0, 1.1)]:
        res = lambda q, x=x, xn=xn: q["w"] @ x - gamma * (q["w"] @ xn)
        g = {"w": jnp.asarray(x, F64)}
        p["base"], st["base"], _ = base.update(st["base"], p["base"], g, r - res(p["base"]), False)
        for k in ops:
            p[k], st[k], info = ops[k].update(st[k], p[k], g, r - res(p[k]), False, lin=residual_lin(res, p[k]))
            assert float(info["drift_phi"]) == k
        w_rg = w_rg + alpha * (r - (w_rg @ x - gamma * w_rg @ xn)) * (x - gamma * xn)
        np.testing.assert_array_equal(np.asarray(p[0.0]["w"]), np.asarray(p["base"]["w"]))
        np.testing.assert_allclose(np.asarray(p[1.0]["w"]), w_rg, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(st[0.0].z["w"]), np.asarray(st["base"].z["w"]))
    if lamda:
        assert not np.allclose(np.asarray(p[1.0]["w"]), np.asarray(p["base"]["w"]))


def test_gate_formula_restores_the_margin():
    """When the gate fires, (1-φ)·q_s + φ·q_ref = τ·q_ref; otherwise φ = 0."""
    tau = 0.5
    op = make_operator(gamma=0.9, lamda=0.0, lr=0.0, mix={"kind": "drift_rayleigh", "tau": tau, "b_q": 0.0})
    x, xn, u = np.array([1.0, 0.0]), np.array([2.0, 0.0]), np.array([1.0, 0.0])   # v(s)=w, v(s')=2w: q_s = 1-2γ < 0
    params = {"w": jnp.asarray([1.0, 0.0], F64)}
    st = op.init(params)
    st = st._replace(mix=dict(st.mix, ubar={"w": jnp.asarray(u, F64)}))
    res = lambda p: p["w"] @ x - 0.9 * (p["w"] @ xn)
    _, st, info = op.update(st, params, {"w": jnp.asarray(x, F64)}, jnp.asarray(1.0, F64), False, lin=residual_lin(res, params))
    qs, qr, phi = float(st.mix["qs"]), float(st.mix["qr"]), float(info["drift_phi"])
    assert np.isclose(qs, 1 - 2 * 0.9) and np.isclose(qr, (1 - 2 * 0.9) ** 2) and float(info["drift_gate"]) == 1.0
    assert np.isclose((1 - phi) * qs + phi * qr, tau * qr, atol=1e-6)
    res = lambda p: p["w"] @ x - 0.9 * (p["w"] @ x)   # on-policy self-loop: q_s = (1-γ) > τ(1-γ)²
    _, st, info = op.update(st, params, {"w": jnp.asarray(x, F64)}, jnp.asarray(1.0, F64), False, lin=residual_lin(res, params))
    assert float(info["drift_gate"]) == 0.0 and float(info["drift_phi"]) == 0.0


# ----------------------------------------------------------------------- agents

SPEC_D = EnvSpec((4,), "discrete", n_actions=3, time_limit=50)
SPEC_C = EnvSpec((4,), "continuous", action_dim=2, time_limit=50)
Q_CFG = dict(act_first=True, total_steps=600, optimizer="streaming_v3", optimizer_kwargs={"lr": 3e-4}, hidden=[16, 16])
AC_CFG = dict(total_steps=600, optimizer="streaming_v3", hidden=[16, 16])
CASES = {"stream_q": ("stream_q", Q_CFG, SPEC_D), "stream_sarsa": ("stream_q", dict(Q_CFG, backup="sampled"), SPEC_D),
         "stream_q_fsd": ("stream_q", dict(Q_CFG, optimizer="fsd", optimizer_kwargs={"lr": 1e-3}, trace_cut="before"), SPEC_D),
         "stream_q_obgd": ("stream_q", dict(Q_CFG, optimizer="obgd", optimizer_kwargs={"lr": 1.0}, act_first=False), SPEC_D),
         "stream_ac": ("stream_ac", AC_CFG, SPEC_D), "stream_ac_gauss": ("stream_ac", AC_CFG, SPEC_C)}


def _rollout(name, cfg, spec, steps=300, seed=0):
    """The runner's per-step protocol on a fixed synthetic transition stream (jitted scan)."""
    agent = make_agent(name, cfg, spec)
    k0, k1, kd = jax.random.split(jax.random.PRNGKey(seed), 3)
    state, s = agent.reset_obs(agent.init(k0), jnp.zeros(spec.obs_shape))
    state, a = agent.act(state, s, k1)

    def step(carry, t):
        state, s, a = carry
        kx, kr, kt, ku, ka = jax.random.split(jax.random.fold_in(kd, t), 5)
        raw, r = jax.random.normal(kx, spec.obs_shape), jax.random.normal(kr, ())
        term, trunc = jax.random.uniform(kt) < 0.03, (t % 37) == 36
        state, s2, r = agent.observe(state, raw, r, term, trunc)
        state, a2, info = agent.update(state, s, a, r, s2, term, trunc, ku)

        def reset(_):
            st, s0 = agent.reset_obs(state, jnp.ones(spec.obs_shape))
            if agent.carry_action_across_reset:
                return st, s0, a2
            return (*agent.act(st, s0, ka)[:1], s0, agent.act(st, s0, ka)[1])

        state, s2, a2 = jax.lax.cond(term | trunc, reset, lambda _: (state, s2, a2), None)
        return (state, s2, a2), (a2, info)

    (state, _, _), (actions, info) = jax.jit(lambda c: jax.lax.scan(step, c, jnp.arange(steps)))((state, s, a))
    return agent, jax.device_get(state), np.asarray(actions), jax.device_get(info)


def _shared_equal(state, ref, critic):
    """Every leaf of ``ref`` is bit-identical in ``state`` (which may also hold MIX state)."""
    for k, v in ref.items():
        got = state[k]._replace(mix=()) if k == critic + "_opt" else state[k]
        for x, y in zip(leaves(got), leaves(v), strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=k)


@pytest.mark.parametrize("case", sorted(CASES))
def test_logging_changes_neither_parameters_nor_actions(case):
    name, cfg, spec = CASES[case]
    agent, ref_state, ref_actions, ref_info = _rollout(name, cfg, spec)
    _, state, actions, info = _rollout(name, dict(cfg, contraction_log=True), spec)
    np.testing.assert_array_equal(actions, ref_actions)
    _shared_equal(state, ref_state, agent.critic)
    c = agent.critic
    assert set(info) - set(ref_info) == {f"{c}_drift_{k}" for k in
                                         ("qs", "qr", "qrp", "qs_inst", "qr_inst", "gate", "phi", "norm")}
    for k in ref_info:
        np.testing.assert_array_equal(info[k], ref_info[k], err_msg=k)
    assert all(np.all(np.isfinite(v)) for v in info.values())
    assert np.any(info[f"{c}_drift_qr"] > 0) and np.all(info[f"{c}_drift_qr"] >= 0)
    assert set(np.unique(info[f"{c}_drift_gate"])) <= {0.0, 1.0}
    report(f"{case} (random transitions, 300 steps): gate fired on {info[f'{c}_drift_gate'].mean():.3f} of steps, "
           f"mean would-be phi {info[f'{c}_drift_phi'].mean():.3f}")


@pytest.mark.parametrize("case", ["stream_q", "stream_ac"])
def test_arm_off_is_the_base_preset_and_phi_zero_is_too(case):
    name, cfg, spec = CASES[case]
    agent, ref_state, ref_actions, _ = _rollout(name, cfg, spec)
    _, off_state, off_actions, off_info = _rollout(name, dict(cfg, governor=False, contraction_log=False,
                                                              governor_kwargs={"tau": 0.9}), spec)
    np.testing.assert_array_equal(off_actions, ref_actions)
    assert off_state[agent.critic + "_opt"].mix == () and not any("drift" in k for k in off_info)
    _shared_equal(off_state, ref_state, agent.critic)
    for x, y in zip(leaves(off_state), leaves(ref_state), strict=True):   # the state tree itself is unchanged
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    # the governor code path with φ forced to 0 is the base update
    _, state, actions, _ = _rollout(name, dict(cfg, governor=True, governor_kwargs={"phi_force": 0.0}), spec)
    np.testing.assert_array_equal(actions, ref_actions)
    _shared_equal(state, ref_state, agent.critic)
    # ... and with the gate live it is a different update (the arm does something)
    _, state, _, info = _rollout(name, dict(cfg, governor=True), spec)
    assert info[f"{agent.critic}_drift_phi"].max() > 0
    assert any(not np.array_equal(x, y) for x, y in zip(leaves(state[agent.critic]), leaves(ref_state[agent.critic])))
    assert all(np.all(np.isfinite(x)) for x in leaves(state[agent.critic]))


@pytest.mark.parametrize("case", ["stream_q", "stream_sarsa", "stream_ac"])
def test_agent_linearisation_is_the_gradient_of_the_td_error(case):
    """<d, v> from the agent's JVP equals −<∇δ, v> by reverse mode, including through the
    max backup and at a terminal transition."""
    name, cfg, spec = CASES[case]
    agent = make_agent(name, dict(cfg, contraction_log=True, x64=True), spec)
    state = agent.init(jax.random.PRNGKey(0))
    c = agent.critic
    s, s2 = jnp.asarray([0.1, -0.3, 0.5, 0.2]), jnp.asarray([0.4, 0.1, -0.2, 0.3])
    v = tmap(lambda x: jnp.cos(jnp.arange(x.size, dtype=x.dtype).reshape(x.shape)), state[c])
    for term in (False, True):
        tr = (s, jnp.int32(1), 0.7, s2, jnp.asarray(term), jnp.asarray(False))
        from usrl.core.agent import Transition
        t = Transition(*tr, tr[4], agent.continuation(tr[4], tr[5]))
        _, sig = agent.signal(state, t, jnp.int32(2), jax.random.PRNGKey(1))
        boot = (lambda p: agent.bootstrap(p, t, jnp.int32(2), agent.epsilon(state["t"]))) if name == "stream_q" \
            else (lambda p: agent.bootstrap(p, t))
        gdelta = jax.grad(lambda p: 0.7 + agent.gamma * t.cont * boot(p) - agent.predict(p, t))(state[c])
        want = -sum(float(jnp.sum(a * b)) for a, b in zip(leaves(gdelta), leaves(v)))
        assert abs(float(sig.lin.jvp(v)) - want) < 1e-10 and abs(want) > 1e-6
        for a, b in zip(leaves(sig.lin.grad()), leaves(gdelta)):
            np.testing.assert_allclose(np.asarray(a), -np.asarray(b), rtol=0, atol=1e-12)


@pytest.mark.parametrize("name,cfg,spec", [
    ("stream_c51", dict(Q_CFG, contraction_log=True), SPEC_D),
    ("stream_qrc", dict(Q_CFG, governor=True), SPEC_D),
    ("stream_rac", dict(total_steps=100, hidden=[16, 16], contraction_log=True), SPEC_C),
    ("stream_q", dict(Q_CFG, contraction_log=True, popart_beta=1e-3, optimizer="obgd"), SPEC_D),
])
def test_unsupported_combinations_are_refused(name, cfg, spec):
    with pytest.raises(ValueError, match="contraction_log / governor"):
        make_agent(name, cfg, spec).init(jax.random.PRNGKey(0))


# ----------------------------------------------------------------------- linear toys
# Set USRL_GOVERNOR_LONG=1 for the longer runs quoted in docs/unified_framework.md §2.8.

LONG = bool(os.environ.get("USRL_GOVERNOR_LONG"))
TOY_STEPS = 300_000 if LONG else 100_000
TOY_SEEDS = list(range(10 if LONG else 3))


def run_linear(lanes, gamma, r_std, steps, mode="td", on_policy=False, w0=None):
    """Linear TD(λ) through the real operator in float64, one compiled program for all
    ``lanes``: a dict of per-lane arrays ``phi`` [n, k], ``P`` [n, n], ``mu`` [n], ``r`` [n],
    ``alpha``, ``lamda``, ``seed`` and (unless mode "td") ``tau``, ``b_u``, ``b_q``.
    Off-policy: s ~ mu i.i.d. and s′ ~ P[s], no importance weights; on-policy: a trajectory
    of P.  mode: "td" (no MIX stage), "log" (logging only), "gov" (governor), "rg" (φ forced
    to 1).  Returns per lane: max|w| per step, final w, mean of w over the second half,
    gate rate, mean φ."""
    lanes = {k: jnp.asarray(v, jnp.uint32 if k == "seed" else F64) for k, v in lanes.items()}

    def one(ln):
        mix = None
        if mode != "td":
            mix = {"kind": "drift_rayleigh", "tau": ln["tau"], "b_u": ln["b_u"], "b_q": ln["b_q"],
                   "active": mode != "log", "phi_force": 1.0 if mode == "rg" else None}
        op = make_operator(gamma=gamma, lamda=ln["lamda"], lr=ln["alpha"], mix=mix)
        phi, P, mu, r_mean = ln["phi"], ln["P"], ln["mu"], ln["r"]
        start = jnp.zeros(phi.shape[1], F64) if w0 is None else jnp.asarray(w0, F64)

        def step(carry, t):
            w, st, s, avg, gate, mphi = carry
            k1, k2, k3 = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(ln["seed"]), t), 3)
            s = s if on_policy else jax.random.categorical(k1, jnp.log(mu)).astype(jnp.int32)
            s2 = jax.random.categorical(k2, jnp.log(P[s])).astype(jnp.int32)
            r = r_mean[s] + r_std * jax.random.normal(k3, (), F64)
            x, x2 = phi[s], phi[s2]
            res = lambda p: p["w"] @ x - gamma * (p["w"] @ x2)
            kw = {"lin": residual_lin(res, w)} if mix else {}
            w, st, info = op.update(st, w, {"w": x}, r - res(w), False, **kw)
            avg = avg + jnp.where(t >= steps // 2, w["w"], 0.0)
            carry = (w, st, s2, avg, gate + info.get("drift_gate", 0.0), mphi + info.get("drift_phi", 0.0))
            return carry, jnp.max(jnp.abs(w["w"]))

        w = {"w": start}
        init = (w, op.init(w), jnp.int32(0), jnp.zeros_like(start), jnp.zeros((), jnp.float32), jnp.zeros((), jnp.float32))
        (w, _, _, avg, gate, mphi), peak = jax.lax.scan(step, init, jnp.arange(steps))
        return peak, w["w"], avg / (steps - steps // 2), gate / steps, mphi / steps

    return tuple(np.asarray(x, np.float64) for x in jax.jit(jax.vmap(one))(lanes))


def make_lanes(problems, settings, seeds):
    """The product problems x settings x seeds, problem-major.  ``problems``: dicts with
    phi, P, mu, r; ``settings``: dicts of scalars (alpha, lamda, tau, b_u, b_q)."""
    rows = [dict(p, **c, seed=s) for p in problems for c in settings for s in seeds]
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}


def first_above(peak, bound):
    """Per lane: the first step with max|w| > bound or non-finite, or -1."""
    bad = ~(peak <= bound)
    return np.where(bad.any(axis=1), bad.argmax(axis=1), -1)


def fmt(x, digits=3):
    return np.array2string(np.asarray(x, np.float64), precision=digits, separator=", ", floatmode="maxprec", max_line_width=10_000)


# Baird's 7-state star (Sutton & Barto fig. 11.1) in the form the proposal and its critics
# used: states sampled uniformly, the target policy always moves to the lower state, all
# rewards 0, γ = 0.99, no importance weights, TD(0), w0 = (1,1,1,1,1,1,10,1).
BAIRD_PHI = np.zeros((7, 8))
for _i in range(6):
    BAIRD_PHI[_i, _i], BAIRD_PHI[_i, 7] = 2.0, 1.0
BAIRD_PHI[6, 6], BAIRD_PHI[6, 7] = 1.0, 2.0
BAIRD_P = np.zeros((7, 7))
BAIRD_P[:, 6] = 1.0
BAIRD = {"phi": BAIRD_PHI, "P": BAIRD_P, "mu": np.full(7, 1 / 7), "r": np.zeros(7)}
BAIRD_W0 = np.array([1.0, 1, 1, 1, 1, 1, 10, 1])
BLOWN = 1e6
DEFAULTS = {"tau": 0.5, "b_u": 0.99, "b_q": 0.99}


def _baird(settings, mode, steps=None):
    """[len(settings), seeds] arrays: first step above BLOWN (-1: never), peak max|w|,
    final max|v|, gate rate, mean φ."""
    steps = steps or TOY_STEPS
    peak, w, _, gate, mphi = run_linear(make_lanes([BAIRD], [dict(c, lamda=0.0) for c in settings], TOY_SEEDS),
                                        0.99, 0.0, steps, mode, w0=BAIRD_W0)
    shape = (len(settings), len(TOY_SEEDS))
    with np.errstate(invalid="ignore", over="ignore"):
        v = np.abs(w @ BAIRD_PHI.T).max(axis=1)
    return tuple(x.reshape(shape) for x in (first_above(peak, BLOWN), np.nanmax(peak, axis=1), v, gate, mphi))


def _baird_line(tag, blown, peak, v, gate, mphi):
    n = len(blown)
    return (f"{tag}: |w| > {BLOWN:g} on {int((blown >= 0).sum())}/{n} seeds"
            + (f" (first at steps {blown[blown >= 0].min()}..{blown.max()})" if (blown >= 0).any() else "")
            + f"; peak max|w| {peak.max():.3g}; final max|v| {v.min():.2g}..{v.max():.2g};"
            f" gate rate {gate.mean():.3f}, mean phi {mphi.mean():.3f}")


def test_baird_semi_gradient_diverges_and_residual_gradient_does_not():
    """The robust part: plain TD(0) blows up on every seed, the residual-gradient update
    (φ forced to 1 through the governor's code path) stays bounded, and the logging-only
    stage has the gate open on most steps before the blow-up."""
    alphas = [dict(DEFAULTS, alpha=a) for a in (0.01, 0.1)]
    td, rg, log = _baird(alphas, "td"), _baird(alphas, "rg"), _baird(alphas, "log", steps=3000)
    for i, c in enumerate(alphas):
        report(_baird_line(f"Baird TD(0) alpha={c['alpha']}, {TOY_STEPS} steps", *(x[i] for x in td)))
        report(_baird_line(f"Baird residual gradient (phi forced to 1) alpha={c['alpha']}", *(x[i] for x in rg)))
        report(f"Baird logging only alpha={c['alpha']}, first 3000 steps: gate rate per seed {fmt(log[3][i])}, "
               f"would-be phi {log[4][i].mean():.3f}")
    assert (td[0] >= 0).all()
    assert (rg[0] < 0).all() and rg[1].max() <= 10.0 + 1e-9   # never above the initial max|w|
    assert (log[3] > 0.5).all()


def test_baird_governor_report():
    """REPORT: does the governor prevent the divergence, and how sensitive is that to
    (τ, b_u, b_q)?  Asserted only: τ = 1 (residual gradient whenever the gate is open,
    so not a matter of tuning) stays bounded."""
    grid = [(0.5, 0.99, 0.99), (0.5, 0.99, 0.999), (0.5, 0.999, 0.99), (0.5, 0.9, 0.99), (0.5, 0.99, 0.9),
            (0.5, 0.999, 0.999), (0.1, 0.99, 0.99), (0.25, 0.99, 0.99), (0.75, 0.99, 0.99), (1.0, 0.99, 0.99)]
    settings = [{"alpha": a, "tau": t, "b_u": u, "b_q": q} for a in (0.01, 0.1) for t, u, q in grid]
    out = _baird(settings, "gov")
    bounded = 0
    for i, c in enumerate(settings):
        row = [x[i] for x in out]
        bounded += int((row[0] < 0).all())
        report(_baird_line(f"Baird governor alpha={c['alpha']} tau={c['tau']} b_u={c['b_u']} b_q={c['b_q']}", *row))
        if c["tau"] == 1.0:
            assert (row[0] < 0).all()
    assert ((out[4] >= 0) & (out[4] <= 1)).all()
    report(f"Baird governor, {TOY_STEPS} steps: bounded (|w| <= {BLOWN:g}) on all {len(TOY_SEEDS)} seeds in "
           f"{bounded} of {len(settings)} settings")


def _random_mrp(rng, n, k, on_policy):
    P = rng.dirichlet(np.full(n, 0.3), size=n)
    if on_policy:
        vals, vecs = np.linalg.eig(P.T)
        mu = np.real(vecs[:, np.argmax(np.real(vals))])
        mu = np.abs(mu) / np.abs(mu).sum()
    else:
        mu = rng.dirichlet(np.full(n, 0.3))
        mu = (mu + 0.01) / (mu + 0.01).sum()
    return {"phi": rng.normal(size=(n, k)), "P": P, "mu": mu, "r": rng.normal(size=n)}


def _fixed_point(m, gamma):
    A = m["phi"].T @ np.diag(m["mu"]) @ (np.eye(len(m["mu"])) - gamma * m["P"]) @ m["phi"]
    return A, np.linalg.solve(A, m["phi"].T @ (m["mu"] * m["r"]))


def _convergent_but_indefinite(count=4, gamma=0.95, alpha=0.005):
    """Off-policy problems (8 states, 4 features) on which expected TD(0) converges
    (eigenvalues of A in the right half-plane, α inside the stable range) although the
    symmetric part of A is indefinite: contraction fails along some directions only."""
    found, seed = [], 0
    while len(found) < count:
        m = _random_mrp(np.random.default_rng(seed), 8, 4, on_policy=False)
        A, theta = _fixed_point(m, gamma)
        eig, sym = np.linalg.eigvals(A), np.linalg.eigvalsh((A + A.T) / 2)
        if eig.real.min() > 0.02 and sym.min() < -0.02 and np.abs(1 - alpha * eig).max() < 1:
            found.append((seed, m, theta, eig.real.min(), sym.min()))
        seed += 1
    return found


def test_convergent_off_policy_problem_report():
    """REPORT: on off-policy problems where TD(0) converges, how often does the gate fire,
    and what does acting on it cost?  Asserted: logging is inert, and plain TD(0) does
    approach its fixed point on these problems (median over seeds)."""
    gamma, alpha, n = 0.95, 0.005, len(TOY_SEEDS)
    problems = _convergent_but_indefinite()
    lanes = make_lanes([m for _, m, *_ in problems], [dict(DEFAULTS, alpha=alpha, lamda=0.0)], TOY_SEEDS)
    td, log, gov = (run_linear(lanes, gamma, 0.1, TOY_STEPS, mode) for mode in ("td", "log", "gov"))
    np.testing.assert_array_equal(log[2], td[2])
    for i, (seed, m, theta, re_min, sym_min) in enumerate(problems):
        rows = slice(i * n, (i + 1) * n)
        rel = lambda out: np.linalg.norm(out[2][rows] - theta, axis=1) / np.linalg.norm(theta)
        report(f"off-policy problem {seed} (min Re eig A {re_min:.3f}, min eig sym A {sym_min:.3f}), {TOY_STEPS} steps, "
               f"distance of the averaged iterate to the TD fixed point as median (max) over {n} seeds: TD(0) "
               f"{np.median(rel(td)):.3f} ({rel(td).max():.3f}); governor {np.median(rel(gov)):.3f} ({rel(gov).max():.3f}) "
               f"with gate rate {gov[3][rows].mean():.3f}, mean phi {gov[4][rows].mean():.3f}; logging only: gate rate "
               f"{log[3][rows].mean():.3f} (per seed {fmt(log[3][rows])}), would-be phi {log[4][rows].mean():.3f}")
        assert np.median(rel(td)) < 0.25   # the governor reached 0.8 on one of them


def test_healthy_on_policy_problem_report():
    """REPORT: gate rate on on-policy stochastic MRPs (10 states, 4 features, γ 0.9, noisy
    rewards), where A is positive definite, for TD(0) and TD(0.8).  Asserted for TD(0)
    only: the gate stays shut and the solution does not move.  With a trace the gate rate
    was NOT robustly small (see the report), so nothing is asserted about it."""
    gamma, alpha, n = 0.9, 0.02, len(TOY_SEEDS)
    problems = [_random_mrp(np.random.default_rng(100 + i), 10, 4, on_policy=True) for i in range(4 if LONG else 3)]
    settings = [dict(DEFAULTS, alpha=alpha, lamda=lam) for lam in (0.0, 0.8)]
    lanes = make_lanes(problems, settings, TOY_SEEDS)
    td, gov = (run_linear(lanes, gamma, 0.5, TOY_STEPS, mode, on_policy=True) for mode in ("td", "gov"))
    shift = np.linalg.norm(gov[2] - td[2], axis=1) / np.linalg.norm(td[2], axis=1)
    for i in range(len(problems)):
        for j, c in enumerate(settings):
            rows = slice((i * len(settings) + j) * n, (i * len(settings) + j + 1) * n)
            report(f"on-policy MRP {i} lambda={c['lamda']}, {TOY_STEPS} steps: governor gate rate {gov[3][rows].mean():.5f} "
                   f"(per seed {fmt(gov[3][rows], 5)}), mean phi {gov[4][rows].mean():.5f}, relative change of the "
                   f"averaged solution {shift[rows].max():.4f}")
            if c["lamda"] == 0.0:
                assert gov[3][rows].max() < 0.01 and shift[rows].max() < 0.01


# ----------------------------------------------------------------------- the preset


def test_governed_preset_short_run_is_finite(tmp_path):
    """A short CPU run of ``governed_q_lambda`` on CartPole through the real runner: no
    NaN, the diagnostics reach diagnostics.csv, and the logging-only twin reproduces
    ``stream_q_2026``'s episodes."""
    import json

    import pandas as pd

    from usrl.runner import run

    def train(method, name, overrides=()):
        out = run(method, "JAX/CartPole-v1", [0, 1], total_steps=4000, out_dir=str(tmp_path), run_name=name,
                  overrides=list(overrides), log_interval=1000, verbose=False, device="cpu")
        status = json.loads((out / "status.json").read_text())
        assert status["finished"] and status["diverged"] == {}
        return pd.read_csv(out / "diagnostics.csv"), pd.read_csv(out / "episodes.csv")

    diag, eps = train("governed_q_lambda", "governed")
    cols = [c for c in diag.columns if c.startswith("q_drift_")]
    assert sorted(cols) == sorted(f"q_drift_{k}" for k in ("qs", "qr", "qrp", "qs_inst", "qr_inst", "gate", "phi", "norm"))
    assert np.isfinite(diag.to_numpy()).all() and len(eps) > 0
    log_diag, log_eps = train("governed_q_lambda", "logging", ["agent.governor=false"])
    _, base_eps = train("stream_q_2026", "base")
    pd.testing.assert_frame_equal(log_eps, base_eps)
    for tag, d, e in (("governor", diag, eps), ("logging only (= stream_q_2026)", log_diag, log_eps)):
        report(f"CartPole 4000 steps, 2 seeds, {tag}: gate rate {d['q_drift_gate'].mean():.3f}, mean phi "
               f"{d['q_drift_phi'].mean():.3f}, mean episode return {e['return'].mean():.1f}")
