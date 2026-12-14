"""TO-BIT (true-online TD(λ) with a bounded, NLMS-guarded per-weight step inside a dutch
trace): the linear exactness claim against a brute-force online λ-return algorithm, the
per-weight bound, the reductions to existing rules, the agents' f_old bookkeeping, and a
short run.  After the H100 screen the proposed method is BMG (the same bounded, guarded
step in an accumulating trace, lr 1e-3; presets ``bmg``, ``q_lambda_bmg``,
``ac_lambda_bmg``) and the dutch trace and dV are optional operator features: the BMG
section below tests the redesign, the rest tests those options.  Both are new and
unvalidated; these tests check the mechanism."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl.agents import EnvSpec, make_agent
from usrl.core.operator import PRESETS, from_preset, make_operator

jax.config.update("jax_enable_x64", True)   # as tests/test_core.py; the exactness test needs float64

F64 = jnp.float64
leaves = jax.tree_util.tree_leaves


# ---------------------------------------------------------------- linear exactness


def ref_step_sizes(phi, lr, kind, beta, eta_n, guard, floor=1e-3, floor_beta=0.999, eps=1e-8):
    """NumPy transcription of the INNER stages for one weight vector: the full per-weight
    step lr·P_t for every t.  P_t depends on φ_0..φ_t only (a predictable step)."""
    m, a, out = np.zeros(phi.shape[1]), 0.0, []
    for t, x in enumerate(phi, 1):
        if kind == "bmax":
            a = floor_beta * a + (1 - floor_beta) * np.abs(x).mean()
            m = np.maximum(np.maximum(beta * m, np.abs(x)), floor * a / (1 - floor_beta**t))
            pbar = np.where(m == 0, 0.0, 1.0 / np.where(m == 0, 1.0, m))
        else:
            m = beta * m + (1 - beta) * x**2
            pbar = np.where(m == 0, 0.0, 1.0 / np.sqrt(m / (1 - beta**t) + eps))
        n = lr * np.sum(x * pbar * x)
        out.append(lr * pbar / (max(1.0, n / eta_n) if guard == "hard" else 1.0 + n / eta_n))
    return np.array(out)


def online_lambda_return(phi, r, P, gamma, lam, theta0):
    """Brute force (van Seijen et al. 2016, online λ-return algorithm): for every horizon h
    redo all updates θ^h_{k+1} = θ^h_k + P_k φ_k (G^{λ|h}_k - θ^h_k·φ_k) from θ_0, with the
    interim λ-return bootstrapping from the online weights θ_j = θ^j_j.  Returns θ_0..θ_T."""
    T = len(r)
    thetas = [theta0.copy()]
    for h in range(1, T + 1):
        th = theta0.copy()
        for k in range(h):
            G = 0.0
            for n in range(1, h - k + 1):
                Gn = sum(gamma**i * r[k + i] for i in range(n)) + gamma**n * thetas[k + n - 1] @ phi[k + n]
                G += ((1 - lam) * lam ** (n - 1) if n < h - k else lam ** (h - k - 1)) * Gn
            th = th + P[k] * phi[k] * (G - th @ phi[k])
        thetas.append(th)
    return np.array(thetas)


def run_linear(op, phi, r, gamma, theta0, corr="pre", rho=None):
    """Linear TD through the operator.  ``corr``: "pre" = f_old is the bootstrap value
    computed before the previous update (correct); "post" = recomputed after it (wrong);
    None = no correction argument."""
    w = {"w": jnp.asarray(theta0, F64)}
    st, out, infos, f_old = op.init(w), [np.asarray(w["w"])], [], None
    for t in range(len(r)):
        x, x2 = jnp.asarray(phi[t], F64), jnp.asarray(phi[t + 1], F64)
        f, boot = w["w"] @ x, w["w"] @ x2
        kw = {}
        if corr is not None:
            kw["corr"] = jnp.zeros((), F64) if f_old is None else f - f_old
        if rho is not None:
            kw["rho"] = rho[t]
        w, st, info = op.update(st, w, {"w": x}, r[t] + gamma * boot - f, **kw)
        f_old = boot if corr == "pre" else w["w"] @ x2
        out.append(np.asarray(w["w"]))
        infos.append({k: float(v) for k, v in info.items()})
    return np.array(out), infos


def _stream(seed, T=40, d=6, kind="random"):
    rng = np.random.default_rng(seed)
    if kind == "random":      # i.i.d. signed features, some entries tiny (exercises the floor)
        phi = rng.normal(size=(T + 1, d)) * rng.choice([1e-4, 0.3, 1.0, 3.0], size=(T + 1, d))
    else:                     # smooth, non-negative: consecutive gradients are similar
        phi = np.abs(np.cumsum(rng.normal(size=(T + 1, d)) * 0.15, axis=0) + 1.0)
    return phi, rng.normal(size=T), rng.normal(size=d)


GAMMA, LAM = 0.95, 0.9
INNERS = {
    "bmax-hard": ("bmax", {"kind": "bmax_nlms", "beta": 0.9, "eta_n": 0.5, "guard": "hard", "floor": 0.3}),
    "bmax-smooth": ("bmax", {"kind": "bmax_nlms", "beta": 0.9, "eta_n": 0.5, "guard": "smooth", "floor": 0.3}),
    "rms-hard": ("rms", {"kind": "rms_nlms", "beta": 0.9, "eta_n": 0.5, "guard": "hard"}),
}


def _ref_P(phi, lr, name):
    kind, spec = INNERS[name]
    kw = {"floor": spec["floor"]} if kind == "bmax" else {}
    return ref_step_sizes(phi[:-1], lr, kind, spec["beta"], spec["eta_n"], spec["guard"], **kw)


@pytest.mark.parametrize("name", sorted(INNERS))
@pytest.mark.parametrize("lr", [0.05, 0.3, 3.0])
def test_dutch_trace_with_dv_is_the_online_lambda_return_algorithm(name, lr):
    """Linear features, time-varying predictable diagonal step including the guard: the
    backward view equals the brute-force forward view.  General signed features, so the
    k clip is switched off (it would bind; see the next test for the clipped operator)."""
    phi, r, theta0 = _stream(0)
    ref = online_lambda_return(phi, r, _ref_P(phi, lr, name), GAMMA, LAM, theta0)
    op = make_operator(gamma=GAMMA, lamda=LAM, lr=lr, inner=INNERS[name][1], trace="dutch", k_clip=False)
    got, infos = run_linear(op, phi, r, GAMMA, theta0)
    scale = max(1.0, np.abs(ref).max())
    assert np.abs(got - ref).max() / scale < 1e-10
    if lr == 0.3:   # the guard is active on some steps and inactive on others, so P really varies with it
        binds = [i["guard_bind"] for i in infos]
        assert 0 < sum(binds) < len(binds)

    # teeth 1: the accumulating trace with the very same P is not the online λ-return algorithm
    acc = make_operator(gamma=GAMMA, lamda=LAM, lr=lr, inner=INNERS[name][1], trace="accumulating")
    got_acc, _ = run_linear(acc, phi, r, GAMMA, theta0, corr=None)
    assert np.abs(got_acc - ref).max() / scale > 1e-3
    # teeth 2: f_old must be the bootstrap value from BEFORE the previous update
    got_post, _ = run_linear(op, phi, r, GAMMA, theta0, corr="post")
    assert np.abs(got_post - ref).max() / scale > 1e-3
    # teeth 3: the dutch trace without the dV term is not it either
    got_nodv, _ = run_linear(op, phi, r, GAMMA, theta0, corr=None)
    assert np.abs(got_nodv - ref).max() / scale > 1e-3


@pytest.mark.parametrize("name", sorted(INNERS))
def test_exactness_survives_the_k_clip_when_it_does_not_bind(name):
    """The operator as shipped (k clipped to [0, 1/γλ]) on smooth non-negative features,
    where k stays inside the interval: still exact."""
    lr = 0.3
    phi, r, theta0 = _stream(1, kind="smooth")
    ref = online_lambda_return(phi, r, _ref_P(phi, lr, name), GAMMA, LAM, theta0)
    op = make_operator(gamma=GAMMA, lamda=LAM, lr=lr, inner=INNERS[name][1], trace="dutch")
    got, infos = run_linear(op, phi, r, GAMMA, theta0)
    assert sum(i["k_lo"] + i["k_hi"] for i in infos) == 0
    assert np.abs(got - ref).max() / max(1.0, np.abs(ref).max()) < 1e-10


def test_k_clip_binds_on_decorrelated_features_and_breaks_exactness():
    """Documents the limit of the linear argument: with i.i.d. signed features k = <z, g>
    is negative on a large share of steps, the clip binds, and the update is no longer
    the online λ-return algorithm."""
    lr, name = 0.3, "bmax-hard"
    phi, r, theta0 = _stream(0)
    ref = online_lambda_return(phi, r, _ref_P(phi, lr, name), GAMMA, LAM, theta0)
    op = make_operator(gamma=GAMMA, lamda=LAM, lr=lr, inner=INNERS[name][1], trace="dutch")
    got, infos = run_linear(op, phi, r, GAMMA, theta0)
    assert np.mean([i["k_lo"] for i in infos]) > 0.1
    assert np.abs(got - ref).max() > 1e-6


# ---------------------------------------------------------------- bounds and reductions


def _adversarial(seed, pattern, T=300):
    rng = np.random.default_rng(seed)
    shapes = {"a": (4, 5), "b": (7,)}
    base = {k: rng.normal(size=s) for k, s in shapes.items()}
    for t in range(T):
        if pattern == "repeat":            # the same gradient every step: maximal accumulation
            g = base
        elif pattern == "scale_jumps":     # magnitudes jump by up to 12 orders
            g = {k: v * 10.0 ** rng.integers(-6, 7) for k, v in base.items()}
        elif pattern == "silence_spike":   # weights silent for a long time, then a large gradient
            on = (t % 50) == 49
            g = {k: v * (1e3 if on else 0.0) + (rng.normal(size=v.shape) * 1e-9 if not on else 0.0) for k, v in base.items()}
        elif pattern == "worst":           # one layer always +1; the other large with alternating sign, so
            g = {"a": np.ones((4, 5)), "b": np.full((7,), 1e3 * (-1.0) ** t)}   # k < 0 is clipped to 0 and "a" accumulates
        else:                              # random signs and scales, per weight
            g = {k: rng.normal(size=s) * 10.0 ** rng.uniform(-4, 4, size=s) for k, s in shapes.items()}
        delta = rng.normal() * 10.0 ** rng.uniform(-3, 3)
        cuts = pattern != "worst"          # occasional trace cuts (ρ = 0) and resets
        yield ({k: jnp.asarray(v, F64) for k, v in g.items()}, delta, rng.normal() * 10.0 ** rng.uniform(-3, 3),
               0.0 if cuts and rng.random() < 0.05 else 1.0, bool(cuts and rng.random() < 0.02))


@pytest.mark.parametrize("guard", ["hard", "smooth"])
@pytest.mark.parametrize("pattern", ["repeat", "scale_jumps", "silence_spike", "random", "worst"])
def test_per_weight_trace_bound(pattern, guard):
    """|lr·z_i| <= lr/(1-γλ) and |Δθ_i| <= lr·((|δ|+|dv|)/(1-γλ) + |dv|) whatever the
    gradients are.  (The trace is stored without lr, so the bound on state.z is 1/(1-γλ).)"""
    gamma, lam = 0.99, 0.95
    lr = 1e-4 if pattern == "worst" else 0.7   # "worst": n = lr·(20 + 7e3) < eta_n, the guard stays off
    gl = gamma * lam
    op = from_preset("tobit", gamma=gamma, lamda=lam, lr=lr, inner={"eta_n": 1.0, "guard": guard, "beta": 0.99})
    params = {"a": jnp.zeros((4, 5), F64), "b": jnp.zeros((7,), F64)}
    st, worst, worst_step = op.init(params), 0.0, 0.0
    for g, delta, dv, rho, reset in _adversarial(3, pattern):
        new, st2, info = op.update(st, params, g, delta, reset, rho, corr=dv)
        z = st2.z if not reset else None
        if z is not None:
            worst = max(worst, max(float(jnp.abs(x).max()) for x in leaves(z)))
        dv_eff = 0.0 if rho == 0.0 else abs(dv)
        step_bound = lr * ((abs(delta) + dv_eff) / (1 - gl) + dv_eff)
        worst_step = max(worst_step, max(float(jnp.abs(a - b).max()) for a, b in zip(leaves(new), leaves(params))) / step_bound)
        params, st = new, st2
    assert worst <= (1.0 / (1 - gl)) * (1 + 1e-9)
    assert worst_step <= 1 + 1e-9
    if pattern == "worst" and guard == "hard":   # the bound is attained, so it is not vacuous
        assert worst > 0.99 / (1 - gl)


def test_repeated_gradient_limit_of_the_dutch_trace():
    """The same gradient forever: <z, g> → n/(1 - γλ(1-n)) <= 1 (dutch) instead of
    n/(1 - γλ) (accumulating), with n = lr·<g, P g> <= eta_n."""
    gamma, lam, lr = 0.99, 0.8, 0.05
    gl = gamma * lam
    g = {"w": jnp.asarray([1.0, -2.0, 0.5, 3.0], F64)}
    params = {"w": jnp.zeros(4, F64)}
    res = {}
    for trace in ("dutch", "accumulating"):
        op = from_preset("tobit", gamma=gamma, lamda=lam, lr=lr, trace=trace)
        st = op.init(params)
        for _ in range(400):
            _, st, info = op.update(st, params, g, 0.0)
        res[trace] = (lr * float(st.z["w"] @ g["w"]), info["guard_n"])
    n = float(res["dutch"][1])
    n_eff = min(n, 0.5)          # M = |g|, so n = lr·Σ|g| = 0.325 < eta_n
    assert np.isclose(n, 0.325, rtol=1e-6)
    assert np.isclose(res["dutch"][0], n_eff / (1 - gl * (1 - n_eff)), rtol=1e-6)
    assert np.isclose(res["accumulating"][0], n_eff / (1 - gl), rtol=1e-6)
    assert res["dutch"][0] <= 1.0 < res["accumulating"][0] * 5


def test_rho_zero_is_exactly_one_step_td():
    """ρ = 0 on every step: z = P ⊙ g, the dV terms vanish, and the result is one-step TD
    with the same inner step, bit for bit, whatever correction is passed."""
    rng = np.random.default_rng(5)
    params = {"a": jnp.asarray(rng.normal(size=(3, 4)), F64), "b": jnp.asarray(rng.normal(size=5), F64)}
    to = from_preset("tobit", gamma=0.99, lamda=0.9, lr=0.2)
    td = from_preset("tobit", gamma=0.99, lamda=0.0, lr=0.2, trace="accumulating")
    p1, s1, p2, s2 = params, to.init(params), params, td.init(params)
    for _ in range(30):
        g = {k: jnp.asarray(rng.normal(size=v.shape) * rng.uniform(0.1, 3.0), F64) for k, v in params.items()}
        d = rng.normal() * 3
        p1, s1, _ = to.update(s1, p1, g, d, rho=0.0, corr=rng.normal() * 10)
        p2, s2, _ = td.update(s2, p2, g, d)
        for k in params:
            np.testing.assert_array_equal(np.asarray(p1[k]), np.asarray(p2[k]))


def _f32_sequence(seed, steps=40):
    rng = np.random.default_rng(seed)
    params = {"a": jnp.asarray(rng.normal(size=(3, 4)), jnp.float32), "b": jnp.asarray(rng.normal(size=(5,)), jnp.float32)}
    seq = []
    for _ in range(steps):
        g = {k: jnp.asarray(rng.normal(size=v.shape) * rng.uniform(0.1, 3.0), jnp.float32) for k, v in params.items()}
        seq.append((g, jnp.asarray(rng.normal() * rng.choice([0.1, 1.0, 30.0]), jnp.float32), bool(rng.random() < 0.15),
                    float(rng.random() > 0.2)))
    return params, seq


def _run(op, params, seq, extra=None):
    st, out = op.init(params), []
    for g, d, reset, rho in seq:
        params, st, info = op.update(st, params, g, d, reset, rho, extra)
        out.append(params)
    return out, info


def test_new_options_off_reproduce_the_fsd_preset_exactly():
    """(a) Spelling out the defaults (trace accumulating) gives the fsd preset bit for bit
    with the same info keys.  (b) rms_nlms with a guard that never binds and the
    accumulating trace is FSD bit for bit, including the ``extra`` direction, so the
    RMS/accumulating cell of the 2x2 differs from FSD by the guard alone."""
    params, seq = _f32_sequence(7)
    e = {k: jnp.ones_like(v) for k, v in params.items()}
    ref, ref_info = _run(from_preset("fsd", gamma=0.99, lamda=0.8, lr=1e-4), params, seq, e)
    assert set(ref_info) == {"step_size", "trace_l1"}
    off, off_info = _run(make_operator(gamma=0.99, lamda=0.8, lr=1e-4, inner={"kind": "rms", "beta": 0.999, "eps": 1e-8},
                                       trace="accumulating", k_clip=True, corr_cap="error"), params, seq, e)
    cell, cell_info = _run(from_preset("tobit_rms", gamma=0.99, lamda=0.8, lr=1e-4, trace="accumulating", inner={"eta_n": 1.0}),
                           params, seq, e)
    assert set(off_info) == set(ref_info) and float(cell_info["guard_bind"]) == 0.0
    for a, b, c in zip(ref, off, cell):
        for k in a:
            np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))
            np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(c[k]))


def test_corr_is_capped_at_the_error_bound_and_stays_out_of_the_statistics():
    params = {"w": jnp.zeros(3, F64)}
    g = {"w": jnp.asarray([1.0, 2.0, -1.0], F64)}
    for cap_kind, err, cap in [("error", [{"kind": "clip", "c": 0.5}], 0.5), ("delta", [{"kind": "clip", "c": 0.5}], 0.2),
                               ("none", [{"kind": "clip", "c": 0.5}], np.inf), ("error", [], np.inf)]:
        op = from_preset("tobit", gamma=0.9, lamda=0.9, lr=0.1, error=err, corr_cap=cap_kind)
        _, st, _ = op.update(op.init(params), params, g, 0.2)
        p_big, _, info = op.update(st, params, g, 0.2, corr=7.0)
        p_cap, _, _ = op.update(st, params, g, 0.2, corr=min(7.0, cap))
        np.testing.assert_allclose(np.asarray(p_big["w"]), np.asarray(p_cap["w"]), rtol=1e-12)
        assert float(info["dv_bind"]) == float(cap < 7.0) and np.isclose(float(info["abs_dv"]), 7.0)
    # adaptive_clip: its running RMS sees δ only, whatever dV is
    op = from_preset("tobit", gamma=0.9, lamda=0.9, lr=0.1, error=[{"kind": "adaptive_clip", "c": 2.0, "beta": 0.9}])
    st = op.init(params)
    _, st_a, info = op.update(st, params, g, 3.0, corr=1e6)
    _, st_b, _ = op.update(st, params, g, 3.0, corr=0.0)
    assert float(st_a.error[0]) == float(st_b.error[0]) and float(info["dv_bind"]) == 1.0   # cap = 2·RMS(δ) = 6


def test_invalid_combinations_are_rejected():
    for kw in [{"outer": "rms_grad"}, {"glob": "obgd"}, {"momentum": 0.9}, {"error": [{"kind": "normalize"}]}]:
        with pytest.raises(ValueError):
            make_operator(trace="dutch", **kw)
    with pytest.raises(ValueError):
        make_operator(trace="replacing")
    with pytest.raises(ValueError):
        make_operator(trace="dutch", inner={"kind": "bmax_nlms", "guard": "soft"})
    with pytest.raises(ValueError):   # YAML reads a bare ``off`` as False; the switch is spelled "none"
        make_operator(inner={"kind": "bmax_nlms", "guard": False})
    op = make_operator()
    w = {"w": jnp.zeros(2)}
    with pytest.raises(ValueError):
        op.update(op.init(w), w, w, 1.0, corr=0.5)
    spec = EnvSpec((4,), "discrete", n_actions=2, time_limit=100)
    with pytest.raises(ValueError):
        make_agent("stream_q", dict(total_steps=100, optimizer="tobit", popart_beta=1e-3, reward_scaling=None, hidden=[8]), spec)
    assert PRESETS["tobit"]["trace"] == "dutch" and PRESETS["tobit"]["inner"]["kind"] == "bmax_nlms"


# ---------------------------------------------------------------- BMG (the redesign)


def test_bmg_preset_is_tobit_with_an_accumulating_trace_at_ten_times_the_step():
    """The redesign adds no mechanism: ``bmg`` is ``tobit`` with trace=accumulating, and
    its only other difference is the default lr (1e-3 against 1e-4).  The screened
    presets and FSD's are unchanged."""
    assert PRESETS["bmg"] == {"lr": 1e-3, "inner": {"kind": "bmax_nlms", "beta": 0.9999, "eta_n": 0.5, "guard": "hard"}}
    assert PRESETS["tobit"] == {"lr": 1e-4, "inner": dict(PRESETS["bmg"]["inner"]), "trace": "dutch"}
    assert PRESETS["fsd"] == {"lr": 1e-4, "inner": {"kind": "rms", "beta": 0.999, "eps": 1e-8}}
    assert from_preset("bmg").trace == "accumulating"
    params, seq = _f32_sequence(11)
    e = {k: jnp.ones_like(v) for k, v in params.items()}
    for lr in (1e-3, 0.3):   # 0.3: the guard binds
        a, ia = _run(from_preset("bmg", gamma=0.99, lamda=0.8, lr=lr), params, seq, e)
        b, ib = _run(from_preset("tobit", gamma=0.99, lamda=0.8, lr=lr, trace="accumulating"), params, seq, e)
        assert set(ia) == set(ib) == {"step_size", "trace_l1", "guard_bind", "guard_n"}
        for x, y in zip(a, b):
            for k in x:
                np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]))
    default, _ = _run(from_preset("bmg", gamma=0.99, lamda=0.8), params, seq, e)
    for x, y in zip(default, _run(from_preset("bmg", gamma=0.99, lamda=0.8, lr=1e-3), params, seq, e)[0]):
        for k in x:
            np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]))


@pytest.mark.parametrize("guard", ["hard", "smooth", "none"])
def test_bmg_step_is_bounded_per_weight_and_the_guard_bounds_the_one_step_move(guard):
    """With ρ = 0 the trace is P ⊙ g, so one update shows the inner stage directly:
    |P g| <= 1 for every weight (the max statistic contains the current |g|), and the
    first-order move of the prediction, lr·<g, P g>, is <= eta_n with the hard guard and
    < eta_n with the smooth one.  ``guard: none`` leaves P̄ alone (the move is the logged
    n, which exceeds eta_n here) and logs the same diagnostics."""
    rng = np.random.default_rng(5)
    params = {"a": jnp.zeros((6, 7), F64), "b": jnp.zeros((9,), F64)}
    lr, eta = 0.05, 0.5
    op = from_preset("bmg", gamma=0.99, lamda=0.8, lr=lr, inner={"guard": guard, "eta_n": eta})
    st, bound, free = op.init(params), 0, 0
    for t in range(60):
        scale = [1e-3, 1.0, 50.0][t % 3]   # mixes steps where n is far below and far above eta_n
        g = {k: jnp.asarray(rng.normal(size=v.shape) * scale * (rng.random(v.shape) < 0.5), F64) for k, v in params.items()}
        new, st, info = op.update(st, params, g, 1.0, rho=0.0)
        pg = {k: np.asarray(new[k] - params[k]) / lr for k in params}   # = P ⊙ g since δ = 1, z = P ⊙ g
        assert all(np.abs(v).max() <= 1.0 + 1e-12 for v in pg.values())
        move = lr * sum(float(np.sum(np.asarray(g[k]) * pg[k])) for k in params)
        n = float(info["guard_n"])
        assert float(info["guard_bind"]) == float(n > eta)
        if guard == "hard":
            np.testing.assert_allclose(move, min(n, eta), rtol=1e-6)
        elif guard == "smooth":
            np.testing.assert_allclose(move, n / (1.0 + n / eta), rtol=1e-6)
            assert move < eta
        else:
            np.testing.assert_allclose(move, n, rtol=1e-6)
        bound += n > eta
        free += n < eta
    assert bound >= 10 and free >= 10   # both regimes were exercised


def test_bmg_saturated_guard_step_does_not_depend_on_lr():
    """Once n > eta_n on every step, lr·P = eta_n·P̄/<g, P̄ g>: the parameter path is the
    same for any larger lr.  This is the mechanism behind the claimed flat response at
    large step sizes (the claim itself is unvalidated)."""
    params, seq = _f32_sequence(3)
    params = {k: v.astype(F64) for k, v in params.items()}
    seq = [({k: v.astype(F64) for k, v in g.items()}, float(d), r, rho) for g, d, r, rho in seq]
    a, ia = _run(from_preset("bmg", gamma=0.99, lamda=0.8, lr=10.0), params, seq)
    b, ib = _run(from_preset("bmg", gamma=0.99, lamda=0.8, lr=1000.0), params, seq)
    assert float(ia["guard_bind"]) == 1.0 and float(ib["guard_bind"]) == 1.0
    for x, y in zip(a, b):
        for k in x:
            np.testing.assert_allclose(np.asarray(x[k]), np.asarray(y[k]), rtol=1e-9, atol=1e-12)


def test_bmg_agents_carry_no_true_online_state_and_the_configs_differ_only_as_documented():
    """q_lambda_bmg / ac_lambda_bmg are the FSD configs with optimizer bmg at lr 1e-3 (and
    the tobit configs with that optimizer line), so the matched control is one override:
    agent.optimizer_kwargs.lr on the FSD preset."""
    from usrl.config import load_preset

    spec = EnvSpec((4,), "discrete", n_actions=2, time_limit=100)
    for kind, agent in (("q", "stream_q"), ("ac", "stream_ac")):
        bmg, fsd, old = (load_preset(f"{kind}_lambda_{m}") for m in ("bmg", "fsd", "tobit"))
        assert bmg["common"]["optimizer"] == "bmg" and bmg["common"]["optimizer_kwargs"] == {"lr": 1e-3}
        assert fsd["common"]["optimizer"] == "fsd" and fsd["common"]["optimizer_kwargs"]["lr"] == 1e-4
        assert old["common"]["optimizer"] == "tobit" and old["common"]["optimizer_kwargs"] == {"lr": 1e-4}   # as screened
        strip = lambda c: {k: v for k, v in c.items() if k not in ("optimizer", "optimizer_kwargs")}
        assert strip(bmg["common"]) == strip(fsd["common"]) == strip(old["common"])
        assert bmg["suites"] == old["suites"]
        for suite in fsd["suites"]:   # every suite FSD defines has the same settings
            assert bmg["suites"][suite] == fsd["suites"][suite], suite
        ag = make_agent(agent, dict(total_steps=100, hidden=[8], optimizer="bmg"), spec)
        st = ag.init(jax.random.PRNGKey(0))
        assert not ag.true_online and not any(k.endswith("_fold") for k in st)
        assert all(op.trace == "accumulating" for op in ag.ops.values())


def test_fsd_guard_is_fsd_plus_the_guard_and_nothing_else():
    """``fsd_guard`` keeps every FSD constant including lr.  (a) It is ``tobit_rms`` with an
    accumulating trace.  (b) At a step where the guard does not bind it is FSD bit for bit;
    (c) where it binds, the update is FSD's scaled by eta_n/n on that step.  (d) The method
    configs are the FSD configs with the optimizer name changed."""
    from usrl.config import load_preset

    assert PRESETS["fsd_guard"]["lr"] == PRESETS["fsd"]["lr"] and "trace" not in PRESETS["fsd_guard"]
    assert {k: v for k, v in PRESETS["fsd_guard"]["inner"].items() if k in PRESETS["fsd"]["inner"]} == \
        {**PRESETS["fsd"]["inner"], "kind": "rms_nlms"}
    params, seq = _f32_sequence(7)
    e = {k: jnp.ones_like(v) for k, v in params.items()}
    for lr in (1e-4, 0.3):
        a, _ = _run(from_preset("fsd_guard", gamma=0.99, lamda=0.8, lr=lr), params, seq, e)
        b, _ = _run(from_preset("tobit_rms", gamma=0.99, lamda=0.8, lr=lr, trace="accumulating"), params, seq, e)
        for x, y in zip(a, b):
            for k in x:
                np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]))
    # (b), (c): single steps from a shared optimizer state, ρ = 0 so the trace is P ⊙ g
    p64 = {k: v.astype(F64) for k, v in params.items()}
    seen = {True: 0, False: 0}
    for lr in (1e-4, 0.3):
        fsd, grd = from_preset("fsd", gamma=0.99, lamda=0.8, lr=lr), from_preset("fsd_guard", gamma=0.99, lamda=0.8, lr=lr)
        sf, sg = fsd.init(p64), grd.init(p64)
        for g, d, _, _ in seq:
            g = {k: v.astype(F64) for k, v in g.items()}
            pf, sf, _ = fsd.update(sf, p64, g, float(d), rho=0.0)
            pg, sg, info = grd.update(sg, p64, g, float(d), rho=0.0)
            n, bind = float(info["guard_n"]), bool(info["guard_bind"])
            seen[bind] += 1
            for k in p64:
                if bind:
                    np.testing.assert_allclose(np.asarray(pg[k] - p64[k]), np.asarray(pf[k] - p64[k]) * 0.5 / n, rtol=1e-6, atol=1e-14)   # n is logged in float32
                else:
                    np.testing.assert_array_equal(np.asarray(pg[k]), np.asarray(pf[k]))
    assert seen[True] >= 10 and seen[False] >= 10
    for kind in ("q", "ac"):
        grd, fsd = load_preset(f"{kind}_lambda_fsd_guard"), load_preset(f"{kind}_lambda_fsd")
        assert grd["common"]["optimizer"] == "fsd_guard"
        assert {**grd["common"], "optimizer": "fsd"} == fsd["common"] and grd["suites"] == fsd["suites"]


# ---------------------------------------------------------------- agents


def _info(info, key):
    return float(info[key])


def test_ac_f_old_is_the_pre_update_bootstrap_and_dv_is_zeroed_at_episode_boundaries():
    spec = EnvSpec((5,), "discrete", n_actions=3, time_limit=100)
    ag = make_agent("stream_ac", dict(total_steps=100, optimizer="tobit", optimizer_kwargs={"lr": 3e-2}, entropy="ema",
                                      hidden=[16, 16], x64=True), spec)
    assert ag.true_online
    rng = np.random.default_rng(0)
    obs = [jnp.asarray(rng.normal(size=5), F64) for _ in range(8)]
    st = ag.init(jax.random.PRNGKey(0))
    assert not bool(st["v_fold_ok"])
    f, t = jnp.asarray(False), jnp.asarray(True)

    # step 0 (episode start): no correction; the cache holds v(s1) under the PRE-update parameters
    pre = st["v"]
    st, _, info = ag.update(st, obs[0], 1, 0.3, obs[1], f, f, jax.random.PRNGKey(1))
    assert _info(info, "v_abs_dv") == 0.0
    v_pre, v_post = float(ag.v(pre, obs[1])), float(ag.v(st["v"], obs[1]))
    assert float(st["v_fold"]) == v_pre and abs(v_post - v_pre) > 1e-8 and bool(st["v_fold_ok"])

    # step 1: dV = v_θ1(s1) - v_θ0(s1), the realised move of the value just bootstrapped from
    pre = st["v"]
    st, _, info = ag.update(st, obs[1], 0, -0.2, obs[2], f, f, jax.random.PRNGKey(2))
    np.testing.assert_allclose(_info(info, "v_abs_dv"), abs(v_post - v_pre), rtol=1e-5)
    assert float(st["v_fold"]) == float(ag.v(pre, obs[2]))

    # terminal step: the correction is still used on it, but the cache is invalidated ...
    st, _, info = ag.update(st, obs[2], 2, 1.0, obs[3], t, f, jax.random.PRNGKey(3))
    assert _info(info, "v_abs_dv") > 0.0 and not bool(st["v_fold_ok"])
    assert all(float(jnp.abs(x).sum()) == 0.0 for x in leaves(st["v_opt"].z))
    # ... so the first step of the next episode has dV = 0 (same for a truncation)
    st, _, info = ag.update(st, obs[4], 1, 0.1, obs[5], f, t, jax.random.PRNGKey(4))
    assert _info(info, "v_abs_dv") == 0.0 and not bool(st["v_fold_ok"])
    st, _, info = ag.update(st, obs[6], 1, 0.1, obs[7], f, f, jax.random.PRNGKey(5))
    assert _info(info, "v_abs_dv") == 0.0 and bool(st["v_fold_ok"])
    # the actor has the dutch trace and the guard but no correction
    assert "pi_k" in info and "pi_guard_bind" in info and "pi_abs_dv" not in info


@pytest.mark.parametrize("trace_cut", ["before", "after"])
@pytest.mark.parametrize("backup,act_first", [("max", False), ("max", True), ("sampled", True)])
def test_q_f_old_is_q_old_at_the_action_taken_and_dv_is_zeroed_after_cuts(trace_cut, backup, act_first):
    spec = EnvSpec((4,), "discrete", n_actions=3, time_limit=100)
    ag = make_agent("stream_q", dict(total_steps=1000, optimizer="tobit", optimizer_kwargs={"lr": 3e-2}, hidden=[16, 16], x64=True,
                                     act_first=act_first, backup=backup, trace_cut=trace_cut, epsilon_start=0.5, epsilon_end=0.5),
                    spec)
    rng = np.random.default_rng(1)
    st = ag.init(jax.random.PRNGKey(0))
    s = jnp.asarray(rng.normal(size=4), F64)
    st, a = ag.act(st, s, jax.random.PRNGKey(100))
    seen = {"corrected": 0, "cut": 0, "start": 0}
    ok_prev, fold_prev = False, None
    for i in range(60):
        s2 = jnp.asarray(rng.normal(size=4), F64)
        done = i % 13 == 12
        pre, cut_taken = st["q"], bool(st["last_nongreedy"])
        f_now = float(ag.q(pre, s)[a])
        st, a2, info = ag.update(st, s, a, float(rng.normal()), s2, jnp.asarray(done), jnp.asarray(False), jax.random.PRNGKey(i))
        # the cache is q(s′, ·) under the parameters BEFORE this update, for every action
        np.testing.assert_array_equal(np.asarray(st["q_fold"]), np.asarray(ag.q(pre, s2)))
        # Watkins's rule looks at the action just taken, or at a′ (chosen inside update) when acting first
        cut = bool(st["last_nongreedy"]) if ag.act_first else cut_taken
        cut_before = trace_cut == "before" and cut
        if ok_prev and not cut_before:
            # f_old is the cached vector at the action actually taken, not the backup scalar
            np.testing.assert_allclose(_info(info, "q_abs_dv"), abs(f_now - float(fold_prev[a])), rtol=1e-5, atol=1e-12)
            seen["corrected"] += 1
        else:
            assert _info(info, "q_abs_dv") == 0.0
            seen["cut" if ok_prev else "start"] += 1
        reset = done or (trace_cut == "after" and cut)
        assert bool(st["q_fold_ok"]) == (not reset)
        ok_prev, fold_prev = not reset, st["q_fold"]
        if done:
            s = jnp.asarray(rng.normal(size=4), F64)
            st, a = ag.act(st, s, jax.random.PRNGKey(1000 + i))
        else:
            s, a = s2, a2
    assert seen["corrected"] > 5 and seen["start"] > 2 and (trace_cut == "after" or seen["cut"] > 2)


def test_dv_correction_can_be_switched_off_and_fsd_agents_are_untouched():
    spec = EnvSpec((4,), "discrete", n_actions=2, time_limit=100)
    base = dict(total_steps=100, hidden=[8])
    off = make_agent("stream_q", dict(base, optimizer="tobit", dv_correction=False), spec)
    acc = make_agent("stream_q", dict(base, optimizer="tobit", optimizer_kwargs={"trace": "accumulating"}), spec)
    fsd = make_agent("stream_q", dict(base, optimizer="fsd"), spec)
    for ag in (off, acc, fsd):
        assert not ag.true_online and "q_fold" not in ag.init(jax.random.PRNGKey(0))
    assert not make_agent("stream_qrc", dict(base, optimizer="tobit"), spec).true_online   # its critic bypasses the operator


# ---------------------------------------------------------------- a short run


@pytest.mark.parametrize("method,overrides", [
    ("q_lambda_tobit", []),
    ("q_lambda_tobit", ["agent.optimizer=tobit_rms", "agent.optimizer_kwargs.trace=accumulating"]),
    ("q_lambda_tobit", ["agent.optimizer_kwargs.inner.guard=smooth", "agent.optimizer_kwargs.lr=1.0e-2",
                        "agent.optimizer_kwargs.error=[{kind: adaptive_clip}]"]),
    ("ac_lambda_tobit", []),
    ("q_lambda_bmg", []),
    ("q_lambda_bmg", ["agent.optimizer_kwargs.inner.guard=none", "agent.optimizer_kwargs.lr=3.0e-3"]),
    ("ac_lambda_bmg", []),
    ("q_lambda_fsd_guard", ["agent.optimizer_kwargs.lr=1.0e-3"]),
    ("ac_lambda_fsd_guard", []),
], ids=["q", "q-rms-accumulating", "q-smooth-clip-100x", "ac", "q-bmg", "q-bmg-noguard", "ac-bmg", "q-fsd-guard-10x",
        "ac-fsd-guard"])
def test_short_run_stays_finite_and_logs_the_diagnostics(method, overrides, tmp_path):
    """A few thousand CartPole steps on the CPU: completes, no non-finite state, and the
    bind-rate diagnostics reach diagnostics.csv.  Not a performance claim."""
    import pandas as pd

    from usrl.runner import run

    out = run(method, "JAX/CartPole-v1", [0, 1], suite="classic", total_steps=3000, out_dir=str(tmp_path), overrides=overrides,
              log_interval=1000, verbose=False, device="cpu")
    status = json.loads((out / "status.json").read_text())
    assert status["finished"] and status["step"] == 3000 and status["diverged"] == {}
    diag = pd.read_csv(out / "diagnostics.csv")
    critic = "q" if method.startswith("q") else "v"
    cols = [f"{critic}_guard_bind", f"{critic}_guard_n"]
    if "bmg" in method or "fsd_guard" in method:
        assert not any(c.endswith(("_k", "_k_lo", "_abs_dv", "_dv_ratio")) for c in diag.columns)
        cols += [f"{critic}_trace_l1"] + (["pi_guard_bind", "pi_trace_l1"] if critic == "v" else [])
    elif "agent.optimizer_kwargs.trace=accumulating" not in overrides:
        cols += [f"{critic}_{k}" for k in ("k", "k_lo", "k_hi", "abs_dv", "dv_bind", "dv_ratio", "dv_gt_1pct")]
    assert set(cols) <= set(diag.columns)
    assert np.isfinite(diag[cols + ["abs_td", "value"]].to_numpy()).all()
    for c in [c for c in cols if c.endswith(("_bind", "_lo", "_hi", "_1pct"))]:
        assert diag[c].between(0.0, 1.0).all()
