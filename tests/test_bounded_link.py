"""The "bounded-link critic" arms: (a) logistic TD(λ) (``value_link: logistic``),
(b) Stream Q(λ) with an untraced C51 auxiliary head, (c) budgeted shift-trace C51(λ).

Tests named ``test_report_*`` are honesty tests: they MEASURE a known weakness and print
the numbers (run with ``-rP`` or ``-s`` to see them).  They assert only that the
measurement ran, not that the method looks good.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl.agents import EnvSpec, make_agent
from usrl.agents.bounded_link import shift_direction
from usrl.agents.q import c51_project
from usrl.core import signals as S
from usrl.core.operator import make_operator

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


def _assert_trees_equal(x, y):
    for a, b in zip(leaves(x), leaves(y), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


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


@pytest.mark.parametrize("lamda", [0.8, 0.95])
def test_logistic_td_lambda_fixed_point_is_the_expected_target(lamda):
    """Tabular chain, reward Bernoulli(0.2) on every step (mean 0.2, median 0), λ > 0, constant
    step size: the values, averaged over the second half of the run, are E[return]."""
    n, p, episodes = 5, 0.2, 20000
    ag, st = _chain_agent("stream_q", n, value_link="logistic", v_min=-1.0, v_max=3.0, lamda=lamda, optimizer_kwargs={"lr": 0.5})

    np.testing.assert_allclose(_chain_values(ag, n, st["q"]), 1.0)   # starts at the midpoint of the support, far from the answer

    def episode(st, key):
        rewards = jax.random.bernoulli(key, p, (n,)).astype(jnp.float32)
        st, info = jax.lax.scan(lambda st, x: _chain_step(ag, n, st, *x), st, (jnp.arange(n), rewards))
        return st, (_chain_values(ag, n, st["q"]), info["abs_td"].max())

    _, (values, sig) = jax.jit(lambda st: jax.lax.scan(episode, st, jax.random.split(jax.random.PRNGKey(0), episodes)))(st)
    true = p * (1.0 - CHAIN_GAMMA ** (n - np.arange(n))) / (1.0 - CHAIN_GAMMA)
    mean = np.asarray(values[episodes // 2:].mean(0))
    print(f"logistic TD({lamda}) chain: mean value {np.round(mean, 4)}, E[return] {np.round(true, 4)}, max |signal| {float(sig.max()):.3f}")
    np.testing.assert_allclose(mean, true, atol=0.03)
    assert float(sig.max()) <= 1.0


# ============================================================ (c) shift-trace C51(λ)


def test_shift_direction_sums():
    rng = np.random.default_rng(0)
    for k, dz in [(2, 1.0), (3, 0.5), (51, 0.02), (200, 0.1)]:
        atoms = jnp.arange(k) * dz - 1.0
        for trial in range(20):
            m = rng.dirichlet(np.full(k, 0.3)) if trial else np.eye(k)[0]   # includes all mass on an end atom
            sm = np.asarray(shift_direction(jnp.asarray(m), dz), np.float64)
            assert abs(sm.sum()) < 1e-4 / dz * 1e-2 + 1e-5                         # no mass is created
            np.testing.assert_allclose(sm @ np.asarray(atoms, np.float64), 1.0 - (m[0] + m[-1]) / 2.0, atol=2e-4)  # unit mean shift
            assert np.abs(sm).sum() <= 2.0 / dz * (1 + 1e-5)                       # bounded cotangent


def _projection_shift_fd(p, positions, atoms, h):
    """Central finite difference, in a rigid shift ε, of the projection of mass ``p`` at ``positions`` + ε."""
    proj = lambda eps: _project_points(p, positions + eps, atoms)
    return (proj(h) - proj(-h)) / (2.0 * h)


def _project_points(p, positions, atoms):
    """Reference C51 projection of point masses (float64, independent of c51_project)."""
    k, dz = len(atoms), atoms[1] - atoms[0]
    b = (np.clip(positions, atoms[0], atoms[-1]) - atoms[0]) / dz
    lo = np.clip(np.floor(b).astype(int), 0, k - 1)
    hi = np.clip(lo + 1, 0, k - 1)
    out = np.zeros(k)
    np.add.at(out, lo, p * (1.0 - (b - lo)))
    np.add.at(out, hi, p * (b - lo))
    return out


def test_reference_projection_agrees_with_c51_project():
    atoms = np.linspace(-1.0, 2.0, 16)
    p = np.random.default_rng(1).dirichlet(np.ones(16))
    ours = _project_points(p, 0.37 + 0.9 * atoms, atoms)
    theirs = c51_project(jnp.asarray(p, jnp.float32), 0.37, 0.9, jnp.asarray(atoms, jnp.float32), -1.0, 2.0)
    np.testing.assert_allclose(ours, theirs, atol=1e-5)


def test_shift_direction_is_the_symmetric_derivative_of_the_projection_on_the_atoms():
    """Where it is defined: a distribution that sits ON the atoms, shifted rigidly by less
    than one spacing.  Includes mass on both end atoms (which cannot move outward)."""
    rng = np.random.default_rng(2)
    for k in (2, 5, 21):
        atoms = np.linspace(0.0, 1.0, k)
        dz = atoms[1] - atoms[0]
        for _ in range(10):
            m = rng.dirichlet(np.full(k, 0.5))
            for h in (0.5 * dz, 0.01 * dz):   # the projection is piecewise linear, so any h < dz gives the same value
                fd = _projection_shift_fd(m, atoms, atoms, h)
                np.testing.assert_allclose(shift_direction(jnp.asarray(m, jnp.float32), float(dz)), fd, atol=2e-4 / dz)


def test_report_shift_direction_off_the_atoms():
    """HONESTY: for a target between atoms (the generic case, r + γ·b is off the grid) the
    projection is differentiable and its derivative is NOT S m.  Only the mean response agrees."""
    atoms = np.linspace(0.0, 1.0, 11)
    dz = atoms[1] - atoms[0]
    rows = []
    for frac in (0.0, 0.1, 0.25, 0.5):
        pos = np.array([atoms[4] + frac * dz])
        m = _project_points(np.ones(1), pos, atoms)
        true = _projection_shift_fd(np.ones(1), pos, atoms, 1e-3 * dz) if frac else _projection_shift_fd(np.ones(1), pos, atoms, 0.5 * dz)
        sm = np.asarray(shift_direction(jnp.asarray(m, jnp.float32), float(dz)), np.float64)
        rows.append((frac, np.abs(sm - true).sum() * dz, sm @ atoms, true @ atoms))
        np.testing.assert_allclose(sm @ atoms, true @ atoms, atol=1e-4)   # both shift the mean at unit rate
    print("point mass at atom + frac*D: frac, ||S m - d Proj/d shift||_1 * D, mean response of S m, of the true derivative")
    for row in rows:
        print("  frac %.2f   l1 gap %.3f   %.3f   %.3f" % row)
    assert rows[0][1] < 1e-4 and rows[-1][1] > 0.5   # exact on the atoms, a different vector halfway between them


def test_past_only_operator_step():
    """The operator extension used by the shift trace: u = δ·ρ·γλ·z_old + extra; z ← κ·ρ·γλ·z_old + g."""
    rng = np.random.default_rng(0)
    gamma, lamda, lr = 0.9, 0.8, 0.1
    op = make_operator(gamma=gamma, lamda=lamda, lr=lr)
    p = {"w": jnp.asarray(rng.normal(size=5), jnp.float32)}
    st, z, ref = op.init(p), np.zeros(5), np.asarray(p["w"], np.float64)
    for _ in range(30):
        g, x = rng.normal(size=5), rng.normal(size=5)
        d, rho, kappa, reset = rng.normal(), float(rng.random() < 0.8), rng.uniform(0.2, 1.0), bool(rng.random() < 0.1)
        p, st, info = op.update(st, p, {"w": jnp.asarray(g, jnp.float32)}, d, reset, rho, {"w": jnp.asarray(x, jnp.float32)}, jnp.asarray(kappa, jnp.float32))
        ref = ref + lr * (d * rho * gamma * lamda * z + x)
        np.testing.assert_allclose(float(info["trace_l1"]), np.abs(rho * gamma * lamda * z).sum(), rtol=1e-4, atol=1e-6)
        z = (kappa * rho * gamma * lamda * z + g) * (0.0 if reset else 1.0)
        np.testing.assert_allclose(p["w"], ref, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(st.z["w"], z, rtol=1e-4, atol=1e-6)


C51 = dict(PLAIN, n_atoms=11, v_min=-1.0, v_max=1.0, gamma=0.9, act_first=False,
           optimizer="adam", optimizer_kwargs={"lr": 1e-2, "momentum": 0.9})


@pytest.mark.parametrize("off", [{"lamda": 0.0}, {"shift_clip": 0.0}])
@pytest.mark.parametrize("trace_cut", ["none", "before", "after"])
def test_shift_c51_without_trace_or_clip_is_stream_c51_exactly(off, trace_cut):
    stream = _stream(80, seed=1)
    cfg = dict(C51, trace_cut=trace_cut, epsilon_start=0.5, epsilon_end=0.5)
    ref, ref_infos = _run(make_agent("stream_c51", cfg, SPEC), stream)
    new, new_infos = _run(make_agent("shift_c51", {"lamda": 0.8, "shift_clip": 1.0, "shift_budget": 5.0, **cfg, **off}, SPEC), stream)
    _assert_trees_equal(ref["q"], new["q"])                                 # bit for bit
    np.testing.assert_array_equal([float(i["abs_td"]) for i in ref_infos], [float(i["abs_td"]) for i in new_infos])
    # and the trace does act once both are on
    on, _ = _run(make_agent("shift_c51", {"lamda": 0.8, "shift_clip": 1.0, "shift_budget": 5.0, **cfg}, SPEC), stream)
    assert max(float(jnp.abs(a - b).max()) for a, b in zip(leaves(ref["q"]), leaves(on["q"]))) > 1e-4


def test_shift_c51_terms_follow_the_stated_update():
    """One step from a nonzero trace, against the formulas written out by hand (SGD)."""
    lr, gl, c_s, big_b = 0.1, 0.9 * 0.8, 1.0, 3.0
    cfg = dict(C51, optimizer="sgd", optimizer_kwargs={"lr": lr}, lamda=0.8, shift_clip=c_s, shift_budget=big_b, trace_cut="none")
    ag = make_agent("shift_c51", cfg, SPEC)
    st, _ = _run(ag, _stream(5, seed=4, p_term=0.0))
    z_old, w = st["q_opt"].z, st["q"]
    assert sum(float(jnp.abs(x).sum()) for x in leaves(z_old)) > 0
    s, a, r, s2 = jnp.array([0.1, -0.3, 0.5, 0.2]), 2, 0.4, jnp.array([0.4, 0.1, -0.2, 0.3])
    dz = 2.0 / 10
    m = ag.target(w, r, s2, 1.0)
    logit = lambda p: ag.logits(p, s)[a]
    g_loss = jax.grad(lambda p: -jnp.sum(m * jax.nn.log_softmax(logit(p))))(w)
    e = jax.grad(lambda p: jnp.sum(shift_direction(m, dz) * logit(p)))(w)
    delta = (m - jax.nn.softmax(logit(w))) @ ag.atoms
    psi = jnp.clip(delta, -c_s * dz, c_s * dz)
    st2, _, info = ag.update(st, s, a, r, s2, False, False, jax.random.PRNGKey(0))
    for x, p, z, g in zip(leaves(st2["q"]), leaves(w), leaves(z_old), leaves(g_loss), strict=True):
        np.testing.assert_allclose(x, p + lr * (psi * gl * z - g), rtol=1e-4, atol=1e-6)
    for x, z, g in zip(leaves(st2["q_opt"].z), leaves(z_old), leaves(e), strict=True):
        np.testing.assert_allclose(x, gl * (1.0 - jnp.abs(psi) / (big_b * dz)) * z + g, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(float(info["mean_td"]), float(delta), rtol=1e-4, atol=1e-6)
    st3, _, _ = ag.update(st2, s, a, r, s2, True, False, jax.random.PRNGKey(0))      # reset at terminal
    assert all(float(jnp.abs(x).sum()) == 0.0 for x in leaves(st3["q_opt"].z))


def test_shift_c51_watkins_cut_drops_the_old_trace():
    cfg = dict(C51, optimizer="sgd", optimizer_kwargs={"lr": 0.1}, lamda=0.8, trace_cut="before")
    ag = make_agent("shift_c51", cfg, SPEC)
    st, _ = _run(ag, _stream(5, seed=4, p_term=0.0))
    s, a, r, s2 = jnp.array([0.1, -0.3, 0.5, 0.2]), 2, 0.4, jnp.array([0.4, 0.1, -0.2, 0.3])
    cut = dict(st, last_nongreedy=jnp.asarray(True))
    c51 = make_agent("stream_c51", dict(cfg, lamda=0.0), SPEC)   # (under sgd, stream_c51 would trace its loss gradient)
    a_cut, _, _ = ag.update(cut, s, a, r, s2, False, False, jax.random.PRNGKey(0))
    a_ref, _, _ = c51.update(cut, s, a, r, s2, False, False, jax.random.PRNGKey(0))
    for x, y in zip(leaves(a_cut["q"]), leaves(a_ref["q"]), strict=True):   # exploratory action: a plain C51 step
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)
    a_keep, _, _ = ag.update(dict(st, last_nongreedy=jnp.asarray(False)), s, a, r, s2, False, False, jax.random.PRNGKey(0))
    assert max(float(jnp.abs(x - y).max()) for x, y in zip(leaves(a_keep["q"]), leaves(a_ref["q"]))) > 1e-5


def test_shift_c51_rejects_a_budget_below_the_clip():
    with pytest.raises(ValueError):
        make_agent("shift_c51", dict(C51, shift_clip=2.0, shift_budget=1.0), SPEC)


def _credited_shift(budget, c_s, dz, gl, steps, seed):
    """Run the operator's past-only step on a random stream in which visit t pushes the
    unit vector e_t into the trace.  Parameter t then accumulates exactly the shifts credited
    to visit t, so Σ_k |Δθ_t at step k| is 'the total absolute shift credited to one visit'.
    The stream has random trace cuts and resets, and a random scale of the errors (how often
    the clip binds)."""
    rng = np.random.default_rng(seed)
    op = make_operator(gamma=1.0, lamda=gl, lr=1.0)
    psi = np.clip(rng.normal(size=steps) * rng.choice([0.3, 1.0, 10.0]) * dz, -c_s * dz, c_s * dz).astype(np.float32)
    rho, reset = (rng.random(steps) > 0.05).astype(np.float32), rng.random(steps) < 0.02

    def step(carry, x):
        p, st, total = carry
        t, psi, rho, reset = x
        past = 1.0 - jnp.abs(psi) / (budget * dz)
        new, st, _ = op.update(st, p, {"w": jax.nn.one_hot(t, steps)}, psi, reset, rho, None, past)
        return (new, st, total + jnp.abs(new["w"] - p["w"])), None

    p = {"w": jnp.zeros(steps)}
    (_, _, total), _ = jax.lax.scan(step, (p, op.init(p), jnp.zeros(steps)), (jnp.arange(steps), psi, rho, reset))
    return np.asarray(total)


def test_budget_bounds_the_total_shift_credited_to_one_visit():
    dz, gl, c_s, steps = 0.02, 0.99 * 0.95, 1.0, 300
    worst = {}
    for budget in (1.0, 2.0, 5.0):
        worst[budget] = max(_credited_shift(budget, c_s, dz, gl, steps, seed).max() for seed in range(6))
        assert worst[budget] <= gl * budget * dz * (1.0 + 1e-4), (budget, worst[budget])
    unbudgeted = max(_credited_shift(float("inf"), c_s, dz, gl, steps, seed).max() for seed in range(6))
    print(f"total |shift| credited to one visit, in units of D (gl = {gl:.4f}, c_s = 1): "
          + ", ".join(f"B={b:g}: {w / dz:.3f} (bound {gl * b:.3f})" for b, w in worst.items())
          + f"; no budget: {unbudgeted / dz:.2f} (bound c_s*gl/(1-gl) = {c_s * gl / (1 - gl):.2f})")
    assert unbudgeted > gl * 5.0 * dz          # without the budget the credit grows with the horizon
    assert unbudgeted <= c_s * dz * gl / (1.0 - gl) * (1.0 + 1e-4)


def test_report_implied_target_is_not_a_distribution():
    """HONESTY: the forward-view target of a visit is m + E·(S m) with E its accumulated
    shift.  The budget bounds |E| <= γλ·B·D but not the sign of the entries."""
    k, gl, budget = 51, 0.9 * 0.8, 5.0
    dz = 1.0 / (k - 1)
    e_max = gl * budget * dz
    one_hot = jnp.eye(k)[20]
    worst_case = float((one_hot + e_max * shift_direction(one_hot, dz)).min())
    np.testing.assert_allclose(worst_case, -gl * budget / 2.0, rtol=1e-4)     # the proposal's own bound, attained
    rng = np.random.default_rng(0)
    rand = [float((m + e_max * shift_direction(m, dz)).min()) for m in jnp.asarray(rng.dirichlet(np.full(k, 0.1), 200), jnp.float32)]
    smooth = jax.nn.softmax(-0.5 * jnp.square((jnp.arange(k) - 25.0) / 3.0))   # a Gaussian of width 3 atoms
    smooth_min = float((smooth + e_max * shift_direction(smooth, dz)).min())

    # the same quantity along real runs of the agent on the 20-state chain (tight support, 60 episodes)
    n = 20
    ag, st = _chain_agent("shift_c51", n, lamda=0.8, shift_clip=1.0, shift_budget=budget, n_atoms=k, v_min=0.0, v_max=1.0)
    eye = jnp.eye(n)

    def step(st, i):
        r = jnp.where(i == n - 1, 1.0, 0.0)
        m = ag.target(st["q"], r, eye[jnp.minimum(i + 1, n - 1)], jnp.where(i == n - 1, 0.0, 1.0))
        st, info = _chain_step(ag, n, st, i, r)
        return st, (m, info["mean_td"])

    episode = jax.jit(lambda st: jax.lax.scan(step, st, jnp.arange(n)))
    run_min, run_e, negative, visits = 0.0, 0.0, 0, 0
    for _ in range(60):
        st, (ms, deltas) = episode(st)
        ms, psis = np.asarray(ms, np.float64), np.clip(np.asarray(deltas, np.float64), -dz, dz)
        for t in range(n):
            w, shift = gl, 0.0
            for j in range(t + 1, n):
                shift += w * psis[j]
                w *= gl * (1.0 - abs(psis[j]) / (budget * dz))
            implied = ms[t] + shift * np.asarray(shift_direction(jnp.asarray(ms[t]), dz), np.float64)
            run_min, run_e = min(run_min, implied.min()), max(run_e, abs(shift))
            negative, visits = negative + (implied.min() < -1e-6), visits + 1
    print(f"implied target m + E*(S m), K = {k}, gl = {gl}, B = {budget:g}, |E| <= {e_max / dz:.2f} D")
    print(f"  minimum entry: one-hot m at the budget {worst_case:.3f} (= -gl*B/2); random sparse m at the budget {min(rand):.3f}; "
          f"Gaussian m (width 3 atoms) at the budget {smooth_min:.4f}")
    print(f"  chain runs (60 episodes x {n} visits): minimum entry {run_min:.3f}, largest |E| {run_e / dz:.2f} D, "
          f"visits with a negative entry {negative}/{visits}")
    assert run_e <= e_max * (1.0 + 1e-6) and np.isfinite(run_min)


def _episodes_to_threshold(name, max_episodes, tol=0.1, n=20, **kw):
    """Episodes until q(s0) is within ``tol`` (relative) of its true value γ^(n-1) on the
    deterministic chain with one terminal reward of 1; tabular logits, SGD with step 1."""
    ag, st = _chain_agent(name, n, **kw)
    true = CHAIN_GAMMA ** (n - 1 - np.arange(n))

    @jax.jit
    def episode(st):
        st, info = jax.lax.scan(lambda st, i: _chain_step(ag, n, st, i, jnp.where(i == n - 1, 1.0, 0.0)), st, jnp.arange(n))
        return st, _chain_values(ag, n, st["q"]), jnp.abs(st["q"]["heads"][0]["w"]).max(), info.get("shift_bind", jnp.zeros(n)).mean()

    binds = []
    for ep in range(1, max_episodes + 1):
        st, q, max_logit, bind = episode(st)
        binds.append(float(bind))
        if abs(float(q[0]) - true[0]) <= tol * true[0]:
            return ep, float(np.abs(np.asarray(q) - true).max()), float(max_logit), float(np.mean(binds))
    return None, float(np.abs(np.asarray(q) - true).max()), float(max_logit), float(np.mean(binds))


def test_report_chain_speedup_depends_on_the_support():
    """HONESTY: episodes until q(s0) is within 10% on the 20-state chain (γ = 0.9, λ = 0.8,
    c_s = 1, one seed, deterministic).  The return lies in [0, 1].  'tight' puts the reward
    on the top atom; the wider supports have the same atom spacing (or the same atom count).
    Every arm starts at the midpoint of its support (uniform distribution / f = 0)."""
    cap = 6000
    supports = [("tight [0,1], K=51", 0.0, 1.0, 51), ("wide [0,2], K=101", 0.0, 2.0, 101),
                ("wide [-1,2], K=151", -1.0, 2.0, 151), ("wide [-1,2], K=51", -1.0, 2.0, 51)]
    arms = [("C51(0)", "stream_c51", dict(lamda=0.0)), ("shift B=5", "shift_c51", dict(lamda=0.8, shift_clip=1.0, shift_budget=5.0)),
            ("shift B=inf", "shift_c51", dict(lamda=0.8, shift_clip=1.0, shift_budget=float("inf"))),
            # arm (a) on the same chain, same nominal step (1.0 on the pre-link output; not an equivalent step size)
            ("logistic TD(0)", "stream_q", dict(value_link="logistic", lamda=0.0)),
            ("logistic TD(0.8)", "stream_q", dict(value_link="logistic", lamda=0.8))]
    table = {}
    print(f"episodes to 10% at s0 (cap {cap}) | max error over states then | max |logit| | clip binding rate")
    for label, lo, hi, k in supports:
        for arm, name, kw in arms:
            ep, err, max_logit, bind = _episodes_to_threshold(name, cap, v_min=lo, v_max=hi, n_atoms=k, **kw)
            table[label, arm] = ep
            print(f"  {label:20s} {arm:17s} {str(ep) if ep else 'not reached':>11s} | {err:.3f} | {max_logit:5.1f} | {bind:.2f}")
    for label, *_ in supports:
        base, shift = table[label, "C51(0)"], table[label, "shift B=5"]
        if base and shift:
            print(f"  speed-up of the budgeted trace over C51(0), {label}: {base / shift:.2f}x")
    assert table["tight [0,1], K=51", "C51(0)"] is not None    # the baseline itself solves the chain
    print("  " + json.dumps({f"{k[0]} / {k[1]}": v for k, v in table.items()}))


# ============================================================ (b) C51 auxiliary head


def _strip_aux(agent_state):
    """The stream_q state inside a stream_q_c51aux state: the same torso and scalar head."""
    cut = lambda tree: dict(tree, heads=tree["heads"][:1])
    opt = agent_state["q_opt"]
    opt = opt._replace(z=cut(opt.z), **{f: cut(getattr(opt, f)) for f in ("m", "inner", "outer") if isinstance(getattr(opt, f), dict)})
    return {k: v for k, v in dict(agent_state, q=cut(agent_state["q"]), q_opt=opt).items() if k != "q_aux_opt"}


AUX = dict(PLAIN, n_atoms=7, v_min=-2.0, v_max=2.0, gamma=0.9, lamda=0.8, epsilon_start=0.3, epsilon_end=0.3)


@pytest.mark.parametrize("mode,optimizer,kwargs", [
    ("separate", "streaming_v3", {"lr": 3e-3}), ("separate", "obgd", {"lr": 1.0}), ("separate", "fsd", {"lr": 1e-3}),
    ("extra", "streaming_v3", {"lr": 3e-3}), ("extra", "obgd", {"lr": 1.0})])
@pytest.mark.parametrize("act_first", [True, False])
def test_aux_weight_zero_is_stream_q_exactly(mode, optimizer, kwargs, act_first):
    cfg = dict(AUX, optimizer=optimizer, optimizer_kwargs=kwargs, act_first=act_first)
    aux = make_agent("stream_q_c51aux", dict(cfg, aux_weight=0.0, aux_mode=mode), SPEC)
    ref = make_agent("stream_q", cfg, SPEC)
    st = aux.init(jax.random.PRNGKey(0))
    ref_st = ref.init(jax.random.PRNGKey(0))                                # an independent stream_q init
    _assert_trees_equal(_strip_aux(st)["q"], ref_st["q"])                   # same torso and scalar head
    stream = _stream(60, seed=2)
    new, _ = _run(aux, stream, st)
    old, _ = _run(ref, stream, ref_st)
    _assert_trees_equal(_strip_aux(new)["q"], old["q"])                     # bit for bit
    _assert_trees_equal(_strip_aux(new)["q_opt"].z, old["q_opt"].z)
    _assert_trees_equal(new["q"]["heads"][1], st["q"]["heads"][1])          # the auxiliary head never moved


@pytest.mark.parametrize("init", ["sparse_2026", "sparse_2024", "dense"])
def test_aux_head_does_not_change_the_scalar_networks_init(init):
    """The sparsity budget of sparse_2026 is shared over all layers of an agent; the
    auxiliary head must not take part in the scalar network's share."""
    cfg = dict(AUX, init=init, hidden=[32, 32])
    aux = make_agent("stream_q_c51aux", cfg, SPEC).init(jax.random.PRNGKey(3))
    ref = make_agent("stream_q", cfg, SPEC).init(jax.random.PRNGKey(3))
    _assert_trees_equal(_strip_aux(aux)["q"], ref["q"])


def test_aux_mode_extra_rejects_an_inner_scale():
    """Under fsd the INNER scale is zero on the auxiliary head, which would freeze it."""
    with pytest.raises(ValueError, match="aux_mode 'extra'"):
        make_agent("stream_q_c51aux", dict(AUX, aux_mode="extra", optimizer="fsd"), SPEC)
    make_agent("stream_q_c51aux", dict(AUX, aux_mode="separate", optimizer="fsd"), SPEC)


@pytest.mark.parametrize("mode", ["separate", "extra"])
def test_aux_gradient_does_not_enter_the_trace(mode):
    gl = 0.9 * 0.8
    cfg = dict(AUX, optimizer="sgd", optimizer_kwargs={"lr": 0.05}, act_first=False, trace_cut="none", aux_mode=mode,
               aux_optimizer_kwargs={"lr": 1e-2, "momentum": 0.9})
    ag = make_agent("stream_q_c51aux", cfg, SPEC)
    st = ag.init(jax.random.PRNGKey(0))
    start = st
    z = tmap(jnp.zeros_like, st["q"])
    for i, (s, a, r, s2, term) in enumerate(_stream(25, seed=5, p_term=0.0)):
        g = jax.grad(lambda p: ag.q_raw(p, s)[a])(st["q"])       # the scalar head's gradient at this step's parameters
        z = tmap(lambda z, g: gl * z + g, z, g)
        st, _, info = ag.update(st, s, a, r, s2, term, False, jax.random.PRNGKey(i))
        for x, y in zip(leaves(st["q_opt"].z), leaves(z), strict=True):   # the trace is exactly Σ (γλ)^k ∇q: nothing else
            np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6)
    assert all(float(jnp.abs(x).sum()) == 0.0 for x in leaves(st["q_opt"].z["heads"][1]))
    # the auxiliary task did train its head and the shared torso
    assert float(jnp.abs(st["q"]["heads"][1]["w"] - start["q"]["heads"][1]["w"]).max()) > 1e-4
    ref = make_agent("stream_q_c51aux", dict(cfg, aux_weight=0.0), SPEC)
    off, _ = _run(ref, _stream(25, seed=5, p_term=0.0), start)
    assert float(jnp.abs(st["q"]["torso"][0]["w"] - off["q"]["torso"][0]["w"]).max()) > 1e-5
    assert np.isfinite(float(info["aux_loss"]))
    if mode == "separate":   # the second operator keeps no trace either: λ is forced to 0
        s, a, r, s2, term = _stream(26, seed=5, p_term=0.0)[-1]
        prev = st
        st, _, _ = ag.update(st, s, a, r, s2, term, False, jax.random.PRNGKey(0))
        _, g_aux = ag.aux_loss(prev["q"], type("T", (), {"s": s, "a": a, "r": r, "s2": s2, "cont": 1.0}), None)
        for x, y in zip(leaves(st["q_aux_opt"].z), leaves(g_aux), strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)


def test_aux_target_uses_the_scalar_heads_greedy_action():
    ag = make_agent("stream_q_c51aux", dict(AUX, optimizer="sgd", act_first=False), SPEC)
    st = ag.init(jax.random.PRNGKey(0))
    s, s2 = jnp.array([0.1, -0.3, 0.5, 0.2]), jnp.array([0.4, 0.1, -0.2, 0.3])
    tr = type("T", (), {"s": s, "a": 1, "r": 0.3, "s2": s2, "cont": 1.0})
    loss, _ = ag.aux_loss(st["q"], tr, None)
    a_star = int(jnp.argmax(ag.q(st["q"], s2)))
    m = c51_project(jax.nn.softmax(ag.aux_logits(st["q"], s2)[a_star]), 0.3, 0.9, ag.atoms, -2.0, 2.0)
    np.testing.assert_allclose(loss, -jnp.sum(m * jax.nn.log_softmax(ag.aux_logits(st["q"], s)[1])), rtol=1e-5)


# ============================================================ presets


@pytest.mark.parametrize("method", ["logistic_q_lambda", "stream_q_c51aux", "shift_c51_lambda"])
def test_preset_short_run_is_finite(method, tmp_path):
    """A short CPU run of each new preset through the real runner (the GPU smoke test
    covers the other suites): it finishes, nothing is non-finite, diagnostics are logged."""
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
    if method == "shift_c51_lambda":
        print(f"shift_c51_lambda on CartPole, 400 steps: clip binding rate {diag['shift_bind'].mean():.2f}, "
              f"mean trace decay factor {diag['shift_decay'].mean():.3f}")
