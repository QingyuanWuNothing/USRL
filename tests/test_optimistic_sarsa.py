"""Optimistic uncut SARSA(lambda) (usrl/agents/optimistic_sarsa.py): the count statistic,
the on-policy / uncut-trace structure, the separation of the bonus from q, and a tabular
DeepSea-style chain run through the real agent with one-hot features.

The last section covers the redesign after the GPU screen, epsilon-directed SARSA(lambda)
(usrl/agents/directed_sarsa.py): its identity with stream_q at directed_fraction = 0, the
fixed random Fourier features and their count, the u learner against a NumPy port, the
behaviour rule, and the presets.  The optimistic_sarsa tests above are unchanged; that agent
is kept as the epsilon = 0 diagnostic."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl.agents import EnvSpec, make_agent
from usrl.agents import optimistic_sarsa as OS
from usrl.agents.optimistic_sarsa import OptimisticSarsa

leaves = jax.tree_util.tree_leaves
F, T = jnp.asarray(False), jnp.asarray(True)


def _agent(n_obs=4, n_actions=2, cls=None, **kw):
    spec = EnvSpec((n_obs,), "discrete", n_actions=n_actions, time_limit=100)
    cfg = dict(total_steps=1000, hidden=[16, 16], optimizer="sgd", optimizer_kwargs={"lr": 0.01}, init="dense",
               normalize_obs=False, reward_scaling=None)
    cfg.update(kw)
    return make_agent("optimistic_sarsa", cfg, spec) if cls is None else cls(cfg, spec)


class Tabular(OptimisticSarsa):
    """The agent as a table: with one-hot observations and no torso phi(s) = s and each
    head's weight matrix is a table.  The q head's bias (shared by all states) is frozen
    at its initial value 0 by removing its gradient; nothing else is changed."""

    def terms(self, state, tr, sig, key):
        state, terms, info = super().terms(state, tr, sig, key)
        g = terms["q"].grad
        head = dict(g["heads"][0], b=jnp.zeros_like(g["heads"][0]["b"]))
        return state, dict(terms, q=terms["q"]._replace(grad=dict(g, heads=[head]))), info


def _tabular(n_states, **kw):
    kw = {"hidden": [], "optimizer_kwargs": {"lr": 0.5}, "cls": Tabular, **kw}
    return _agent(n_states, **kw)


# ---------------------------------------------------------------- the count statistic


@pytest.mark.parametrize("kind", ["diag", "full"])
def test_tabular_bonus_is_inverse_sqrt_count(kind):
    n_states, n_actions, lam0 = 5, 3, 2.0
    ag = _tabular(n_states, n_actions=n_actions, bonus=kind, lam0=lam0)
    st = ag.init(jax.random.PRNGKey(0))
    rng = np.random.default_rng(0)
    counts = np.zeros((n_states, n_actions))
    eye = jnp.eye(n_states)
    for i in range(60):
        s, a = int(rng.integers(n_states)), int(rng.integers(n_actions))
        # the bonus paid for a visit is read before the visit is counted
        st, _, info = ag.update(st, eye[s], a, 0.0, eye[int(rng.integers(n_states))], F, F, jax.random.PRNGKey(i))
        np.testing.assert_allclose(float(info["bonus"]), 1.0 / np.sqrt(lam0 + counts[s, a]), rtol=1e-5)
        counts[s, a] += 1
    for s in range(n_states):
        np.testing.assert_allclose(ag.bonus(st, eye[s]), 1.0 / np.sqrt(lam0 + counts[s]), rtol=1e-5)


@pytest.mark.parametrize("rho", [1.0, 0.99])
def test_sherman_morrison_matches_direct_inverse(rho):
    d, lam0 = 6, 0.5
    xs = np.random.default_rng(1).normal(size=(40, d))
    Linv = OS.full_init(1, d, lam0, jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)[0]
    L = lam0 * np.eye(d)
    for x in xs:
        Linv = OS.full_update(Linv, jnp.asarray(x, Linv.dtype), rho)
        L = rho * L + np.outer(x, x)
    np.testing.assert_allclose(Linv, np.linalg.inv(L), rtol=2e-3, atol=2e-5)
    x = np.random.default_rng(2).normal(size=d)
    np.testing.assert_allclose(float(OS.full_bonus(Linv, jnp.asarray(x, Linv.dtype))),
                               np.sqrt(x @ np.linalg.inv(L) @ x), rtol=2e-3)


def test_diag_and_full_statistics_differ_on_correlated_features():
    """The diagonal ignores correlations: after many visits along one dense direction it
    still reports the orthogonal direction as visited; the full matrix does not."""
    x = jnp.ones(4) / 2.0
    y = jnp.asarray([1.0, -1.0, 1.0, -1.0]) / 2.0     # orthogonal to x, same coordinates used
    L, Linv = OS.diag_init(1, 4, 1.0)[0], OS.full_init(1, 4, 1.0)[0]
    for _ in range(100):
        L, Linv = OS.diag_update(L, x), OS.full_update(Linv, x)
    assert float(OS.full_bonus(Linv, y)) > 0.99       # never visited
    assert float(OS.diag_bonus(L, y)) < 0.25          # counted as visited
    np.testing.assert_allclose(float(OS.full_bonus(Linv, x)), 1 / np.sqrt(101.0), rtol=1e-4)


def test_random_argmax_breaks_ties_uniformly():
    x = jnp.asarray([1.0, 3.0, 3.0, 0.0])
    picks = np.asarray(jax.vmap(lambda k: OS.random_argmax(k, x))(jax.random.split(jax.random.PRNGKey(0), 400)))
    assert set(picks.tolist()) == {1, 2} and 120 < (picks == 1).sum() < 280


# ---------------------------------------------------------------- structure


def test_default_is_the_repaired_configuration_and_arms_are_reachable():
    ag = _agent()
    c = ag.cfg
    assert c["u_init"] > 0 and not c["normalize_bonus"] and c["bonus"] == "full"
    assert ag.act_first and ag.backup == "sampled" and ag.trace_cut == "none"
    assert float(ag.epsilon(1)) == 0.0 and float(ag.epsilon(900)) == 0.0
    st = ag.init(jax.random.PRNGKey(0))
    assert st["count"].shape == (2, 16, 16) and float(st["u"]["b"][0]) == c["u_init"]
    w = _agent(arm="as_written")
    assert w.cfg["u_init"] == 0 and w.cfg["normalize_bonus"] and w.cfg["bonus"] == "diag"
    assert w.init(jax.random.PRNGKey(0))["count"].shape == (2, 16)
    assert _agent(arm="greedy").beta_u == 0 and _agent(arm="local_bonus").beta_local > 0
    e = _agent(arm="seed_e_repaired")
    assert e.beta_r > 0 and e.backup == "max" and float(e.epsilon(0)) == 1.0
    assert _agent(arm="greedy", beta_u=0.5).beta_u == 0.5       # explicit keys win over the arm
    with pytest.raises(ValueError):
        _agent(arm="nope")


def test_q_init_matches_stream_q():
    spec = EnvSpec((4,), "discrete", n_actions=2, time_limit=100)
    cfg = dict(total_steps=1000, hidden=[16, 16])
    a = make_agent("optimistic_sarsa", cfg, spec).init(jax.random.PRNGKey(3))
    b = make_agent("stream_q", cfg, spec).init(jax.random.PRNGKey(3))
    for x, y in zip(leaves(a["q"]), leaves(b["q"])):
        np.testing.assert_array_equal(x, y)


def test_trace_is_never_cut_by_action_selection_and_resets_at_episode_end():
    # epsilon = 1: almost every action is exploratory, which would cut a Watkins trace
    ag = _agent(epsilon_min=1.0, n_actions=3, lamda=0.8)
    gl = 0.99 * 0.8
    st = ag.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (20, 4))
    st, a = ag.act(st, obs[0], jax.random.PRNGKey(2))
    nongreedy = 0
    for i in range(12):
        z_old, q_params = st["q_opt"].z, st["q"]
        g = jax.grad(lambda p: ag.q(p, obs[i])[a])(q_params)
        st, a2, info = ag.update(st, obs[i], a, 0.3, obs[i + 1], F, F, jax.random.PRNGKey(10 + i))
        nongreedy += int(st["last_nongreedy"])
        for z, zo, gi in zip(leaves(st["q_opt"].z), leaves(z_old), leaves(g)):
            np.testing.assert_allclose(z, gl * zo + gi, rtol=1e-5, atol=1e-7)   # accumulating, rho = 1
        assert float(info["q_trace_l1"]) > 0 and float(info["u_trace_l1"]) > 0
        a = a2
    assert nongreedy >= 3
    assert sum(float(jnp.abs(z).sum()) for z in leaves(st["u_opt"].z)) > 0
    st, _, _ = ag.update(st, obs[12], a, 0.3, obs[13], T, F, jax.random.PRNGKey(99))
    assert all(float(jnp.abs(z).sum()) == 0.0 for z in leaves(st["q_opt"].z) + leaves(st["u_opt"].z))


@pytest.mark.parametrize("eps", [0.0, 0.5])
def test_target_uses_the_action_executed_next(eps):
    ag = _agent(epsilon_min=eps, n_actions=3)
    st = ag.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (12, 4))
    st, a = ag.act(st, obs[0], jax.random.PRNGKey(2))
    for i in range(10):
        key = jax.random.PRNGKey(20 + i)
        pre = st
        st, a2, info = ag.update(st, obs[i], a, 0.7, obs[i + 1], F, F, key)
        # a' comes from the pre-update parameters (and the statistic that includes this visit)
        _, a2_pre = ag.act(ag.count_step(pre, ag_transition(obs[i], a, obs[i + 1])), obs[i + 1], key)
        assert int(a2) == int(a2_pre)
        q, q2 = ag.q(pre["q"], obs[i]), ag.q(pre["q"], obs[i + 1])
        np.testing.assert_allclose(float(info["abs_td"]), abs(0.7 + 0.99 * float(q2[a2]) - float(q[a])), rtol=1e-4, atol=1e-6)
        if eps == 0.0:   # the executed action maximises the optimistic score
            score, _ = ag.score(ag.count_step(pre, ag_transition(obs[i], a, obs[i + 1])), obs[i + 1])
            assert float(score[a2]) == float(jnp.max(score))
        a = a2           # the runner executes a2 next


def ag_transition(s, a, s2):
    from usrl.core.agent import Transition
    return Transition(s, a, 0.0, s2, F, F, F, 1.0)


class Scripted(OptimisticSarsa):
    """The agent with its action choice replaced by a fixed sequence, so that two
    configurations can be compared on the same transition stream."""

    def act(self, state, obs, key):
        st, _ = super().act(state, obs, key)
        return st, (st["t"] * 7 // 3) % self.spec.n_actions


def _stream(ag, steps=25, reward_scaling=None):
    st = ag.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (steps + 2, 4))
    rew = jax.random.normal(jax.random.PRNGKey(2), (steps,))
    st, s = ag.reset_obs(st, obs[0])
    st, a = ag.act(st, s, jax.random.PRNGKey(3))
    deltas = []
    for i in range(steps):
        term = jnp.asarray(i % 9 == 8)
        st, s2, r = ag.observe(st, obs[i + 1], rew[i], term, F)
        st, a2, info = ag.update(st, s, a, r, s2, term, F, jax.random.PRNGKey(100 + i))
        deltas.append(float(info["abs_td"]))
        s, a = s2, a2
        if bool(term):
            st, s = ag.reset_obs(st, obs[i + 1])
            st, a = ag.act(st, s, jax.random.PRNGKey(200 + i))
    return st, np.asarray(deltas)


@pytest.mark.parametrize("variant", [
    dict(), dict(bonus="diag"), dict(beta_local=2.0), dict(arm="as_written"),
    dict(u_optimizer_kwargs={"lr": 0.5}),      # a u head that learns fast
])
def test_bonus_and_u_head_do_not_touch_q_or_the_reward_scaler(variant):
    """On a fixed transition stream, q's TD errors, q's parameters and trace, and the
    reward scaler are bit-identical with and without the bonus machinery; the u head's
    updates do not reach the torso."""
    kw = dict(cls=Scripted, n_actions=3, reward_scaling="2026", normalize_obs=True)
    base, d0 = _stream(_agent(beta_u=0.0, learn_u=False, **kw))
    st, d1 = _stream(_agent(**{"beta_u": 3.0, **variant, **kw}))
    np.testing.assert_array_equal(d0, d1)
    for name in ("q", "q_opt", "rew_scale", "obs_norm"):
        for x, y in zip(leaves(base[name]), leaves(st[name])):
            np.testing.assert_array_equal(x, y)
    # the machinery was active: counts moved, and u changed where it is learned
    fresh = _agent(**{**variant, **kw}).init(jax.random.PRNGKey(0))["count"]
    assert not np.allclose(st["count"], fresh)
    assert float(jnp.abs(st["u"]["w"]).sum()) > 0
    assert float(jnp.abs(base["u"]["w"]).sum()) == 0


def test_seed_e_arm_is_the_only_one_whose_bonus_enters_q():
    kw = dict(cls=Scripted, n_actions=3, reward_scaling="2026", backup="sampled", trace_cut="none",
              epsilon_start=0.0, epsilon_end=0.0)
    base, d0 = _stream(_agent(beta_u=0.0, learn_u=False, **kw))
    st, d1 = _stream(_agent(arm="seed_e_repaired", **kw))
    assert not np.allclose(d0, d1)                                   # the bonus is in q's reward ...
    for x, y in zip(leaves(base["rew_scale"]), leaves(st["rew_scale"])):
        np.testing.assert_array_equal(x, y)                          # ... but not in the reward scaler


def test_u_gradient_does_not_reach_the_torso():
    ag = _agent(n_actions=3)
    st = ag.init(jax.random.PRNGKey(0))
    st = dict(st, u={"w": jax.random.normal(jax.random.PRNGKey(5), st["u"]["w"].shape), "b": st["u"]["b"]})
    s, s2 = jnp.asarray([0.3, -0.2, 0.5, 0.1]), jnp.asarray([0.1, 0.4, -0.3, 0.2])
    tr = ag_transition(s, 1, s2)
    st = ag.count_step(st, tr)
    g_q = jax.grad(lambda p: ag.u_error(dict(st, q=p), tr, 2)[0])(st["q"])
    assert all(float(jnp.abs(x).sum()) == 0.0 for x in leaves(g_q))
    g_u = jax.grad(lambda p: ag.u_error(dict(st, u=p), tr, 2)[1])(st["u"])
    assert float(jnp.abs(g_u["w"]).sum()) > 0
    # the term handed to the operator is that gradient, for the u head only
    sig = ag.signal(st, tr, jnp.asarray(2), jax.random.PRNGKey(0))[1]
    _, terms, _ = ag.terms(st, tr, sig, jax.random.PRNGKey(0))
    assert set(terms) == {"q", "u"} and set(terms["u"].grad) == {"w", "b"}
    np.testing.assert_allclose(terms["u"].grad["w"], g_u["w"], rtol=1e-6)


def test_u_decays_without_normaliser_and_not_with_it():
    """Red-team finding 3: on one repeatedly visited state-action pair the unnormalised
    bonus and its value go to 0, while b / running-mean(b) stays near 1, so u does not
    decay (its fixed point is 1 / (1 - gamma_u))."""
    out = {}
    for name, kw in (("plain", dict(normalize_bonus=False)), ("normalised", dict(normalize_bonus=True))):
        ag = _tabular(1, n_actions=1, u_unit=False, u_init=0.0, gamma_u=0.9, u_lamda=0.0,
                      u_optimizer_kwargs={"lr": 0.2}, **kw)
        step = jax.jit(ag.update)
        st = ag.init(jax.random.PRNGKey(0))
        s = jnp.ones(1)
        for i in range(3000):
            st, _, info = step(st, s, 0, 0.0, s, F, F, jax.random.PRNGKey(i))
        out[name] = float(ag.u(st["q"], st["u"], s)[0])
    assert out["plain"] < 0.5          # -> 0 like 1/sqrt(N)/(1-gamma_u)
    assert out["normalised"] > 5.0     # -> about 1/(1-gamma_u) = 10: never greedy in q


# ---------------------------------------------------------------- tabular chain


def chain_run(n, seeds, steps, arm_cfg):
    """A DeepSea-style chain of ``n`` states with one-hot observations.  In every state one
    action (drawn per seed) moves on at a cost of 0.01/n and the other ends the episode;
    moving on from the last state pays 1 and ends the episode.  The real agent is used
    with no torso, so both heads are tables.  Returns per seed (first episode that reached
    the goal, or -1; number of episodes; goals in the last 100 episodes)."""
    ag = _tabular(n, lamda=0.8, total_steps=steps, **arm_cfg)
    eye = jnp.eye(n)

    def one(seed):
        k_init, k_map, k_run = jax.random.split(jax.random.PRNGKey(seed), 3)
        right = jax.random.bernoulli(k_map, 0.5, (n,)).astype(jnp.int32)
        st = ag.init(k_init)
        st = dict(st, q=jax.tree_util.tree_map(jnp.zeros_like, st["q"]))    # a zero table
        st, s = ag.reset_obs(st, eye[0])
        st, a = ag.act(st, s, k_run)

        def body(c, key):
            st, pos, a, ep, first, hist = c
            ok = a == right[pos]
            goal = jnp.logical_and(ok, pos == n - 1)
            term = jnp.logical_or(~ok, goal)
            r = jnp.where(ok, -0.01 / n, 0.0) + goal.astype(jnp.float32)
            pos2 = jnp.where(term, 0, pos + 1)
            k1, k2 = jax.random.split(key)
            st, s2, r = ag.observe(st, jnp.where(term, jnp.zeros(n), eye[pos2]), r, term, False)
            st, a2, _ = ag.update(st, eye[pos], a, r, s2, term, False, k1)
            st_r, s_r = ag.reset_obs(st, eye[0])
            st_r, a_r = ag.act(st_r, s_r, k2)
            st = jax.tree_util.tree_map(lambda x, y: jnp.where(term, x, y), st_r, st)
            a = jnp.where(term, a_r, a2)
            first = jnp.where(jnp.logical_and(goal, first < 0), ep + 1, first)
            hist = jnp.where(term, hist.at[ep % 100].set(goal), hist)
            return (st, pos2, a, ep + term, first, hist), None

        c0 = (st, jnp.int32(0), a, jnp.int32(0), jnp.int32(-1), jnp.zeros(100, bool))
        (st, _, _, ep, first, hist), _ = jax.lax.scan(body, c0, jax.random.split(k_run, steps))
        return first, ep, hist.sum()

    return [np.asarray(x) for x in jax.jit(jax.vmap(one))(jnp.arange(seeds))]


CHAIN_ARMS = {
    # epsilon-greedy SARSA(lambda), epsilon 1 -> 0.01 over the first 20% of the steps
    "epsilon_greedy": dict(arm="greedy", epsilon_start=1.0, epsilon_end=0.01, exploration_fraction=0.2),
    # the proposal as written (zero-initialised u, normalised bonus, diagonal statistic); with
    # one-hot features centring is switched off so that the statistic is an exact count, and
    # the head has no learned bias (a bias is shared by all states, which is not a table)
    "as_written": dict(arm="as_written", center_features=False, u_bias_learned=False),
    "local_bonus": dict(arm="local_bonus"),
    "repaired_default": dict(),
    "repaired_diag": dict(bonus="diag"),
}
CHAIN_STEPS, CHAIN_SEEDS = 20000, 8
_chain_cache = {}


def _chain(n, name):
    if (n, name) not in _chain_cache:
        _chain_cache[n, name] = chain_run(n, CHAIN_SEEDS, CHAIN_STEPS, CHAIN_ARMS[name])
    return _chain_cache[n, name]


@pytest.mark.parametrize("n", [8, 16])
def test_chain_repaired_default_solves_and_as_written_does_not(n, capsys):
    rows = []
    for name in CHAIN_ARMS:
        first, eps, late = _chain(n, name)
        solved = first[first >= 0]
        rows.append(f"chain N={n:2d} {name:17s} solved {len(solved)}/{len(first)} seeds; episodes to first goal "
                    f"{sorted(solved.tolist())}; episodes run {int(eps.min())}-{int(eps.max())}; "
                    f"goals in the last 100 episodes {sorted(late.tolist())}")
    with capsys.disabled():
        print("\n" + "\n".join(rows))
    first, eps, late = _chain(n, "repaired_default")
    assert (first >= 0).all() and first.max() <= 10 * n     # directed: a few episodes per state
    assert (late >= 95).all()                               # and q has learned the path
    first_w, _, _ = _chain(n, "as_written")
    assert (first_w < 0).all()                              # red-team finding 1: never reaches the goal
    first_e, _, _ = _chain(n, "epsilon_greedy")
    assert (first_e >= 0).sum() <= (first >= 0).sum()      # dithering solves no more seeds than optimism


# ---------------------------------------------------------------- deep networks


@pytest.mark.parametrize("arm", ["full", "greedy", "local_bonus", "as_written", "seed_e_repaired"])
def test_vmapped_jitted_steps_are_finite_and_log_diagnostics(arm):
    spec = EnvSpec((5,), "discrete", n_actions=3, time_limit=100)
    ag = make_agent("optimistic_sarsa", dict(total_steps=100, hidden=[16, 16], arm=arm), spec)
    n = 3
    st = jax.vmap(ag.init)(jax.random.split(jax.random.PRNGKey(0), n))
    obs = jax.random.normal(jax.random.PRNGKey(1), (40, n, 5))
    st, s = jax.vmap(ag.reset_obs)(st, obs[0])
    st, a = jax.vmap(ag.act)(st, s, jax.random.split(jax.random.PRNGKey(2), n))
    observe, update = jax.jit(jax.vmap(ag.observe)), jax.jit(jax.vmap(ag.update))
    for i in range(30):
        term = jnp.full((n,), i % 10 == 9)
        st, s2, r = observe(st, obs[i + 1], jnp.ones(n), term, jnp.zeros(n, bool))
        st, a, info = update(st, s, a, r, s2, term, jnp.zeros(n, bool), jax.random.split(jax.random.PRNGKey(3 + i), n))
        s = s2
    for k in ("bonus", "u_value", "opt_differs", "abs_td"):
        assert np.all(np.isfinite(np.asarray(info[k]))), k
    assert np.all(np.asarray(info["bonus"]) > 0) and np.all(np.asarray(info["bonus"]) <= 1.0 + 1e-5)
    assert all(np.all(np.isfinite(np.asarray(x))) for x in leaves(st))


def test_short_cartpole_run_is_finite():
    """A sanity run on the device CartPole without the runner (which needs a GPU in this
    test suite): state, TD errors and bonuses stay finite.  It asserts nothing about
    returns: with epsilon = 0 the default does not learn CartPole in short runs (measured:
    episode lengths 10-40 after 20k steps on 3 seeds, against 350+ for epsilon-greedy
    Stream SARSA), which is the lock-in risk the method's description names."""
    from usrl.envs.device import make_device_env

    env = make_device_env("JAX/CartPole-v1", "classic")
    ag = make_agent("optimistic_sarsa", dict(total_steps=6000, hidden=[32, 32]), env.spec)

    def one(seed):
        k0, k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 3)
        st = ag.init(k0)
        raw, es = env.reset(k1)
        st, s = ag.reset_obs(st, raw)
        st, a = ag.act(st, s, k1)

        def body(c, key):
            st, es, s, a, t = c
            ka, kb, kc = jax.random.split(key, 3)
            raw2, es2, r, term, _ = env.step(es, a, ka)
            trunc = jnp.logical_and(~term, t + 1 >= 500)
            done = jnp.logical_or(term, trunc)
            st, s2, r = ag.observe(st, raw2, r, term, trunc)
            st, a2, info = ag.update(st, s, a, r, s2, term, trunc, kb)
            raw_r, es_r = env.reset(kc)
            st_r, s_r = ag.reset_obs(st, raw_r)
            st_r, a_r = ag.act(st_r, s_r, kc)
            pick = lambda x, y: jax.tree_util.tree_map(lambda u, v: jnp.where(done, u, v), x, y)
            return (pick(st_r, st), pick(es_r, es2), pick(s_r, s2), jnp.where(done, a_r, a2),
                    jnp.where(done, 0, t + 1)), (done, t + 1, info["abs_td"], info["bonus"])

        (st, *_), out = jax.lax.scan(body, (st, es, s, a, jnp.int32(0)), jax.random.split(k2, 6000))
        return st, out

    st, (done, length, abs_td, bonus) = jax.jit(jax.vmap(one))(jnp.arange(2))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in leaves(st))
    assert np.all(np.isfinite(np.asarray(abs_td))) and np.all(np.isfinite(np.asarray(bonus)))
    done, length = np.asarray(done), np.asarray(length)
    for i in range(2):
        ends = length[i][done[i]]
        assert len(ends) >= 2
        print(f"cartpole seed {i}: {len(ends)} episodes, first 5 mean {ends[:5].mean():.1f}, last 5 mean {ends[-5:].mean():.1f}")


# ================================================================ the redesign: directed_sarsa
# Epsilon-directed SARSA(lambda), usrl/agents/directed_sarsa.py.

from usrl.agents import directed_sarsa as DS  # noqa: E402
from usrl.agents.directed_sarsa import DirectedSarsa  # noqa: E402
from usrl.agents.q import StreamQ  # noqa: E402
from usrl.config import load_preset  # noqa: E402

SARSA = dict(backup="sampled", trace_cut="none")


def _dcfg(**kw):
    cfg = dict(total_steps=200, hidden=[16, 16], rff_dim=12, **SARSA)
    cfg.update(kw)
    return cfg


def _directed(n_obs=4, n_actions=3, cls=DirectedSarsa, **kw):
    return cls(_dcfg(**kw), EnvSpec((n_obs,), "discrete", n_actions=n_actions, time_limit=100))


def _rollout(ag, steps=60, n_obs=4, seed=0):
    """A fixed observation / reward stream with terminations and truncations, through the
    agent's own action choice.  Returns the final state, the actions and |delta_q|."""
    st = ag.init(jax.random.PRNGKey(seed))
    obs = jax.random.normal(jax.random.PRNGKey(seed + 1), (steps + 2, n_obs))
    rew = jax.random.normal(jax.random.PRNGKey(seed + 2), (steps,))
    st, s = ag.reset_obs(st, obs[0])
    st, a = ag.act(st, s, jax.random.PRNGKey(seed + 3))
    update = jax.jit(ag.update)
    actions, deltas, infos = [int(a)], [], []
    for i in range(steps):
        term, trunc = jnp.asarray(i % 9 == 8), jnp.asarray(i % 14 == 13)
        st, s2, r = ag.observe(st, obs[i + 1], rew[i], term, trunc)
        st, a2, info = update(st, s, a, r, s2, term, trunc, jax.random.PRNGKey(100 + i))
        deltas.append(float(info["abs_td"]))
        infos.append(info)
        s, a = s2, a2
        if bool(term) or bool(trunc):
            st, s = ag.reset_obs(st, obs[i + 1])
            st, a = ag.act(st, s, jax.random.PRNGKey(200 + i))
        actions.append(int(a))
    return st, np.asarray(actions), np.asarray(deltas), infos


# ---- the control: directed_fraction = 0 is stream_q ---------------------------------


@pytest.mark.parametrize("explore_score", ["u", "b"])
def test_directed_fraction_zero_reproduces_stream_sarsa_exactly(explore_score):
    """The method's control.  With eta = 0 the actions, q's TD errors, q's parameters and
    trace, the reward scaler and the observation normaliser are bit-identical to stream_q
    with the SARSA backup, through the epsilon schedule, terminations and truncations,
    although the count and the u learner are running."""
    spec = EnvSpec((4,), "discrete", n_actions=3, time_limit=100)
    kw = dict(epsilon_start=1.0, epsilon_end=0.05, exploration_fraction=0.2)
    base, a0, d0, _ = _rollout(make_agent("stream_q", _dcfg(**kw), spec))
    st, a1, d1, _ = _rollout(make_agent("directed_sarsa", _dcfg(directed_fraction=0.0, explore_score=explore_score, **kw), spec))
    np.testing.assert_array_equal(a0, a1)
    np.testing.assert_array_equal(d0, d1)
    assert len(set(a0.tolist())) == 3
    for name in ("q", "q_opt", "rew_scale", "obs_norm", "t"):
        for x, y in zip(leaves(base[name]), leaves(st[name])):
            np.testing.assert_array_equal(x, y)
    fresh = make_agent("directed_sarsa", _dcfg(), spec).init(jax.random.PRNGKey(0))
    assert not np.allclose(st["count"], fresh["count"]) and float(jnp.abs(st["u"]["w"]).sum()) > 0


def test_directed_changes_behaviour_only_in_the_epsilon_branch():
    """eta = 1 differs from stream_q while epsilon is large, and the two choose the same
    action from the same state once epsilon = 0 (the greedy branch is a plain argmax q)."""
    spec = EnvSpec((4,), "discrete", n_actions=3, time_limit=100)
    kw = dict(epsilon_start=1.0, epsilon_end=1.0)
    _, a0, _, _ = _rollout(make_agent("stream_q", _dcfg(**kw), spec))
    _, a1, _, infos = _rollout(make_agent("directed_sarsa", _dcfg(**kw), spec))
    assert (a0 != a1).mean() > 0.2
    assert all(float(i["directed"]) == 1.0 for i in infos)
    ag = _directed(epsilon_start=0.0, epsilon_end=0.0)
    st = ag.init(jax.random.PRNGKey(0))
    st = dict(st, u={"w": 5.0 * jax.random.normal(jax.random.PRNGKey(1), st["u"]["w"].shape)})
    for i in range(20):
        o = jax.random.normal(jax.random.PRNGKey(10 + i), (4,))
        st2, a = ag.act(st, o, jax.random.PRNGKey(50 + i))
        assert int(a) == int(jnp.argmax(ag.q(st["q"], o))) and float(st2["directed"]) == 0.0


@pytest.mark.parametrize("score", ["u", "b"])
def test_exploratory_action_maximises_the_score(score):
    ag = _directed(epsilon_start=1.0, epsilon_end=1.0, explore_score=score)
    st = ag.init(jax.random.PRNGKey(0))
    st = dict(st, u={"w": jax.random.normal(jax.random.PRNGKey(1), st["u"]["w"].shape)})
    obs = jax.random.normal(jax.random.PRNGKey(2), (30, 4))
    for i in range(10):                              # make the counts differ between actions
        st, _ = ag.next_action(st, ag_transition(obs[i], i % 2, obs[i + 1]), jax.random.PRNGKey(i))
    picks = set()
    for i in range(10, 30):
        _, a = ag.act(st, obs[i], jax.random.PRNGKey(70 + i))
        sc = ag.u(st["u"], obs[i]) if score == "u" else ag.bonus(st, obs[i])
        assert int(a) == int(jnp.argmax(sc))
        picks.add(int(a))
    assert len(picks) >= 2 if score == "u" else picks == {2}     # b: the never-tried action


def test_fresh_u_is_flat_so_first_directed_actions_are_uniform():
    ag = _directed(epsilon_start=1.0, epsilon_end=1.0)
    st = ag.init(jax.random.PRNGKey(0))
    o = jnp.asarray([0.3, -0.2, 0.5, 0.1])
    np.testing.assert_array_equal(ag.u(st["u"], o), np.full(3, ag.u_init, np.float32))
    picks = np.asarray(jax.vmap(lambda k: ag.act(st, o, k)[1])(jax.random.split(jax.random.PRNGKey(1), 300)))
    assert all(60 < (picks == a).sum() < 140 for a in range(3))


def test_partial_directed_fraction_mixes_uniform_and_directed():
    ag = _directed(epsilon_start=1.0, epsilon_end=1.0, directed_fraction=0.5)
    st = ag.init(jax.random.PRNGKey(0))
    w = jnp.zeros_like(st["u"]["w"])
    o = jnp.asarray([0.3, -0.2, 0.5, 0.1])
    st = dict(st, u={"w": w.at[1].set(4.0 * ag.psi(o))})          # u(o, 1) is the clear maximum
    sts, picks = jax.vmap(lambda k: ag.act(st, o, k))(jax.random.split(jax.random.PRNGKey(1), 600))
    picks, directed = np.asarray(picks), np.asarray(sts["directed"])
    assert 0.4 < directed.mean() < 0.6
    assert (picks[directed == 1.0] == 1).all()
    assert len(set(picks[directed == 0.0].tolist())) == 3


# ---- the fixed features and the count -----------------------------------------------


def test_rff_features_are_fixed_unit_norm_and_independent_of_the_agent_seed():
    ag = _directed(rff_dim=32)
    obs = jax.random.normal(jax.random.PRNGKey(0), (20, 4))
    np.testing.assert_allclose(jnp.linalg.norm(jax.vmap(ag.psi)(obs), axis=1), 1.0, rtol=1e-5)
    W, c = DS.rff_matrix(32, 4, 1.0, 0)
    np.testing.assert_allclose(ag.W, W, rtol=1e-6)
    np.testing.assert_allclose(ag.c0, c, rtol=1e-6)
    assert abs(W.std() - 0.5) < 0.08 and 0.0 <= c.min() and c.max() < 2 * np.pi     # N(0, 1/(l^2 d_o))
    np.testing.assert_allclose(DS.rff_matrix(32, 4, 2.0, 0)[0], W / 2.0, rtol=1e-12)
    assert not np.allclose(DS.rff_matrix(32, 4, 1.0, 1)[0], W)
    # nothing about psi is in the learner state, so no update can move it
    st, *_ = _rollout(ag, steps=20)
    assert set(st["u"]) == {"w"} and "W" not in st and st["count"].shape == (3, 32, 32)
    np.testing.assert_array_equal(ag.psi(obs[0]), _directed(rff_dim=32).psi(obs[0]))


class OneHotPsi(DirectedSarsa):
    """One-hot observations pass through unchanged, so the count is a table."""

    def make_features(self, d_obs):
        self.rff_dim = d_obs
        return np.eye(d_obs), np.zeros(d_obs)

    def psi(self, obs):
        return jnp.asarray(obs, self.dtype).reshape(-1)


def test_directed_tabular_bonus_is_inverse_sqrt_count():
    n_states, n_actions, lam0 = 5, 3, 2.0
    ag = _directed(n_states, n_actions, cls=OneHotPsi, lam0=lam0, normalize_obs=False, reward_scaling=None)
    st = ag.init(jax.random.PRNGKey(0))
    rng = np.random.default_rng(0)
    counts, eye = np.zeros((n_states, n_actions)), jnp.eye(n_states)
    for i in range(50):
        s, a = int(rng.integers(n_states)), int(rng.integers(n_actions))
        st, _, info = ag.update(st, eye[s], a, 0.0, eye[int(rng.integers(n_states))], F, F, jax.random.PRNGKey(i))
        np.testing.assert_allclose(float(info["bonus"]), 1.0 / np.sqrt(lam0 + counts[s, a]), rtol=1e-5)
        counts[s, a] += 1        # the bonus paid for a visit is read before the visit is counted
    for s in range(n_states):
        np.testing.assert_allclose(ag.bonus(st, eye[s]), 1.0 / np.sqrt(lam0 + counts[s]), rtol=1e-5)


def test_fixed_feature_bonus_separates_visited_from_distant_observations():
    """The property the last-layer statistic lacked: after visits around one point the
    bonus there is far below the bonus at a distant observation, for the action that was
    taken only."""
    ag = _directed(rff_dim=64, n_actions=2)
    st = ag.init(jax.random.PRNGKey(0))
    centre = jnp.asarray([0.5, -0.5, 0.2, 0.0])
    near = centre + 0.05 * jax.random.normal(jax.random.PRNGKey(1), (200, 4))
    for i in range(200):
        st, _ = ag.next_action(st, ag_transition(near[i], 0, near[i]), jax.random.PRNGKey(i))
    far = centre + jnp.asarray([4.0, 3.0, -4.0, 5.0])
    b_near, b_far = np.asarray(ag.bonus(st, centre)), np.asarray(ag.bonus(st, far))
    assert b_near[0] < 0.12 and b_far[0] > 4 * b_near[0]
    np.testing.assert_allclose([b_near[1], b_far[1]], 1.0, rtol=1e-5)      # untried action: 1/sqrt(lam0)


# ---- the u learner --------------------------------------------------------------------


class ScriptedDirected(DirectedSarsa):
    def act(self, state, obs, key):
        st, _ = super().act(state, obs, key)
        return st, (st["t"] * 7 // 3) % self.spec.n_actions


class ScriptedQ(StreamQ):
    def act(self, state, obs, key):
        st, _ = super().act(state, obs, key)
        return st, (st["t"] * 7 // 3) % self.spec.n_actions


@pytest.mark.parametrize("variant", [dict(), dict(u_lr=0.4, u_lamda=0.5), dict(explore_score="b", lam0=0.1)])
def test_u_and_the_count_never_touch_q_or_the_reward_scaler(variant):
    """On a fixed transition stream (scripted actions, so eta = 1 cannot change the data)
    q's TD errors, parameters and trace and both normalisers equal stream_q's exactly."""
    spec = EnvSpec((4,), "discrete", n_actions=3, time_limit=100)
    base, a0, d0, _ = _rollout(ScriptedQ(_dcfg(), spec))
    st, a1, d1, _ = _rollout(ScriptedDirected(_dcfg(**variant), spec))
    np.testing.assert_array_equal(a0, a1)
    np.testing.assert_array_equal(d0, d1)
    for name in ("q", "q_opt", "rew_scale", "obs_norm"):
        for x, y in zip(leaves(base[name]), leaves(st[name])):
            np.testing.assert_array_equal(x, y)
    assert float(jnp.abs(st["u"]["w"]).sum()) > 0


def test_u_update_matches_a_numpy_port_and_its_trace_resets_only_at_an_episode_end():
    """Linear on-policy TD(lambda) for u, step by step against NumPy: unit-scaled bonus,
    target on the executed next action, accumulating trace, plain step size; epsilon = 1 so
    every action is exploratory, which must not cut the trace."""
    gu, lu, lr, lam0, A = 0.9, 0.7, 0.2, 2.0, 3
    ag = _directed(n_actions=A, gamma_u=gu, u_lamda=lu, u_lr=lr, lam0=lam0, u_init=1.0,
                   epsilon_start=1.0, epsilon_end=1.0, normalize_obs=False, reward_scaling=None)
    st = ag.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (20, 4))
    D = ag.rff_dim
    w, z = np.zeros((A, D)), np.zeros((A, D))
    Linv = np.stack([np.eye(D) / lam0] * A)
    st, a = ag.act(st, obs[0], jax.random.PRNGKey(2))
    for i in range(16):
        term, trunc = i == 6, i == 11
        st, a2, info = ag.update(st, obs[i], a, 0.3, obs[i + 1], jnp.asarray(term), jnp.asarray(trunc), jax.random.PRNGKey(10 + i))
        a, a2 = int(a), int(a2)
        x, x2 = np.asarray(ag.psi(obs[i]), np.float64), np.asarray(ag.psi(obs[i + 1]), np.float64)
        b = np.sqrt(x @ Linv[a] @ x)
        Linv[a] = np.linalg.inv(np.linalg.inv(Linv[a]) + np.outer(x, x))
        cont = 0.0 if term else 1.0                       # bootstrap_on_truncation is the default
        delta = (1 - gu) * np.sqrt(lam0) * b + gu * cont * (1.0 + w[a2] @ x2) - (1.0 + w[a] @ x)
        z = gu * lu * z
        z[a] += x
        w = w + lr * delta * z
        np.testing.assert_allclose(float(info["bonus"]), b, rtol=1e-4)
        np.testing.assert_allclose(float(info["abs_td_u"]), abs(delta), rtol=1e-3, atol=1e-6)
        np.testing.assert_allclose(st["u"]["w"], w, rtol=2e-3, atol=2e-6)
        if term or trunc:
            z = np.zeros_like(z)
            assert float(jnp.abs(st["u_opt"].z["w"]).sum()) == 0.0
        else:
            assert float(jnp.abs(st["u_opt"].z["w"]).sum()) > 0
            np.testing.assert_allclose(st["u_opt"].z["w"], z, rtol=2e-3, atol=2e-6)
        a = a2


def test_u_stays_in_the_unit_interval_and_decays_where_visited():
    """With the (1 - gamma_u) sqrt(lam0) scale u starts at its maximum 1 and falls towards 0
    on a repeatedly visited pair, and it stays at 1 for an action that is never tried."""
    ag = _directed(n_actions=2, cls=ScriptedDirected, normalize_obs=False, reward_scaling=None)
    ag.act = lambda state, obs, key: (dict(state, t=state["t"] + 1), jnp.asarray(0, jnp.int32))
    st = ag.init(jax.random.PRNGKey(0))
    o = jnp.asarray([0.3, -0.2, 0.5, 0.1])
    update = jax.jit(ag.update)
    us = []
    for i in range(400):
        st, _, info = update(st, o, 0, 0.0, o, F, F, jax.random.PRNGKey(i))
        us.append(float(info["u_value"]))
    assert us[0] == 1.0 and max(us) <= 1.0 + 1e-6 and min(us) > -0.05
    assert us[-1] < 0.25 and us[-1] < us[100] < us[10]
    assert float(ag.u(st["u"], o)[1]) == 1.0


# ---- structure, presets, deep networks ------------------------------------------------


def test_directed_configuration_is_checked_and_sarsa_is_forced():
    ag = _directed(backup="max", trace_cut="after")
    assert ag.backup == "sampled" and ag.trace_cut == "none" and ag.act_first
    assert float(ag.eta) == 1.0 and ag.explore_score == "u" and float(ag.u_lamda) == 0.8
    with pytest.raises(ValueError):
        _directed(explore_score="q")
    with pytest.raises(ValueError):
        _directed(directed_fraction=1.5)
    with pytest.raises(ValueError):
        _directed(u_lr=0.5)                       # above 2 (1 - 0.99 * 0.8) = 0.416
    _directed(u_lr=0.4)
    spec = EnvSpec((4,), "discrete", n_actions=2, time_limit=100)
    a = make_agent("directed_sarsa", dict(total_steps=1000, hidden=[16, 16]), spec).init(jax.random.PRNGKey(3))
    b = make_agent("stream_q", dict(total_steps=1000, hidden=[16, 16]), spec).init(jax.random.PRNGKey(3))
    for x, y in zip(leaves(a["q"]), leaves(b["q"])):
        np.testing.assert_array_equal(x, y)


def test_directed_presets_are_stream_sarsa_2026_plus_the_listed_keys():
    """The matched control is exact only if the preset changes nothing else."""
    added = {"directed_fraction", "explore_score", "rff_dim", "rff_lengthscale", "rff_seed", "lam0",
             "gamma_u", "u_lr", "u_init"}
    base, main, local = (load_preset(n) for n in ("stream_sarsa_2026", "directed_sarsa", "directed_sarsa_local"))
    for p in (main, local):
        assert p["agent"] == "directed_sarsa" and p["suites"] == base["suites"]
        assert set(p["common"]) - set(base["common"]) == added
        assert {k: v for k, v in p["common"].items() if k not in added} == base["common"]
    assert main["common"]["directed_fraction"] == 1.0 and main["common"]["explore_score"] == "u"
    assert {k for k in added if main["common"][k] != local["common"][k]} == {"explore_score"}
    assert local["common"]["explore_score"] == "b"
    # the predecessor's preset is kept as the epsilon = 0 diagnostic, with unchanged settings
    old = load_preset("optimistic_sarsa")
    assert old["agent"] == "optimistic_sarsa" and old["common"]["arm"] == "full"
    assert "epsilon_start" not in old["common"]


def test_optimistic_greedy_arm_with_the_schedule_is_stream_sarsa():
    """The screen's confound, as a test: the predecessor differs from stream_sarsa_2026 in
    epsilon = 0 and the u head only.  Its `greedy` arm (no bonus in the argmax) with the
    baseline's epsilon schedule restored gives the baseline's q learner on the same stream."""
    spec = EnvSpec((4,), "discrete", n_actions=3, time_limit=100)
    kw = dict(epsilon_start=1.0, epsilon_end=0.05, exploration_fraction=0.2)
    base, a0, d0, _ = _rollout(make_agent("stream_q", _dcfg(**kw), spec))
    cfg = {k: v for k, v in _dcfg(arm="greedy", **kw).items() if k not in SARSA}
    st, a1, d1, _ = _rollout(make_agent("optimistic_sarsa", cfg, spec))
    np.testing.assert_array_equal(a0, a1)
    np.testing.assert_allclose(d0, d1, rtol=1e-6)
    for x, y in zip(leaves(base["q"]), leaves(st["q"])):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("obs_shape,arch,kw", [
    ((5,), "mlp", {}), ((5,), "mlp", {"explore_score": "b"}), ((5,), "mlp", {"directed_fraction": 0.25}),
    ((10, 10, 4), "minatar_cnn", {}),
])
def test_directed_vmapped_jitted_steps_are_finite_and_log_diagnostics(obs_shape, arch, kw):
    spec = EnvSpec(obs_shape, "discrete", n_actions=3, time_limit=100)
    ag = make_agent("directed_sarsa", dict(total_steps=100, hidden=[16], arch=arch, rff_dim=16, **kw), spec)
    n = 3
    st = jax.vmap(ag.init)(jax.random.split(jax.random.PRNGKey(0), n))
    obs = jax.random.normal(jax.random.PRNGKey(1), (40, n, *obs_shape))
    st, s = jax.vmap(ag.reset_obs)(st, obs[0])
    st, a = jax.vmap(ag.act)(st, s, jax.random.split(jax.random.PRNGKey(2), n))
    observe, update = jax.jit(jax.vmap(ag.observe)), jax.jit(jax.vmap(ag.update))
    for i in range(30):
        term = jnp.full((n,), i % 10 == 9)
        st, s2, r = observe(st, obs[i + 1], jnp.ones(n), term, jnp.zeros(n, bool))
        st, a, info = update(st, s, a, r, s2, term, jnp.zeros(n, bool), jax.random.split(jax.random.PRNGKey(3 + i), n))
        s = s2
    for k in ("bonus", "u_value", "directed", "abs_td", "abs_td_u"):
        assert np.all(np.isfinite(np.asarray(info[k]))), k
    assert np.all(np.asarray(info["bonus"]) > 0) and np.all(np.asarray(info["bonus"]) <= 1.0 + 1e-5)
    assert all(np.all(np.isfinite(np.asarray(x))) for x in leaves(st))
