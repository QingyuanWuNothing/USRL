"""Optimistic uncut SARSA(lambda) (usrl/agents/optimistic_sarsa.py): the count statistic,
the on-policy / uncut-trace structure, the separation of the bonus from q, and a tabular
DeepSea-style chain run through the real agent with one-hot features."""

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
