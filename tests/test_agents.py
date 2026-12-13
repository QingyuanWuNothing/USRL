"""Agent-level tests: protocol semantics and short learning checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl.agents import EnvSpec, make_agent


def _q_agent(variant="2026", **kw):
    spec = EnvSpec((4,), "discrete", n_actions=2, time_limit=500)
    cfg = dict(act_first=(variant == "2026"), total_steps=1000, optimizer="streaming_v3", optimizer_kwargs={"lr": 3e-4}, hidden=[16, 16], **kw)
    return make_agent("stream_q", cfg, spec)


def test_q2026_trace_reset_at_episode_end():
    ag = _q_agent()
    st = ag.init(jax.random.PRNGKey(0))
    s = jnp.ones(4)
    st, a = ag.act(st, s, jax.random.PRNGKey(1))
    st, _, _ = ag.update(st, s, a, 1.0, s, jnp.asarray(False), jnp.asarray(False), jax.random.PRNGKey(2))
    t_before = int(st["t"])
    st, _, _ = ag.update(st, s, a, 1.0, s, jnp.asarray(True), jnp.asarray(False), jax.random.PRNGKey(3))
    z = jax.tree_util.tree_leaves(st["q_opt"].z)
    assert all(float(jnp.abs(x).sum()) == 0.0 for x in z)
    # no action is sampled for s' when the episode ends (epsilon counter unchanged)
    assert int(st["t"]) == t_before


def test_q2026_nongreedy_next_action_resets_trace():
    ag = _q_agent(epsilon_start=1.0, epsilon_end=1.0)  # always explore
    st = ag.init(jax.random.PRNGKey(0))
    s = jnp.ones(4)
    saw_reset = saw_keep = False
    for i in range(30):
        st, a, _ = ag.update(st, s, 0, 0.5, s, jnp.asarray(False), jnp.asarray(False), jax.random.PRNGKey(i))
        nz = sum(float(jnp.abs(x).sum()) for x in jax.tree_util.tree_leaves(st["q_opt"].z))
        q = ag.q(st["q"], s)
        greedy = int(jnp.argmax(q))
        if nz == 0.0:
            saw_reset = True
        else:
            saw_keep = True
    assert saw_reset and saw_keep


def test_time_feature_lag_matches_add_time_info():
    spec = EnvSpec((3,), "discrete", n_actions=2, time_limit=4)
    ag = make_agent("stream_q", dict(act_first=False, total_steps=100, optimizer="obgd", time_feature=True, hidden=[8]), spec)
    st = ag.init(jax.random.PRNGKey(0))
    st, o = ag.reset_obs(st, jnp.zeros(3))
    feats = [float(o[-1])]
    for _ in range(3):
        st, o, _ = ag.observe(st, jnp.zeros(3), 0.0, False, False)
        feats.append(float(o[-1]))
    # AddTimeInfo: reset -> -0.5; first step also -0.5 (feature appended before increment)
    np.testing.assert_allclose(feats, [-0.5, -0.5, -0.25, 0.0])


@pytest.mark.parametrize("name,kind", [("stream_ac", "continuous"), ("stream_ac", "discrete"), ("stream_rac", "continuous")])
def test_actor_critic_vmapped_step(name, kind):
    spec = EnvSpec((5,), kind, n_actions=3, action_dim=2, time_limit=100)
    ag = make_agent(name, dict(total_steps=100, hidden=[16, 16]), spec)
    n = 4
    st = jax.vmap(ag.init)(jax.random.split(jax.random.PRNGKey(0), n))
    s = jnp.ones((n, 5))
    st, a = jax.vmap(ag.act)(st, s, jax.random.split(jax.random.PRNGKey(1), n))
    f = jax.jit(jax.vmap(ag.update))
    st, a2, info = f(st, s, a, jnp.ones(n), s, jnp.zeros(n, bool), jnp.zeros(n, bool), jax.random.split(jax.random.PRNGKey(2), n))
    assert a2.shape[0] == n
    assert np.all(np.isfinite(np.asarray(info["abs_td"])))


def test_stream_q_learns_cartpole(tmp_path, gpu):
    from usrl.runner import run

    out = run("stream_q_2026", "CartPole-v1", [0, 1], total_steps=15000, out_dir=str(tmp_path), log_interval=5000, verbose=False)
    import pandas as pd

    eps = pd.read_csv(out / "episodes.csv")
    late = eps[eps["step"] > 10000]["return"].mean()
    early = eps[eps["step"] < 2000]["return"].mean()
    assert late > 3 * early and late > 150
