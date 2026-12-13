"""Tests for the batch-RL baselines (DQN1 / SAC1 / PPO1), their building blocks,
divergence handling, random-search sweeps and best-configuration selection."""

import json

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from usrl import normalizers as N
from usrl.agents import EnvSpec, make_agent
from usrl.agents.baselines import adam_init, adam_update, clip_by_global_norm, replay_add, replay_init, replay_sample
from usrl.analysis.metrics import normalize, run_scores, select_best_config
from usrl.slurm import expand, search_configs

F, T = jnp.asarray(False), jnp.asarray(True)


# ---------------------------------------------------------------- building blocks
@pytest.mark.parametrize("b1", [0.9, 0.0])
def test_adam_matches_torch_formula(b1):
    rng = np.random.default_rng(0)
    p = rng.normal(size=5)
    m = np.zeros(5)
    v = np.zeros(5)
    jp = {"w": jnp.asarray(p, jnp.float32)}
    st = adam_init(jp)
    lr, b2, eps = 1e-2, 0.999, 1e-8
    for k in range(1, 6):
        g = rng.normal(size=5)
        # torch.optim.Adam (amsgrad=False, maximize=False)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        denom = np.sqrt(v) / np.sqrt(1 - b2**k) + eps
        p = p - lr / (1 - b1**k) * m / denom
        jp, st = adam_update(st, jp, {"w": jnp.asarray(g, jnp.float32)}, lr, b1, b2, eps)
    np.testing.assert_allclose(np.asarray(jp["w"]), p, rtol=1e-5, atol=1e-6)


def test_clip_by_global_norm():
    g = {"a": jnp.array([3.0, 0.0]), "b": jnp.array([4.0])}
    c, n = clip_by_global_norm(g, 0.5)
    assert float(n) == pytest.approx(5.0)
    assert float(jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(c)))) == pytest.approx(0.5, rel=1e-5)
    c2, _ = clip_by_global_norm(g, 10.0)
    np.testing.assert_allclose(np.asarray(c2["a"]), [3.0, 0.0])


def test_gym_obs_norm_matches_gymnasium():
    from gymnasium.wrappers.utils import RunningMeanStd

    ref = RunningMeanStd(shape=(3,))
    st = N.rms_init((3,), jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.normal(2.0, 3.0, size=3)
        ref.update(x[None])
        expected = (x - ref.mean) / np.sqrt(ref.var + 1e-8)
        st, got = N.gym_obs_norm_step(st, jnp.asarray(x))
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-4, atol=1e-5)


class _Scripted(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (1,))
    action_space = gym.spaces.Discrete(2)

    def __init__(self, rewards, terms, truncs):
        self.r, self.te, self.tr, self.i = rewards, terms, truncs, 0

    def reset(self, seed=None, options=None):
        return np.zeros(1, np.float32), {}

    def step(self, a):
        i = self.i
        self.i += 1
        return np.zeros(1, np.float32), self.r[i], self.te[i], self.tr[i], {}


def test_gym_reward_norm_matches_gymnasium():
    rng = np.random.default_rng(2)
    n = 40
    rewards = rng.normal(size=n)
    terms = rng.random(n) < 0.1
    truncs = rng.random(n) < 0.1
    env = gym.wrappers.NormalizeReward(_Scripted(rewards, terms, truncs), gamma=0.99)
    env.reset()
    st = N.gym_reward_init()
    for i in range(n):
        _, expected, *_ = env.step(0)
        st, got = N.gym_reward_step(st, rewards[i], terms[i], 0.99)
        assert float(got) == pytest.approx(float(expected), rel=1e-4, abs=1e-5)


def test_replay_capacity_one_returns_latest():
    buf = replay_init(1, (2,), (), jnp.int32, jnp.float32, jnp.float32)
    for k in range(3):
        buf = replay_add(buf, jnp.full(2, k), k, float(k), jnp.full(2, k + 1), 1.0)
    obs, act, rew, nobs, cont = replay_sample(buf, jax.random.PRNGKey(0), 4)
    assert np.all(np.asarray(act) == 2) and np.all(np.asarray(rew) == 2.0)
    assert np.all(np.asarray(nobs) == 3.0)


def test_env_spec_bounds_survive_clip_action():
    from usrl.envs import VecEnv

    spec = VecEnv("Pendulum-v1", [0], "mujoco", 0).spec
    assert spec.action_low == (-2.0,) and spec.action_high == (2.0,)


# ---------------------------------------------------------------- agents
def _disc():
    return EnvSpec((4,), "discrete", n_actions=2, time_limit=500)


def _cont():
    return EnvSpec((3,), "continuous", action_dim=2, time_limit=500, action_low=(-2.0, -1.0), action_high=(2.0, 1.0))


def test_dqn_learning_starts_and_target_sync():
    ag = make_agent("dqn", dict(total_steps=1000, hidden=[8], learning_starts=1, target_update_interval=3, lr=1e-2), _disc())
    st = ag.init(jax.random.PRNGKey(0))
    s = jnp.ones(4)
    p0 = st["params"]
    for g in range(5):
        st, a, _ = ag.update(st, s, 0, 1.0, s, F, F, jax.random.PRNGKey(g))
        same = all(bool(jnp.all(x == y)) for x, y in zip(jax.tree_util.tree_leaves(p0), jax.tree_util.tree_leaves(st["params"])))
        # CleanRL: train when the zero-based step index exceeds learning_starts
        assert same == (g <= 1)
        tgt_eq = all(bool(jnp.all(x == y)) for x, y in zip(jax.tree_util.tree_leaves(st["target"]), jax.tree_util.tree_leaves(st["params"])))
        if g == 3:  # g > learning_starts and g % 3 == 0: hard copy
            assert tgt_eq
        if g in (2, 4):
            assert not tgt_eq
    assert int(st["t"]) == 5


def test_dqn_reward_sign_clipping():
    ag = make_agent("dqn", dict(total_steps=100, hidden=[8], clip_reward_sign=True), _disc())
    st = ag.init(jax.random.PRNGKey(0))
    st, _, _ = ag.update(st, jnp.ones(4), 1, 7.5, jnp.ones(4), F, F, jax.random.PRNGKey(1))
    assert float(st["buf"].rew[0]) == 1.0


def test_sac_actions_in_bounds_and_warmup():
    ag = make_agent("sac", dict(total_steps=100, hidden=[16, 16], learning_starts=3), _cont())
    st = ag.init(jax.random.PRNGKey(0))
    s = jnp.ones(3)
    lo, hi = np.array([-2.0, -1.0]), np.array([2.0, 1.0])
    for g in range(8):
        st, a, info = ag.update(st, s, jnp.zeros(2), 1.0, s, F, F, jax.random.PRNGKey(g))
        a = np.asarray(a)
        assert np.all(a >= lo) and np.all(a <= hi)
        assert all(np.isfinite(float(v)) for v in info.values())
    assert float(st["log_alpha"]) != 0.0  # entropy temperature is being tuned


def test_sac_vmapped():
    ag = make_agent("sac", dict(total_steps=100, hidden=[16, 16], buffer_size=8, batch_size=4), _cont())
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    st = jax.vmap(ag.init)(keys)
    s = jnp.ones((3, 3))
    st, a, _ = jax.jit(jax.vmap(ag.update))(st, s, jnp.zeros((3, 2)), jnp.ones(3), s, jnp.zeros(3, bool), jnp.zeros(3, bool), keys)
    assert a.shape == (3, 2)


@pytest.mark.parametrize("spec", [_disc(), _cont()])
def test_ppo1_clipping_is_inactive_with_one_epoch(spec):
    """One epoch on freshly collected data: ratio == 1 and v == v_old, so the
    clipping coefficient cannot change the update."""
    a = 1 if spec.action_kind == "discrete" else jnp.array([0.3, -0.2])
    out = []
    for clip in (0.05, 100.0):
        ag = make_agent("ppo", dict(total_steps=100, clip_coef=clip, normalize_obs=False, reward_scaling=None), spec)
        st = ag.init(jax.random.PRNGKey(0))
        s = jnp.ones(spec.obs_shape)
        st, _, _ = ag.update(st, s, a, 2.0, s * 0.5, F, F, jax.random.PRNGKey(1))
        out.append(st["params"])
    for x, y in zip(jax.tree_util.tree_leaves(out[0]), jax.tree_util.tree_leaves(out[1])):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-6)


def test_ppo_no_bootstrap_on_truncation():
    ag = make_agent("ppo", dict(total_steps=100, normalize_obs=False, reward_scaling=None), _disc())
    assert float(ag.continuation(F, T)) == 0.0


def test_ppo_lr_annealing_reaches_small_lr():
    ag = make_agent("ppo", dict(total_steps=10, normalize_obs=False, reward_scaling=None), _disc())
    st = ag.init(jax.random.PRNGKey(0))
    st = dict(st, t=jnp.asarray(9, jnp.int32))
    st2, _, _ = ag.update(st, jnp.ones(4), 0, 1.0, jnp.ones(4), F, F, jax.random.PRNGKey(1))
    d = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree_util.tree_leaves(st["params"]), jax.tree_util.tree_leaves(st2["params"])))
    # lr = 3e-4 * (1 - 9/10) = 3e-5; Adam's first step moves each parameter by at most ~lr
    assert d <= 3.1e-5


# ---------------------------------------------------------------- sweeps / analysis
def test_search_configs_defaults_first_and_deterministic():
    search = {"n": 5, "seed": 3, "defaults": [{"agent.lr": 1e-4}],
              "space": {"agent.lr": {"logu": [1e-7, 1e-3]}, "agent.k": {"choice": [500, 2000]}, "agent.b": {"u": [0.7, 0.99]}}}
    c1, c2 = search_configs(search), search_configs(search)
    assert c1 == c2 and len(c1) == 5 and c1[0] == {"agent.lr": 1e-4}
    for c in c1[1:]:
        assert 1e-7 <= c["agent.lr"] <= 1e-3 and c["agent.k"] in (500, 2000) and 0.7 <= c["agent.b"] <= 0.99


def test_expand_search_and_env_overrides(tmp_path):
    over = tmp_path / "best.yaml"
    over.write_text("dqn1:\n  CartPole-v1: ['agent.lr=0.001']\n")
    sweep = {"methods": ["dqn1"], "envs": ["CartPole-v1", "Acrobot-v1"], "seeds": "0-1", "seeds_per_job": 2,
             "search": {"n": 3, "defaults": [{"agent.adam_b1": 0.9}], "space": {"agent.adam_b1": {"u": [0.7, 0.99]}}},
             "env_overrides": str(over)}
    jobs = expand(sweep)
    assert len(jobs) == 6
    assert jobs[0]["run_name"] == "cfg00__seeds_0-1" and jobs[0]["overrides"] == ["agent.lr=0.001", "agent.adam_b1=0.9"]
    assert all("agent.lr=0.001" not in j["overrides"] for j in jobs if j["env"] == "JAX/Acrobot-v1")


def test_select_best_config_and_divergence():
    scores = pd.DataFrame({
        "method": ["m[cfg00]"] * 2 + ["m[cfg01]"] * 2 + ["m[cfg02]"] * 2,
        "env": ["e"] * 6, "suite": ["s"] * 6, "seed": [0, 1] * 3,
        "score": [1.0, 1.0, 5.0, 5.0, 9.0, 9.0],
        "diverged": [False, False, False, False, True, False],
    })
    best = select_best_config(scores)
    assert best.iloc[0]["method"] == "m[cfg01]"  # cfg02 diverged once -> -inf
    all_div = scores.assign(diverged=True)
    assert select_best_config(all_div).iloc[0]["method"] == "m[cfg00]"  # ties keep the first default


def test_diverged_runs_get_random_score():
    eps = pd.DataFrame({
        "method": ["a", "a", "random", "b"], "env": ["e"] * 4, "suite": ["s"] * 4, "seed": [0, 1, 0, 0],
        "step": [10] * 4, "return": [100.0, 100.0, 0.0, 50.0], "length": [1] * 4, "total_steps": [10] * 4,
        "diverged": [False, True, False, False],
    })
    norm = normalize(run_scores(eps))
    a = norm[norm["method"] == "a"].set_index("seed")["norm"]
    assert a[1] == 0.0 and a[0] > 0.0


def test_runner_records_divergence(tmp_path, gpu):
    from usrl.runner import run

    out = run("dqn1", "CartPole-v1", [0, 1], total_steps=300, out_dir=str(tmp_path), log_interval=100,
              overrides=["agent.lr=1.0e+30", "agent.hidden=[8]"], verbose=False)
    st = json.loads((out / "status.json").read_text())
    assert st["finished"] and set(st["diverged"]) == {"0", "1"}
