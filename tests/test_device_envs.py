"""Regression checks for a GPU-only runner, functional transitions and checkpoint resume."""
import json

import jax
import numpy as np
import pytest

from usrl.envs import infer_suite
from usrl.tasks import ALIASES, canonical_id, source_id
from usrl.envs.device import make_device_env


@pytest.mark.parametrize("name", ["CartPole-v1","MountainCar-v0","Acrobot-v1"])
def test_classic_final_observation(name):
    import gymnasium as gym
    task = canonical_id(name)
    env = make_device_env(task, infer_suite(task))
    ref = gym.make(name)
    key = jax.random.PRNGKey(7)
    _, raw = env.reset(key)
    ref.reset(seed=7)
    ref.unwrapped.state = np.array(raw)
    expected, reward, term, _, _ = ref.step(1)
    obs, _, actual_reward, actual_term, _ = jax.jit(env.step)(raw, 1, key)
    np.testing.assert_allclose(obs, expected, atol=1e-5)
    assert reward == actual_reward and term == actual_term
    ref.close()


def test_catalog_preserves_distinct_names():
    assert len(set(ALIASES.values())) == len(ALIASES)
    for reference, device in ALIASES.items():
        assert infer_suite(reference) == infer_suite(device)
        assert canonical_id(reference) == device and source_id(device) == reference
    with pytest.raises(ValueError, match="No GPU environment"):
        canonical_id("dmc:dog-run")


def test_checkpoint_compatibility_across_fusion_defaults():
    from usrl.runner import _learner_signature

    old = {"agent_cfg": {"gamma": 0.99}, "seeds": [0]}
    new = {**old, "agent_cfg": {"gamma": 0.99, "gradient_barrier": "pi"}}
    assert _learner_signature(old) == _learner_signature(new)
    assert new["agent_cfg"]["gradient_barrier"] == "pi"
    assert _learner_signature(old) != _learner_signature({**new, "seeds": [1]})
    assert _learner_signature(old) != _learner_signature({**new, "agent_cfg": {"gamma": 0.9}})


def test_device_checkpoint_continues_mid_episode(tmp_path, gpu):
    from usrl.runner import run
    options = dict(total_steps=19, log_interval=8, checkpoint_interval=7,
                   overrides=["env.max_episode_steps=4"], out_dir=str(tmp_path), verbose=False)
    out = run("random", "CartPole-v1", [3, 8], **options)
    # Resume from 14 with two in-flight episodes and six pending diagnostic steps.
    files = ["episodes.csv","diagnostics.csv"]
    before = [(out/f).read_bytes() for f in files]
    run("random", "CartPole-v1", [3, 8], resume=True, **options)
    assert before == [(out/f).read_bytes() for f in files]
    assert json.loads((out/"status.json").read_text())["finished"]


def test_envpool_restore_replays_seeded_pixels():
    pytest.importorskip("envpool")
    from usrl.envs.envpool_atari import EnvPoolAtari

    first = EnvPoolAtari("EnvPool/Pong-v5", [3, 9], max_episode_steps=7)
    resumed = EnvPoolAtari("EnvPool/Pong-v5", [3, 9], max_episode_steps=7)
    try:
        first.initial()
        first.record_actions = True
        rng = np.random.default_rng(4)
        for _ in range(11):
            actions = rng.integers(first.spec.n_actions, size=2, dtype=np.int32)
            _, _, term, trunc = first._step(actions)
            if (term | trunc).any():
                first._reset_done(term | trunc)
        resumed.restore(first.history, 11)
        for _ in range(2):
            actions = rng.integers(first.spec.n_actions, size=2, dtype=np.int32)
            for a, b in zip(first._step(actions), resumed._step(actions)):
                np.testing.assert_array_equal(a, b)
    finally:
        first.pool.close()
        resumed.pool.close()


def test_runner_requires_gpu(monkeypatch, tmp_path):
    from usrl.runner import run

    def unavailable(backend):
        assert backend == "gpu"
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(jax, "devices", unavailable)
    with pytest.raises(RuntimeError, match="requires a JAX GPU"):
        run("random", "CartPole-v1", [0], total_steps=1, out_dir=str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_cpu_device_trains_and_resumes_without_gpu(tmp_path):
    from usrl.runner import run

    def train(name, **kw):
        return run("stream_q_2026", "CartPole-v1", [0, 1], total_steps=600, out_dir=str(tmp_path), run_name=name,
                   log_interval=200, verbose=False, device="cpu", **kw)

    whole = train("whole")
    config = json.loads((whole / "config.json").read_text())
    assert config["environment_device"] == "cpu"
    assert json.loads((whole / "status.json").read_text())["finished"]
    part = train("part", checkpoint_interval=400)
    with (part / "episodes.csv").open("a") as f:
        f.write("stray row\n")   # written after the last checkpoint, then lost
    train("part", checkpoint_interval=400, resume=True)
    for name in ("episodes.csv", "diagnostics.csv"):
        assert (part / name).read_bytes() == (whole / name).read_bytes()


def test_unknown_device_is_refused(tmp_path):
    from usrl.runner import run
    with pytest.raises(ValueError, match="device must be"):
        run("random", "CartPole-v1", [0], total_steps=1, out_dir=str(tmp_path), device="tpu")
