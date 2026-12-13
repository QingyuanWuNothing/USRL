"""Several hyperparameter configurations in one compiled program."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from usrl.agents import make_agent
from usrl.config import split_variants, with_values
from usrl.device_loop import kernels
from usrl.envs.device import make_device_env
from usrl.runner import resolve_run
from usrl.slurm import batch, expand, job_command


def test_split_variants_finds_float_differences():
    base = {"agent": {"lamda": 0.8, "opt": {"lr": 1.0}, "hidden": 32}, "x64": False}
    other = with_values(base, [("agent", "lamda"), ("agent", "opt", "lr")], [0.5, 2.0])
    assert base["agent"]["opt"]["lr"] == 1.0   # the original is not modified
    paths, table = split_variants([base, other])
    assert paths == [("agent", "lamda"), ("agent", "opt", "lr")]
    assert table == [[0.8, 1.0], [0.5, 2.0]]
    assert split_variants([base, base]) == ([], [[], []])


@pytest.mark.parametrize("path, value", [(("agent", "hidden"), 64), (("x64",), True), (("agent", "lamda"), 0.0),
                                         (("agent", "lamda"), "auto")])
def test_split_variants_refuses_structural_differences(path, value):
    base = {"agent": {"lamda": 0.8, "hidden": 32}, "x64": False}
    with pytest.raises(ValueError, match="cannot vary inside one job"):
        split_variants([base, with_values(base, [path], [value])])


def _carry(method, overrides, seeds, steps, variants=None):
    _, env_id, suite, r = resolve_run(method, "CartPole-v1", None, overrides)
    env = make_device_env(env_id, suite, **r["env"])
    cfg = dict(r["agent"], total_steps=1000, x64=False)
    agent = make_agent(r["agent_name"], cfg, env.spec)
    lane_values = None
    if variants:
        paths, table = variants
        build = lambda row: make_agent(r["agent_name"], with_values(cfg, paths, list(row)), env.spec)
        lane_values = (build, jnp.repeat(jnp.asarray(table, dtype=agent.dtype), len(seeds), axis=0))
        seeds = seeds * len(table)
    initialize, block, _ = kernels(agent, env, lane_values)
    carry, result, _ = block(initialize(jnp.asarray(seeds, dtype=jnp.uint32)), jnp.int32(0), steps)
    return jax.device_get((carry[0], result))


@pytest.mark.parametrize("method", ["stream_q_2026", "stream_ac_2026"])
def test_batched_variants_match_separate_runs(method):
    seeds, steps = [0, 1], 300
    paths, table = [("lamda",), ("gamma",)], [[0.8, 0.99], [0.5, 0.95]]
    state, (done, scores, *_) = _carry(method, [], seeds, steps, (paths, table))
    for i, (lamda, gamma) in enumerate(table):
        lanes = slice(i * len(seeds), (i + 1) * len(seeds))
        ref_state, (ref_done, ref_scores, *_) = _carry(method, [f"agent.lamda={lamda}", f"agent.gamma={gamma}"], seeds, steps)
        np.testing.assert_array_equal(done[:, lanes], ref_done)
        np.testing.assert_allclose(scores[:, lanes], ref_scores, rtol=1e-4)
        for a, b in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(ref_state)):
            np.testing.assert_allclose(a[lanes], b, rtol=2e-3, atol=1e-5)
    assert not np.array_equal(done[:, :2], done[:, 2:])   # the two settings really differ


def test_sweep_batches_compatible_configurations():
    sweep = {"methods": ["stream_q_2026"], "envs": ["CartPole-v1"], "seeds": "0-3", "seeds_per_job": 2,
             "grid": {"agent.lamda": [0.5, 0.8, 0.9], "agent.hidden_size": [32, 64]}}
    jobs = expand(sweep)
    assert batch(sweep, jobs) == jobs   # default: one configuration per job
    merged = batch(dict(sweep, configs_per_job=2), jobs)
    sizes = [len(j.get("variants", [0])) for j in merged]
    assert sorted(sizes) == [1] * 4 + [2] * 4   # per hidden size and seed group: 3 lamdas -> 2 + 1
    names = [v["run_name"] for j in merged for v in j.get("variants", [j])]
    assert sorted(names) == sorted(j["run_name"] for j in jobs)   # every run is in exactly one job
    for job in merged:
        if "variants" in job:
            assert len({tuple(o for o in v["overrides"] if "hidden_size" in o) for v in job["variants"]}) == 1
            assert "--variants" in job_command(sweep, job) and "--run-name" not in job_command(sweep, job)
