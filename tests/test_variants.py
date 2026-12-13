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


def test_sweep_separates_static_float_settings():
    from usrl.runner import run

    sweep = {"methods": ["stream_ac_2026"], "envs": ["CartPole-v1"],
             "grid": {"agent.sparsity": [0.8, 0.95]}, "configs_per_job": 2}
    jobs = expand(sweep)
    assert batch(sweep, jobs) == jobs
    variants = [{k: job[k] for k in ("run_name", "overrides")} for job in jobs]
    with pytest.raises(ValueError, match="agent.sparsity cannot vary"):
        run("stream_ac_2026", "CartPole-v1", [0], variants=variants)


@pytest.mark.parametrize("alias", ["./C", "link"])
def test_batch_rejects_directory_alias_before_mutation(tmp_path, gpu, alias):
    from usrl.runner import run

    parent = tmp_path / "stream_ac_2026" / "JAX_CartPole-v1"
    directory = parent / "C"
    directory.mkdir(parents=True)
    if alias == "link":
        (parent / alias).symlink_to(directory, target_is_directory=True)
    checkpoint = directory / "checkpoint.pkl"
    checkpoint.write_bytes(b"keep")
    variants = [{"run_name": name, "overrides": []} for name in ("C", alias)]
    with pytest.raises(ValueError, match="distinct output directories"):
        run("stream_ac_2026", "CartPole-v1", [0], total_steps=8, out_dir=tmp_path, variants=variants)
    assert list(directory.iterdir()) == [checkpoint]
    assert checkpoint.read_bytes() == b"keep"


def test_batch_replaces_checkpoints_in_all_directories(tmp_path, gpu):
    from usrl.runner import run

    def train(**kwargs):
        return run("stream_ac_2026", "CartPole-v1", [0], total_steps=16, log_interval=8,
                   checkpoint_interval=8, out_dir=tmp_path, verbose=False, **kwargs)

    dirs = [train(run_name=name) for name in ("A", "B")]
    assert all((directory / "checkpoint.pkl").is_file() for directory in dirs)
    variants = [{"run_name": name, "overrides": []} for name in ("A", "B")]
    train(variants=variants)
    assert (dirs[0] / "checkpoint.pkl").is_file()
    assert not (dirs[1] / "checkpoint.pkl").exists()
    train(variants=variants, resume=True)
    train(run_name="B", resume=True)
    reference = train(run_name="reference")
    for filename in ("episodes.csv", "diagnostics.csv"):
        assert (dirs[1] / filename).read_bytes() == (reference / filename).read_bytes()


def test_runtime_inputs_selects_usable_settings():
    from usrl.config import runtime_inputs
    resolved = resolve_run("stream_q_2026", "CartPole-v1", None, ["agent.lamda=0.5"])[3]
    paths, table = runtime_inputs(["agent.lamda", "agent.optimizer_kwargs.lr"], [resolved])
    assert paths == [("lamda",), ("optimizer_kwargs", "lr")]
    assert table == [[0.5, resolved["agent"]["optimizer_kwargs"]["lr"]]]
    for key in ("agent.hidden", "agent.no_such_setting", "env.max_episode_steps"):
        with pytest.raises(ValueError):
            runtime_inputs([key], [resolved])
        assert runtime_inputs([key, "agent.lamda"], [resolved], strict=False)[0] == [("lamda",)]
    zero = resolve_run("stream_q_2026", "CartPole-v1", None, ["agent.lamda=0.0"])[3]
    with pytest.raises(ValueError, match="nonzero"):   # 0 can switch a feature off
        runtime_inputs(["agent.lamda"], [zero])


def test_sweep_passes_swept_settings_as_runtime_inputs():
    sweep = {"methods": ["stream_q_2026"], "envs": ["CartPole-v1"], "seeds": "0-1",
             "grid": {"agent.lamda": [0.5, 0.8], "agent.hidden": [[32, 32], [64, 64]]}}
    jobs = expand(sweep)
    assert all("--runtime-settings" not in job_command(sweep, j) for j in jobs)   # off by default
    commands = [job_command(dict(sweep, runtime_hyperparameters=True), j) for j in jobs]
    assert all("--runtime-settings agent.lamda " in c + " " for c in commands)   # the network size stays a constant


@pytest.mark.parametrize("settings", [[], ["agent.optimizer_kwargs.lr", "agent.lamda"]], ids=["constant", "runtime"])
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "legacy"])
def test_checkpoint_runtime_settings(tmp_path, gpu, settings, legacy):
    import pickle
    from usrl.runner import run

    def train(keys, **kwargs):
        return run("stream_q_2026", "CartPole-v1", [0], total_steps=300, log_interval=100,
                   checkpoint_interval=200, out_dir=tmp_path, verbose=False, runtime_settings=keys, **kwargs)

    directory = train(settings)
    checkpoint = directory / "checkpoint.pkl"
    with checkpoint.open("rb") as f:
        saved = pickle.load(f)
    assert saved["t"] == 200
    assert saved["signature"]["runtime_settings"] == sorted(settings)
    if legacy:
        del saved["signature"]["runtime_settings"]
        checkpoint.write_bytes(pickle.dumps(saved))

    def contents():
        return {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}

    before = contents()
    for other in ([[], ["agent.lamda"]] if settings else [["agent.lamda"]]):
        with pytest.raises(ValueError, match="Checkpoint runtime settings"):
            train(other, resume=True)
        assert contents() == before

    train(list(reversed(settings)), resume=True)
    for name in ("episodes.csv", "diagnostics.csv"):
        assert (directory / name).read_bytes() == before[name]


def test_legacy_batched_checkpoint_recovers_implicit_inputs(tmp_path, gpu):
    import pickle
    from usrl.runner import run

    variants = [{"run_name": name, "overrides": [f"agent.lamda={value}"]}
                for name, value in [("A", 0.5), ("B", 0.8)]]

    def train(**kwargs):
        return run("stream_q_2026", "CartPole-v1", [0], variants=variants, total_steps=150,
                   log_interval=50, checkpoint_interval=100, out_dir=tmp_path, verbose=False, **kwargs)

    directories = train()
    expected = [(d / "diagnostics.csv").read_bytes() for d in directories]
    checkpoint = directories[0] / "checkpoint.pkl"
    saved = pickle.loads(checkpoint.read_bytes())
    del saved["signature"]["runtime_settings"]
    checkpoint.write_bytes(pickle.dumps(saved))
    (directories[0] / "config.json").unlink()
    with pytest.raises(ValueError, match="Checkpoint runtime settings"):
        train(runtime_settings=["agent.optimizer_kwargs.lr"], resume=True)
    train(resume=True)
    assert [(d / "diagnostics.csv").read_bytes() for d in directories] == expected
