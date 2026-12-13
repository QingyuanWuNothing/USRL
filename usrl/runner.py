"""Seed-vectorized training loop for streaming agents.

One run = one (method preset, environment) pair with K seeds.  Every seed is
an independent learner with its own environment, parameters, optimizer state
and normalizer statistics; seeds are batched only for throughput (the agent
and environment transitions run in seed-vectorized, JIT-compiled GPU scans).

Usage::

    usrl-run --method stream_q_2026 --env MinAtar/Breakout-v1 --seeds 0-9
    usrl-run --method stream_ac_2026 --env HalfCheetah-v4 --seeds 0-29 \\
        --total-steps 5000000 --num-workers 4 --set agent.entropy_coeff=0.02

Outputs (in ``<out>/<method>/<env>/<run_name>/``):

* ``config.json``       fully resolved configuration + provenance
* ``episodes.csv``      seed, step, return, length   (one row per finished episode)
* ``diagnostics.csv``   step, seed and interval means of the agent's info scalars
* ``status.json``       progress / finished flag / ``diverged`` ({seed: first step at
                        which the agent state or its action became non-finite})
* ``checkpoint.pkl``    (optional) agent state for resuming preempted jobs

Several configurations that differ only in float hyperparameters can share one job and
one compiled program (``--variants``); each still gets its own run directory as above.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from importlib.metadata import version
import os
import pickle
import platform
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

EPISODE_COLUMNS = ["seed", "step", "return", "length"]


def _git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parent.parent
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _atomic_write(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def resolve_run(method: str, env_id: str, suite: str | None, overrides: list[str]):
    """(preset, canonical env ID, suite, resolved configuration) of one run."""
    from .config import apply_overrides, load_preset, resolve
    from .envs import infer_suite
    from .tasks import canonical_id, source_id

    preset = load_preset(method)
    env_id = canonical_id(env_id)
    suite = suite or infer_suite(env_id)
    resolved = resolve(preset, suite, source_id(env_id))
    resolved = apply_overrides(
        {"agent": resolved["agent_cfg"], "env": resolved["env_kwargs"], "total_steps": resolved["total_steps"], "x64": resolved["x64"]},
        overrides,
    ) | {"agent_name": resolved["agent"]}
    return preset, env_id, suite, resolved


def block_lengths(total_steps: int, log_interval: int, checkpoint_interval: int | None, start: int = 0) -> list[int]:
    """Distinct lengths of the compiled training blocks a run will use, longest first.
    Blocks are 250 steps and end early at every log, checkpoint and final step; each
    distinct length is a separate compilation of the whole training program."""
    lengths, t = set(), start
    while t < total_steps:
        end = min(total_steps, (t // log_interval + 1) * log_interval)
        if checkpoint_interval:
            end = min(end, (t // checkpoint_interval + 1) * checkpoint_interval)
        gap = end - t
        lengths |= ({250} if gap >= 250 else set()) | ({gap % 250} if gap % 250 else set())
        t = end
    return sorted(lengths, reverse=True)


def _learner_signature(signature):
    # A fusion boundary changes compilation, but adds no learner state.
    strip = lambda cfg: {k: v for k, v in cfg.items() if k != "gradient_barrier"}
    out = {**signature, "agent_cfg": strip(signature["agent_cfg"])}
    if "batched" in out:
        out["batched"] = [(name, strip(cfg)) for name, cfg in out["batched"]]
    return out


def run(
    method: str,
    env_id: str,
    seeds: list[int],
    suite: str | None = None,
    total_steps: int | None = None,
    out_dir: str = "results",
    overrides: list[str] | None = None,
    num_workers: int = 0,
    log_interval: int = 10_000,
    checkpoint_interval: int | None = None,
    run_name: str | None = None,
    resume: bool = False,
    verbose: bool = True,
    variants: list[dict] | None = None,
    runtime_settings: list[str] | None = None,
    device: str = "gpu",
):
    """Train and return the run directory.  ``variants`` is a list of
    ``{"run_name": ..., "overrides": [...]}``: configurations trained side by side in one
    compiled program (each on all ``seeds``), which may differ only in float
    hyperparameters of the agent.  The return value is then the list of their directories.
    Set device="cpu" to train on the CPU.
    ``runtime_settings`` names float agent settings (``agent.lamda``) to pass to the compiled
    program as inputs: runs that differ only in them then share one compilation cache entry."""
    from .config import agent_variants, runtime_inputs, with_values

    batched = variants is not None
    if batched and (not variants or len({v["run_name"] for v in variants}) != len(variants)):
        raise ValueError("variants must be nonempty and have distinct run names")
    variants = variants if batched else [{"run_name": run_name, "overrides": []}]
    resolveds = []
    for v in variants:
        preset, env_id_, suite_, r = resolve_run(method, env_id, suite, list(overrides or []) + list(v["overrides"]))
        resolveds.append(r)
    env_id, suite, resolved = env_id_, suite_, resolveds[0]
    paths, table = agent_variants(resolveds)
    extra, extra_table = runtime_inputs(sorted(set(runtime_settings or [])), resolveds)
    for i, path in enumerate(extra):
        if path not in paths:
            paths.append(path)
            table = [row + [more[i]] for row, more in zip(table, extra_table)]
    total_steps = int(float(total_steps if total_steps is not None else resolved["total_steps"]))
    x64 = bool(resolved["x64"])

    import jax

    from .envs.device import make_device_env
    from .envs.envpool_atari import EnvPoolAtari
    from .agents import make_agent

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    if total_steps < 1 or log_interval < 1 or (checkpoint_interval is not None and checkpoint_interval < 1):
        raise ValueError("training and logging intervals must be positive")
    if device not in ("gpu", "cpu"):
        raise ValueError("device must be 'gpu' or 'cpu'")
    try:
        gpu = jax.devices(device)[0]   # the training device (a CPU only when asked for)
    except (RuntimeError, IndexError) as exc:
        if device == "cpu":
            raise RuntimeError("No JAX CPU backend is visible; include cpu in JAX_PLATFORMS.") from exc
        raise RuntimeError("USRL training requires a JAX GPU backend. Allocate a GPU and install CUDA-enabled JAX, "
                           "or pass --device cpu for small runs.") from exc
    # Respect an explicit cache directory or a benchmark that disables caching.
    if not jax.config.jax_compilation_cache_dir:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))/"usrl"/"jax"
        jax.config.update("jax_compilation_cache_dir", str(cache))
    # The x64 context manager moved between JAX versions.
    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with jax.default_device(gpu), enable_x64(x64):
        if env_id.startswith("EnvPool/"):
            if suite != "atari":
                raise ValueError("EnvPool/ IDs require the Atari suite")
            try:
                jax.devices("cpu")
            except RuntimeError as exc:
                raise RuntimeError("EnvPool ALE requires both CUDA and CPU to be visible to JAX. "
                                   "Use JAX_PLATFORMS=cuda,cpu.") from exc
            if len(variants) > 1:
                raise ValueError("EnvPool environments cannot be batched over configurations; run them as separate jobs")
            env = EnvPoolAtari(env_id, seeds, resolved["env"].get("max_episode_steps"), num_workers)
            env.record_actions = bool(checkpoint_interval)
        else:
            env = make_device_env(env_id, suite, **resolved["env"])
        try:
            agent_cfgs = [dict(r["agent"], total_steps=total_steps, x64=x64) for r in resolveds]
            agent = make_agent(resolved["agent_name"], agent_cfgs[0], env.spec)
            lane_values = None
            if paths:   # the differing settings become per-lane inputs: variant-major, each on all seeds
                import jax.numpy as jnp
                build = lambda row: make_agent(resolved["agent_name"],
                                               with_values(agent_cfgs[0], paths, list(row)), env.spec)
                lane_values = (build, jnp.repeat(jnp.asarray(table, dtype=agent.dtype), len(seeds), axis=0))
            groups = [(v["run_name"], cfg, list(overrides or []) + list(v["overrides"])) for v, cfg in zip(variants, agent_cfgs)]
            outs = _train(preset, env, agent, groups, lane_values, [".".join(("agent",) + p) for p in paths],
                          seeds, total_steps, out_dir, resolved,
                          resume, verbose, log_interval, checkpoint_interval, gpu)
            return outs if batched else outs[0]
        finally:
            if isinstance(env, EnvPoolAtari):
                env.pool.close()


def _train(preset, env, agent, groups, lane_values, varying, seeds, total_steps, out_dir, resolved,
           resume, verbose, log_interval, checkpoint_interval, gpu):
    """``groups`` = one (run name, agent config, overrides) per configuration; lanes are
    group-major, ``len(seeds)`` per group, and every group logs to its own directory."""
    import jax
    import jax.numpy as jnp
    import pandas as pd
    from .device_loop import kernels
    from .envs.envpool_atari import EnvPoolAtari

    suite, env_id = env.spec.suite, env.spec.env_id
    default_name = f"seeds_{min(seeds)}-{max(seeds)}" if len(seeds) > 1 else f"seed_{seeds[0]}"
    names = [name or default_name for name, _, _ in groups]
    outs = [Path(out_dir) / preset["name"] / _safe(env_id) / name for name in names]
    if len({out.resolve() for out in outs}) != len(outs):
        raise ValueError("variants must have distinct output directories")
    for out in outs:
        out.mkdir(parents=True, exist_ok=True)
    G, S = len(groups), len(seeds)

    backend = env_id.split("/")[0]
    package = {"JAX": "jax", "Gymnax": "gymnax", "Brax": "brax", "Playground": "playground",
               "BSuite": "gymnax", "Craftax": "craftax", "Navix": "navix", "Kinetix": "kinetix-env",
               "JAXtari": "jaxtari", "EnvPool": "envpool"}[backend]
    configs = [{
        "method": preset["name"],
        "method_source": preset.get("source"),
        "agent": resolved["agent_name"],
        "agent_cfg": agent_cfg,
        "env_id": env_id,
        "suite": suite,
        "environment_backend": backend,
        "environment_backend_version": version(package),
        "device": gpu.device_kind,
        "environment_device": "cpu" if isinstance(env, EnvPoolAtari) else gpu.platform,
        "scan_length": 250,
        "environment_options": env.pool.config if isinstance(env, EnvPoolAtari) else resolved["env"],
        "env_kwargs": resolved["env"],
        "env_spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in env.spec.__dict__.items()},
        "seeds": list(seeds),
        "total_steps": total_steps,
        "overrides": overrides,
        **({"batched_with": names, "batched_settings": varying} if G > 1 else
           {"runtime_settings": varying} if varying else {}),
        "provenance": {
            "git_commit": _git_commit(),
            "host": socket.gethostname(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "jax": jax.__version__,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    } for _, agent_cfg, overrides in groups]
    config = configs[0]
    checkpoint = outs[0] / "checkpoint.pkl"
    start_t, acc_n = 0, 0
    diverged = [{} for _ in groups]
    acc = None
    seed_ids = np.tile(np.asarray(seeds), G)
    # Logs are append-only: each flush writes only the rows produced since the last one,
    # so logging cost does not grow with the length of the run or the number of seeds.
    # Everything below is kept per group (g), in the order of ``groups``.
    logs = [{"episodes": out / "episodes.csv", "diagnostics": out / "diagnostics.csv"} for out in outs]
    written = [{"episodes": 0, "diagnostics": 0} for _ in groups]      # bytes on disk that belong to this run
    pending = [{"episodes": [], "diagnostics": []} for _ in groups]    # rows not yet on disk
    recent = deque(maxlen=10 * G * S)                # last returns, for the progress line
    initialize, block, finite_per_seed = kernels(agent, env, lane_values)
    if lane_values is not None:   # a setting used to choose code, not as a number, fails while tracing
        def explained(fn):
            def call(*args):
                try:
                    return fn(*args)
                except (TypeError, jax.errors.JAXTypeError) as exc:
                    raise ValueError(f"one of {varying} cannot vary inside one job for {preset['name']}: it selects "
                                     "code rather than a number; run these configurations as separate jobs") from exc
            return call
        initialize, block = explained(initialize), explained(block)
    signature = {k: config[k] for k in ("method", "agent", "agent_cfg", "env_id", "environment_backend_version", "env_kwargs", "seeds")}
    signature["runtime_settings"] = sorted(varying)
    if G > 1:
        signature["batched"] = [(name, cfg) for name, cfg, _ in groups]
    if resume and checkpoint.exists():
        with checkpoint.open("rb") as f:
            saved = pickle.load(f)
        previous = saved.get("signature")
        if previous and "runtime_settings" not in previous:
            # Older runs recorded effective inputs in config.json. Released unbatched
            # checkpoints used constants; batched checkpoints also encode varying keys.
            metadata_path = outs[0] / "config.json"
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            legacy_keys = metadata.get("batched_settings" if "batched" in previous else "runtime_settings")
            if legacy_keys is None and "batched" in previous:
                from .config import split_variants
                paths, _ = split_variants([cfg for _, cfg in previous["batched"]])
                legacy_keys = [".".join(("agent",) + path) for path in paths]
            previous = dict(previous, runtime_settings=sorted(legacy_keys or []))
        if previous and previous["runtime_settings"] != signature["runtime_settings"]:
            raise ValueError(f"Checkpoint runtime settings {previous['runtime_settings']} differ from "
                             f"requested settings {signature['runtime_settings']}")
        if not previous or _learner_signature(previous) != _learner_signature(signature):
            raise ValueError("Checkpoint belongs to a different training configuration, set of batched "
                             "configurations or environment backend")
        if isinstance(env, EnvPoolAtari):
            env.restore(saved["envpool_actions"], saved["t"])
        carry, acc = jax.device_put((saved["carry"], saved["acc"]), gpu)
        start_t, acc_n, diverged = saved["t"], saved["acc_n"], saved["diverged"]
        if "episodes" in saved:   # checkpoint written before logs became append-only
            pending = [{"episodes": [pd.DataFrame(saved["episodes"], columns=EPISODE_COLUMNS)],
                        "diagnostics": [pd.DataFrame(saved["diagnostics"])] if saved["diagnostics"] else []}]
            recent.extend(e[2] for e in saved["episodes"][-recent.maxlen:])
            diverged = [diverged]
        else:
            if isinstance(saved["written"], dict):   # checkpoint of a run that predates batched configurations
                saved = dict(saved, written=[saved["written"]], pending=[saved["pending"]])
                diverged = [diverged]
            written = [dict(w) for w in saved["written"]]
            pending = [{k: list(v) for k, v in p.items()} for p in saved["pending"]]
            recent.extend(saved["recent"])
        # Validate every committed prefix before modifying any log.
        for g in range(G):
            for name, path in logs[g].items():
                if written[g][name] and (not path.exists() or path.stat().st_size < written[g][name]):
                    raise ValueError(f"{path} is shorter than its checkpoint; restart without --resume")
        for g in range(G):
            for name, path in logs[g].items():
                if written[g][name]:
                    with path.open("r+b") as f:
                        f.truncate(written[g][name])
                else:
                    path.unlink(missing_ok=True)
    else:
        carry = initialize(jnp.asarray(seed_ids, dtype=jnp.uint32))
        for out in outs:
            (out / "checkpoint.pkl").unlink(missing_ok=True)
        for g in range(G):
            for path in logs[g].values():
                path.unlink(missing_ok=True)
    for out, cfg in zip(outs, configs):
        _atomic_write(out / "config.json", json.dumps(cfg, indent=2, default=str))

    def flush(t, final=False):
        for g in range(G):
            if not written[g]["episodes"]:   # the file exists from the first flush on, even with no episode
                logs[g]["episodes"].write_text(",".join(EPISODE_COLUMNS) + "\n")
                written[g]["episodes"] = logs[g]["episodes"].stat().st_size
            for name, path in logs[g].items():
                if pending[g][name]:
                    with path.open("a", newline="") as f:
                        pd.concat(pending[g][name]).to_csv(f, index=False, header=not written[g][name])
                    written[g][name] = path.stat().st_size
                    pending[g][name] = []
            _atomic_write(outs[g] / "status.json", json.dumps({"step": t, "total_steps": total_steps, "finished": final, "diverged": {str(k): v for k, v in sorted(diverged[g].items())}, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}))

    t = start_t
    lengths = block_lengths(total_steps, log_interval, checkpoint_interval, start_t)
    if len(lengths) > 1:
        warnings.warn(f"this schedule compiles the training program {len(lengths)} times, once per block length "
                      f"{lengths}; total steps and log/checkpoint intervals that are multiples of 250 compile it once",
                      stacklevel=2)
    last_time, last_step = time.perf_counter(), t
    while t < total_steps:
        end = min(total_steps, (t // log_interval + 1) * log_interval)
        if checkpoint_interval:
            end = min(end, (t // checkpoint_interval + 1) * checkpoint_interval)
        events = []
        first_step = t + 1
        while t < end:
            length = min(250, end - t)
            carry, result, sums = block(carry, jnp.int32(t), length)
            acc = sums if acc is None else jax.tree_util.tree_map(jnp.add, acc, sums)
            acc_n += length
            events.append(result)
            t += length
        done, scores, ages, invalid = jax.device_get(
            jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *events))
        offsets, lanes = np.nonzero(done)
        if len(offsets):
            returns = scores[offsets, lanes].astype(np.float64)
            frame = pd.DataFrame({"seed": seed_ids[lanes], "step": first_step + offsets,
                                  "return": returns, "length": ages[offsets, lanes]})
            for g in range(G):
                rows = frame if G == 1 else frame[lanes // S == g]
                if len(rows):
                    pending[g]["episodes"].append(rows)
            recent.extend(returns[-recent.maxlen:])
        for offset, lane in zip(*np.nonzero(invalid)):
            diverged[lane // S].setdefault(seeds[lane % S], first_step+int(offset))
        if t % log_interval == 0 or t == total_steps:
            for lane in np.flatnonzero(~np.asarray(finite_per_seed(carry[0]))):
                diverged[lane // S].setdefault(seeds[lane % S], t)
            means = jax.device_get(jax.tree_util.tree_map(lambda x: x / acc_n, acc))
            frame = pd.DataFrame(
                {"step": t, "seed": seed_ids, **{k: np.asarray(v, np.float64) for k, v in means.items()}})
            for g in range(G):
                pending[g]["diagnostics"].append(frame.iloc[g * S:(g + 1) * S])
            acc, acc_n = None, 0
            flush(t)
            if verbose:
                now = time.perf_counter()
                rate = (t - last_step) / max(now - last_time, 1e-9)
                summary = f"mean recent return {np.mean(recent):.2f}" if recent else "no episodes yet"
                print(f"[usrl] {preset['name']} {env_id} step {t}/{total_steps} "
                      f"{rate:.0f} steps/s per seed ({len(seeds)} seeds"
                      f"{f' x {G} configurations' if G > 1 else ''}), {summary}", flush=True)
                last_time, last_step = now, t
        if checkpoint_interval and t % checkpoint_interval == 0:
            tmp = checkpoint.with_suffix(".tmp")
            with tmp.open("wb") as f:
                pickle.dump(dict(signature=signature, carry=jax.device_get(carry), acc=jax.device_get(acc),
                                 acc_n=acc_n, t=t, written=written, pending=pending, recent=list(recent),
                                 diverged=diverged,
                                 envpool_actions=bytes(env.history) if isinstance(env, EnvPoolAtari) else None), f)
            os.replace(tmp, checkpoint)
    flush(total_steps, final=True)
    return outs


def main(argv=None):
    p = argparse.ArgumentParser(description="Run a streaming RL method on one environment with several seeds.")
    p.add_argument("--method", required=True, help="preset name in configs/methods or a YAML path")
    p.add_argument("--env", required=True, help="environment ID, e.g. JAX/CartPole-v1, Playground/WalkerWalk or EnvPool/Pong-v5")
    p.add_argument("--suite", default=None, help="override the suite inferred from the environment ID")
    p.add_argument("--seeds", default="0", help="e.g. 0-29 or 0,1,2")
    p.add_argument("--total-steps", type=float, default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. agent.lamda=0.9 or env.max_episode_steps=1000")
    p.add_argument("--num-workers", type=int, default=0, help="number of CPU threads for EnvPool ALE; GPU-native environments run on device")
    p.add_argument("--log-interval", type=int, default=10_000)
    p.add_argument("--checkpoint-interval", type=int, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--variants", default=None, metavar="JSON",
                   help='configurations to train together in one compiled program, as JSON or a JSON file: '
                        '[{"run_name": "lr1", "overrides": ["agent.lr=1.0"]}, ...]; they may differ only in '
                        'float agent settings, and each is written to its own run directory')
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu",
                   help="training device; cpu is meant for small-network tasks, smoke tests and debugging")
    p.add_argument("--runtime-settings", default=None, metavar="KEYS",
                   help="comma-separated float agent settings, e.g. agent.lamda,agent.optimizer_kwargs.lr, to pass "
                        "to the compiled program as inputs instead of constants, so that runs differing only in "
                        "their values reuse one compilation cache entry (results can differ by float rounding)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    from .config import parse_seeds

    variants = args.variants
    if variants is not None:
        variants = json.loads(variants if variants.lstrip().startswith("[") else Path(variants).read_text())
    out = run(
        args.method, args.env, parse_seeds(args.seeds), args.suite,
        None if args.total_steps is None else int(args.total_steps), args.out, args.set,
        args.num_workers, args.log_interval, args.checkpoint_interval, args.run_name, args.resume, not args.quiet, variants,
        runtime_settings=[k for k in (args.runtime_settings or "").split(",") if k],
        device=args.device,
    )
    print(f"[usrl] results written to {', '.join(map(str, out)) if isinstance(out, list) else out}")


if __name__ == "__main__":
    main()
