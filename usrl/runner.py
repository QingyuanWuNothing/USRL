"""Seed-vectorized training loop for streaming agents.

One run = one (method preset, environment) pair with K seeds.  Every seed is
an independent learner with its own environment, parameters, optimizer state
and normalizer statistics; seeds are batched only for throughput (the agent
functions are ``vmap``-ed and ``jit``-ed, one device call per environment step).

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
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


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
):
    from .config import apply_overrides, load_preset, resolve
    from .envs import infer_suite

    preset = load_preset(method)
    suite = suite or infer_suite(env_id)
    resolved = resolve(preset, suite, env_id)
    resolved = apply_overrides(
        {"agent": resolved["agent_cfg"], "env": resolved["env_kwargs"], "total_steps": resolved["total_steps"], "x64": resolved["x64"]},
        overrides or [],
    ) | {"agent_name": resolved["agent"]}
    total_steps = int(float(total_steps if total_steps is not None else resolved["total_steps"]))
    x64 = bool(resolved["x64"])

    import jax

    if x64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from .agents import make_agent
    from .core.agent import tree_select
    from .envs import VecEnv

    vec = VecEnv(env_id, seeds, suite, num_workers, **resolved["env"])
    agent_cfg = dict(resolved["agent"], total_steps=total_steps, x64=x64)
    agent = make_agent(resolved["agent_name"], agent_cfg, vec.spec)

    if run_name is None:
        run_name = f"seeds_{min(seeds)}-{max(seeds)}" if len(seeds) > 1 else f"seed_{seeds[0]}"
    out = Path(out_dir) / preset["name"] / _safe(env_id) / run_name
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "method": preset["name"],
        "method_source": preset.get("source"),
        "agent": resolved["agent_name"],
        "agent_cfg": agent_cfg,
        "env_id": env_id,
        "suite": suite,
        "env_kwargs": resolved["env"],
        "env_spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vec.spec.__dict__.items()},
        "seeds": list(seeds),
        "total_steps": total_steps,
        "overrides": overrides or [],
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
    }
    _atomic_write(out / "config.json", json.dumps(config, indent=2, default=str))

    # ---------------- jitted, seed-vectorized agent functions -----------------
    carry = bool(agent.carry_action_across_reset)

    def _step(state, s, a, raw_s2, r, term, trunc, key):
        state, s2, r = agent.observe(state, raw_s2, r, term, trunc)
        state, a2, info = agent.update(state, s, a, r, s2, term, trunc, key)
        return state, s2, a2, info

    def _step_reset(state, s, a, raw_s2, r, term, trunc, raw_reset, key):
        k1, k2 = jax.random.split(key)
        state, s2, a2, info = _step(state, s, a, raw_s2, r, term, trunc, k1)
        done = jnp.logical_or(term, trunc)
        st_r, s_r = agent.reset_obs(state, raw_reset)
        if carry:
            a_r = a2
        else:
            st_r, a_r = agent.act(st_r, s_r, k2)
        return tree_select(done, st_r, state), jnp.where(done, s_r, s2), jnp.where(done, a_r, a2), info

    def _acc(acc, info):
        return jax.tree_util.tree_map(lambda x, y: x + y.astype(jnp.float32), acc, info)

    def step_noreset(state, s, a, raw_s2, r, term, trunc, keys, t, acc):
        k = jax.vmap(jax.random.fold_in, (0, None))(keys, t)
        state, s2, a2, info = jax.vmap(_step)(state, s, a, raw_s2, r, term, trunc, k)
        return state, s2, a2, _acc(acc, info)

    def step_reset(state, s, a, raw_s2, r, term, trunc, raw_reset, keys, t, acc):
        k = jax.vmap(jax.random.fold_in, (0, None))(keys, t)
        state, s, a, info = jax.vmap(_step_reset)(state, s, a, raw_s2, r, term, trunc, raw_reset, k)
        return state, s, a, _acc(acc, info)

    step_noreset = jax.jit(step_noreset, donate_argnums=(0,))
    step_reset = jax.jit(step_reset, donate_argnums=(0,))

    def _first(state, raw, key):
        state, s = agent.reset_obs(state, raw)
        state, a = agent.act(state, s, key)
        return state, s, a

    first = jax.jit(jax.vmap(_first))

    def _finite(st):
        leaves = [x for x in jax.tree_util.tree_leaves(st) if jnp.issubdtype(x.dtype, jnp.floating)]
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves])) if leaves else jnp.asarray(True)

    finite_per_seed = jax.jit(jax.vmap(_finite))
    discrete = vec.spec.action_kind == "discrete"
    diverged: dict[int, int] = {}

    def host_actions(a, t):
        """Actions for the environments; a non-finite action marks its seed diverged
        and is replaced (zeros / action 0) so the simulator keeps running."""
        a = np.array(a)
        if discrete:
            bad = (a < 0) | (a >= vec.spec.n_actions)
            a = np.where(bad, 0, a)
        else:
            bad = ~np.isfinite(a.reshape(len(seeds), -1)).all(axis=1)
            a[bad] = 0.0
        for i in np.flatnonzero(bad):
            diverged.setdefault(int(seeds[i]), t)
        return a

    seed_keys = jnp.stack([jax.random.PRNGKey(s) for s in seeds])
    init_keys, run_keys, first_keys = (jnp.stack(k) for k in zip(*[jax.random.split(k, 3) for k in seed_keys]))

    start_t = 0
    episodes: list[tuple[int, int, float, int]] = []
    diag_rows: list[dict] = []
    ckpt_path = out / "checkpoint.pkl"
    state = jax.jit(jax.vmap(agent.init))(init_keys)
    if resume and ckpt_path.exists():
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        treedef = jax.tree_util.tree_structure(state)
        if treedef.num_leaves != len(ck["leaves"]):
            raise RuntimeError(f"checkpoint {ckpt_path} does not match the agent's state structure")
        state = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x) for x in ck["leaves"]])
        start_t, episodes, diag_rows = ck["t"], ck["episodes"], ck["diagnostics"]
        diverged.update({int(k): int(v) for k, v in ck.get("diverged", {}).items()})
        if verbose:
            print(f"[usrl] resumed from step {start_t} (environments restart from fresh episodes)")

    raw = vec.reset_all()
    state, s, a = first(state, jnp.asarray(raw), jax.vmap(jax.random.fold_in, (0, None))(first_keys, start_t))

    # diagnostics accumulator with the right structure
    probe = jax.eval_shape(
        lambda st, s_, a_: jax.vmap(_step)(st, s_, a_, jnp.asarray(raw), jnp.zeros(len(seeds)), jnp.zeros(len(seeds), bool), jnp.zeros(len(seeds), bool), run_keys)[3],
        state, s, a,
    )
    zero_acc = jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, jnp.float32), probe)
    acc, acc_n = zero_acc, 0

    def flush(t, final=False):
        import pandas as pd

        pd.DataFrame(episodes, columns=["seed", "step", "return", "length"]).to_csv(out / "episodes.csv", index=False)
        if diag_rows:
            pd.DataFrame(diag_rows).to_csv(out / "diagnostics.csv", index=False)
        _atomic_write(out / "status.json", json.dumps({"step": t, "total_steps": total_steps, "finished": final, "diverged": {str(k): v for k, v in sorted(diverged.items())}, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}))

    def save_ckpt(t):
        leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(state)]
        tmp = ckpt_path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"leaves": leaves, "t": t, "episodes": episodes, "diagnostics": diag_rows, "diverged": diverged}, f)
        os.replace(tmp, ckpt_path)

    t0, t_last = time.time(), start_t
    for t in range(start_t + 1, total_steps + 1):
        raw_s2, r, term, trunc, eps = vec.step(host_actions(a, t))
        for i, ep in enumerate(eps):
            if ep is not None:
                episodes.append((seeds[i], t, ep[0], ep[1]))
        done = term | trunc
        if done.any():
            raw_reset = vec.reset_some(done, raw_s2)
            state, s, a, acc = step_reset(state, s, a, raw_s2, r, term, trunc, raw_reset, run_keys, t, acc)
        else:
            state, s, a, acc = step_noreset(state, s, a, raw_s2, r, term, trunc, run_keys, t, acc)
        acc_n += 1

        if t % log_interval == 0 or t == total_steps:
            for i in np.flatnonzero(~np.asarray(finite_per_seed(state))):
                diverged.setdefault(int(seeds[i]), t)
            host = jax.tree_util.tree_map(lambda x: np.asarray(x) / max(acc_n, 1), acc)
            for i, seed in enumerate(seeds):
                diag_rows.append({"step": t, "seed": seed, **{k: float(v[i]) for k, v in host.items()}})
            acc, acc_n = zero_acc, 0
            flush(t)
            if verbose:
                now = time.time()
                sps = (t - t_last) / max(now - t0, 1e-9)
                recent = [e[2] for e in episodes[-10 * len(seeds):]]
                msg = f"mean return (last {len(recent)} eps) {np.mean(recent):.2f}" if recent else "no episodes yet"
                print(f"[usrl] {preset['name']} {env_id} step {t}/{total_steps}  {sps:.0f} steps/s (x{len(seeds)} seeds)  {msg}", flush=True)
                t0, t_last = now, t
        if checkpoint_interval and t % checkpoint_interval == 0:
            save_ckpt(t)

    flush(total_steps, final=True)
    vec.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Run a streaming RL method on one environment with several seeds.")
    p.add_argument("--method", required=True, help="preset name in configs/methods or a YAML path")
    p.add_argument("--env", required=True, help="environment id, e.g. MinAtar/Breakout-v1, HalfCheetah-v4, dmc:dog-run")
    p.add_argument("--suite", default=None, help="override suite inference (classic|mujoco|dmc|minatar|atari)")
    p.add_argument("--seeds", default="0", help="e.g. 0-29 or 0,1,2")
    p.add_argument("--total-steps", type=float, default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. agent.lamda=0.9 or env.max_episode_steps=1000")
    p.add_argument("--num-workers", type=int, default=0, help="environment worker processes (0 = in-process)")
    p.add_argument("--log-interval", type=int, default=10_000)
    p.add_argument("--checkpoint-interval", type=int, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    from .config import parse_seeds

    out = run(
        args.method, args.env, parse_seeds(args.seeds), args.suite,
        None if args.total_steps is None else int(args.total_steps), args.out, args.set,
        args.num_workers, args.log_interval, args.checkpoint_interval, args.run_name, args.resume, not args.quiet,
    )
    print(f"[usrl] results written to {out}")


if __name__ == "__main__":
    main()
