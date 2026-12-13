"""Expand a sweep file into jobs and launch them as a Slurm job array (or locally).

A sweep file::

    name: replicate_minatar_2026
    methods: [stream_q_2026, stream_ac_2026]
    envs: configs/suites/minatar5.yaml      # a suite file, or an explicit list
    seeds: 0-29
    seeds_per_job: 10                        # seeds vmapped inside one job
    configs_per_job: 1                       # grid/search configurations trained together in
                                             # one job and one compiled program (those that
                                             # differ only in float agent settings)
    total_steps: null                        # null = preset default
    overrides: []                            # --set overrides for every job
    grid:                                    # optional: cartesian product of overrides
      agent.lamda: [0.8, 0.9]
    search:                                  # optional: random search (crossed with grid)
      n: 30                                  # total configurations, defaults included
      seed: 0
      defaults: [{agent.adam_b1: 0.9}, {agent.adam_b1: 0.0}]
      space:
        agent.lr: {logu: [1.0e-7, 1.0e-3]}   # log-uniform
        agent.adam_b1: {u: [0.7, 0.99]}      # uniform
        agent.target_update_interval: {choice: [500, 2000]}
    env_overrides: results/_sweeps/tune/best.yaml   # optional {method: {env: [overrides]}},
                                             # e.g. from ``usrl-analyze --select-best``
    num_workers: 0                           # env worker processes per job
    checkpoint_interval: 1000000
    out: results
    slurm:
      time: "24:00:00"
      cpus_per_task: 4
      mem: 8G
      partition: null
      account: null
      max_concurrent: 200
      jobs_per_gpu: 1                        # independent training processes sharing one
                                             # allocated GPU (each keeps its own program and
                                             # batch shape, so its results do not change)
      setup: ["source .venv/bin/activate"]   # lines run before each job
      extra: []                              # extra '#SBATCH ...' options

Commands::

    usrl-sweep sweeps/replicate_minatar_2026.yaml            # write files + print sbatch cmd
    usrl-sweep sweeps/replicate_minatar_2026.yaml --submit   # also submit
    usrl-sweep sweeps/replicate_minatar_2026.yaml --local 4  # run here, 4 jobs at a time
    usrl-sweep sweeps/replicate_minatar_2026.yaml --dry-run  # list jobs only

Jobs whose ``status.json`` says finished are skipped, so the same sweep can be
resubmitted after failures or preemption; unfinished jobs resume from their
checkpoint when one exists.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from .config import REPO_ROOT, parse_seeds


def _envs(spec) -> list[str]:
    """A suite file, an env id, or a list mixing both."""
    if isinstance(spec, (list, tuple)):
        return [e for item in spec for e in _envs(item)]
    if str(spec).endswith((".yaml", ".yml")):
        p = Path(spec)
        if not p.is_absolute() and not p.exists():
            p = REPO_ROOT / spec
        return _envs(yaml.safe_load(open(p))["envs"])
    return [str(spec)]


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def _sample(spec, rng):
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"search space entries are {{logu|u|choice: ...}}, got {spec!r}")
    (kind, arg), = spec.items()
    if kind == "logu":
        v = 10 ** rng.uniform(math.log10(arg[0]), math.log10(arg[1]))
    elif kind == "u":
        v = rng.uniform(arg[0], arg[1])
    elif kind == "choice":
        return arg[int(rng.integers(len(arg)))]
    else:
        raise ValueError(f"unknown search distribution {kind!r}")
    return float(f"{v:.4g}")


def search_configs(search: dict) -> list[dict]:
    """Defaults first, then random samples (fixed seed), ``n`` configurations in total."""
    import numpy as np

    defaults = [dict(d) for d in search.get("defaults", [])]
    space = search.get("space", {})
    rng = np.random.default_rng(int(search.get("seed", 0)))
    n = int(search.get("n", len(defaults)))
    out = defaults[:n]
    while len(out) < n:
        out.append({k: _sample(space[k], rng) for k in sorted(space)})
    return out


def _variants(sweep: dict) -> list[tuple[str, list[str]]]:
    """(tag, overrides) for every grid point x search configuration."""
    grid = sweep.get("grid") or {}
    keys = sorted(grid)
    combos = list(itertools.product(*[grid[k] for k in keys])) if keys else [()]
    search = sweep.get("search")
    configs = search_configs(search) if search else [None]
    width = max(2, len(str(len(configs) - 1)))
    out = []
    for combo in combos:
        g_over = [f"{k}={json.dumps(v)}" for k, v in zip(keys, combo)]
        g_tag = "_".join(f"{k.split('.')[-1]}{v}" for k, v in zip(keys, combo))
        for i, c in enumerate(configs):
            over = list(g_over)
            tag = g_tag
            if c is not None:
                over += [f"{k}={json.dumps(v)}" for k, v in c.items()]
                tag = "_".join(t for t in (g_tag, f"cfg{i:0{width}d}") if t)
            out.append((tag, over))
    return out


def _env_overrides(sweep: dict, strict: bool = True) -> dict:
    path = sweep.get("env_overrides")
    if not path:
        return {}
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / path
    if not p.exists():
        if strict:
            raise FileNotFoundError(
                f"env_overrides file {path} not found: run the tuning sweep and "
                f"'usrl-analyze <tuning results> --select-best {path}' first"
            )
        return {}
    return yaml.safe_load(open(p)) or {}


def expand(sweep: dict, strict: bool = True) -> list[dict]:
    """Jobs of a sweep.  ``strict=False`` tolerates a missing ``env_overrides`` file
    (job names do not depend on it), for progress reporting."""
    seeds = parse_seeds(sweep.get("seeds", "0"))
    per = int(sweep.get("seeds_per_job", len(seeds)))
    groups = [seeds[i : i + per] for i in range(0, len(seeds), per)]
    variants = _variants(sweep)
    from .tasks import canonical_id, source_id
    per_env = _env_overrides(sweep, strict)
    jobs = []
    for method in sweep["methods"]:
        for env in _envs(sweep["envs"]):
            env = canonical_id(env)
            tuned = per_env.get(method) or {}
            env_over = list(tuned.get(env, tuned.get(source_id(env), [])))
            for tag, v_over in variants:
                over = list(sweep.get("overrides", [])) + env_over + v_over
                for g in groups:
                    run_name = (f"{tag}__" if tag else "") + (f"seeds_{g[0]}-{g[-1]}" if len(g) > 1 else f"seed_{g[0]}")
                    jobs.append({"method": method, "env": env, "seeds": g, "overrides": over, "run_name": run_name})
    return jobs


def job_dir(sweep: dict, job: dict) -> Path:
    return Path(sweep.get("out", "results")) / job["method"] / _safe(job["env"]) / job["run_name"]


def is_finished(sweep: dict, job: dict) -> bool:
    st = job_dir(sweep, job) / "status.json"
    try:
        return bool(json.loads(st.read_text()).get("finished"))
    except Exception:
        return False


def batch(sweep: dict, jobs: list[dict]) -> list[dict]:
    """Merge up to ``configs_per_job`` runs that share method, environment and seeds, and
    differ only in settings that can vary inside one compiled program, into one job with
    ``variants``.  Runs are merged in order, so the result is stable across resubmissions."""
    per = int(sweep.get("configs_per_job", 1))
    if per <= 1:
        return jobs
    from .config import agent_variants
    from .runner import resolve_run

    def fits(members, resolved):
        try:
            agent_variants([r for _, r in members] + [resolved])
        except ValueError:
            return False
        return True

    open_, out = {}, []   # (method, env, seeds) -> job being filled
    for job in jobs:
        key = (job["method"], job["env"], tuple(job["seeds"]))
        resolved = None if job["env"].startswith("EnvPool/") else resolve_run(job["method"], job["env"], None, job["overrides"])[3]
        target = open_.get(key)
        if resolved is None or target is None or len(target["_members"]) >= per or not fits(target["_members"], resolved):
            target = dict(job, _members=[])
            out.append(target)
            if resolved is not None:
                open_[key] = target
        target["_members"].append((job, resolved))
    for job in out:
        members = [m for m, _ in job.pop("_members")]
        if len(members) > 1:
            job["variants"] = [{"run_name": m["run_name"], "overrides": m["overrides"]} for m in members]
            job["overrides"] = []
            job["run_name"] = f"{members[0]['run_name']} (+{len(members) - 1} more)"
    return out


def job_command(sweep: dict, job: dict) -> str:
    seeds = ",".join(str(s) for s in job["seeds"])
    cmd = [
        sys.executable if sweep.get("_local") else "python", "-m", "usrl.runner",
        "--method", job["method"], "--env", job["env"], "--seeds", seeds,
        "--out", str(sweep.get("out", "results")),
        *(["--variants", json.dumps(job["variants"])] if job.get("variants") else ["--run-name", job["run_name"]]),
        "--quiet", "--resume",
        "--num-workers", str(int(sweep.get("num_workers", 0))),
    ]
    if sweep.get("total_steps"):
        cmd += ["--total-steps", str(int(float(sweep["total_steps"])))]
    if sweep.get("checkpoint_interval"):
        cmd += ["--checkpoint-interval", str(int(float(sweep["checkpoint_interval"])))]
    for o in job["overrides"]:
        cmd += ["--set", o]
    return " ".join(shlex.quote(c) for c in cmd)


def together(cmds: list[str]) -> str:
    """One shell line that runs ``cmds`` side by side and fails if any of them fails."""
    if len(cmds) == 1:
        return cmds[0]
    started = " ".join(f"( {c} ) & pids+=($!);" for c in cmds)
    return f'pids=(); {started} status=0; for pid in "${{pids[@]}}"; do wait "$pid" || status=1; done; exit $status'


def write_slurm(sweep: dict, jobs: list[dict], sweep_dir: Path) -> Path:
    sweep_dir.mkdir(parents=True, exist_ok=True)
    (sweep_dir / "logs").mkdir(exist_ok=True)
    s = sweep.get("slurm", {}) or {}
    share = int(s.get("jobs_per_gpu", 1))
    if share < 1:
        raise ValueError("slurm.jobs_per_gpu must be at least 1")
    cmds = [job_command(sweep, j) for j in jobs]
    # One line per array task: ``share`` training processes that use the task's GPU together.
    cmds = [together(cmds[i:i + share]) for i in range(0, len(cmds), share)]
    (sweep_dir / "jobs.txt").write_text("\n".join(cmds) + "\n")
    if share > 1:   # one host thread per process, at least
        s = dict(s, cpus_per_task=max(int(s.get("cpus_per_task", 4)), share))
    gpu_script = REPO_ROOT / "tools" / "iridisx.sbatch"
    iridisx = sweep.get("_iridisx", False)
    lines = ["#!/bin/bash"]
    if iridisx:
        lines.extend(line for line in gpu_script.read_text().splitlines()
                     if line.startswith("#SBATCH") and not line.startswith("#SBATCH --time="))
    lines += [
        f"#SBATCH --job-name={sweep['name']}",
        f"#SBATCH --array=0-{len(cmds) - 1}%{int(s.get('max_concurrent', 200))}",
        f"#SBATCH --time={s.get('time', '24:00:00')}",
        f"#SBATCH --cpus-per-task={int(s.get('cpus_per_task', 4))}",
        *([] if iridisx else [f"#SBATCH --mem={s.get('mem', '8G')}"]),
        f"#SBATCH --output={sweep_dir.resolve()}/logs/%A_%a.out",
    ]
    if not iridisx and not any(str(flag).startswith(("--gres", "--gpus")) for flag in s.get("extra", [])):
        lines.append("#SBATCH --gres=gpu:1")
    if not iridisx and s.get("partition"):
        lines.append(f"#SBATCH --partition={s['partition']}")
    if not iridisx and s.get("account"):
        lines.append(f"#SBATCH --account={s['account']}")
    extra = [f"#SBATCH {x}" for x in s.get("extra", [])]
    if iridisx:
        lines[1:1] = extra
    else:
        lines.extend(extra)
    lines += [
        "",
        "set -euo pipefail",
        f"cd {REPO_ROOT}",
        "export MUJOCO_GL=disable",
        # Processes that share a GPU must not each reserve most of its memory at start-up.
        *(["export XLA_PYTHON_CLIENT_PREALLOCATE=false"] if share > 1 else []),
        *(["export USRL_GPU_TRAINING=1"] if iridisx else []),
        *(['export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"'] if int(s.get("cpus_per_task", 4)) == 1 else []),
        *([] if iridisx else s.get("setup", [])),
        f"CMD=$(sed -n \"$((SLURM_ARRAY_TASK_ID + 1))p\" {sweep_dir.resolve()}/jobs.txt)",
        "echo \"$CMD\"",
        (f'bash {shlex.quote(str(gpu_script))} {shlex.quote(str(REPO_ROOT / "tools/iridisx-usrl.sh"))} bash -c "$CMD"'
         if iridisx else 'eval "$CMD"'),
    ]
    path = sweep_dir / "submit.sbatch"
    path.write_text("\n".join(lines) + "\n")
    return path


def run_local(sweep: dict, jobs: list[dict], parallel: int):
    from concurrent.futures import ThreadPoolExecutor

    sweep = dict(sweep, _local=True)
    env = dict(os.environ)
    if parallel > 1:   # the jobs share this machine's GPU: none may reserve most of its memory
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    def go(job):
        cmd = job_command(sweep, job)
        print(f"[sweep] start {job['method']} {job['env']} {job['run_name']}", flush=True)
        res = subprocess.run(cmd, shell=True, cwd=REPO_ROOT, env=env)
        print(f"[sweep] {'done' if res.returncode == 0 else 'FAILED'} {job['method']} {job['env']} {job['run_name']}", flush=True)
        return res.returncode

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        codes = list(ex.map(go, jobs))
    failed = sum(c != 0 for c in codes)
    print(f"[sweep] {len(codes) - failed} succeeded, {failed} failed")


def main(argv=None):
    p = argparse.ArgumentParser(description="Expand a sweep file and launch it on Slurm or locally.")
    p.add_argument("sweep")
    p.add_argument("--submit", action="store_true", help="call sbatch after writing the array script")
    p.add_argument("--local", type=int, default=0, metavar="N", help="run jobs on this machine, N at a time")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--include-finished", action="store_true")
    p.add_argument("--iridisx", action="store_true", help="use the IRIDIS X single-H100 batch environment")
    args = p.parse_args(argv)
    if args.iridisx and args.local:
        p.error("--iridisx requires Slurm")

    sweep = yaml.safe_load(open(args.sweep))
    sweep["_iridisx"] = args.iridisx
    sweep.setdefault("name", Path(args.sweep).stem)
    jobs = expand(sweep)
    todo = jobs if args.include_finished else [j for j in jobs if not is_finished(sweep, j)]
    runs = len(todo)
    todo = batch(sweep, todo)
    print(f"[sweep] {sweep['name']}: {len(jobs)} runs, {len(jobs) - runs} already finished, {runs} to run"
          + (f" in {len(todo)} jobs" if len(todo) != runs else ""))
    if args.dry_run or not todo:
        for j in todo[:20]:
            print("  ", job_command(sweep, j))
        if len(todo) > 20:
            print(f"   ... and {len(todo) - 20} more")
        return
    if args.local:
        run_local(sweep, todo, args.local)
        return
    sweep_dir = Path(sweep.get("out", "results")) / "_sweeps" / sweep["name"]
    chunk_size = 1000 if args.iridisx else len(todo)
    if args.iridisx:
        sweep_dir.mkdir(parents=True, exist_ok=True)
        sweep_dir = Path(tempfile.mkdtemp(prefix="submission-", dir=sweep_dir))
    for start in range(0, len(todo), chunk_size):
        dest = sweep_dir / f"part-{start // chunk_size:03}" if len(todo) > chunk_size else sweep_dir
        path = write_slurm(sweep, todo[start:start + chunk_size], dest)
        print(f"[sweep] wrote {path} and {dest / 'jobs.txt'}")
        if args.submit:
            subprocess.run(["sbatch", str(path)], check=True)
        else:
            print(f"[sweep] submit with: sbatch {path}")


if __name__ == "__main__":
    main()
