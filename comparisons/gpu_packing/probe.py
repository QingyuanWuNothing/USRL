"""Steady-state training throughput of one process: one task, one method, N seeds in one program.

Prints one CSV row. With ``--start-at`` several processes begin their timed window at the
same wall-clock time, which is how the shared-GPU layout is measured (see probe.sh).
"""
import argparse
import csv
import fcntl
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FIELDS = ["layout", "task", "method", "seeds_in_process", "processes", "process", "device", "compile_s",
          "late_start", "steps", "seconds", "steps_per_s", "seed_steps_per_s", "us_per_step", "peak_gpu_mb",
          "run_id", "exit_code"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("method")
    p.add_argument("--seeds", type=int, default=1, help="seeds batched inside this process")
    p.add_argument("--seconds", type=float, default=30.0, help="length of the timed window")
    p.add_argument("--start-at", type=float, default=None, help="epoch time at which the timed window starts")
    p.add_argument("--layout", default="wide")
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--process", type=int, default=0, help="index of this process; also offsets its seeds")
    p.add_argument("--device", default="gpu")
    p.add_argument("--out", default=None, help="CSV file to append to (default: standard output)")
    p.add_argument("--run-id", default=None, help="identifier shared by all layouts in one run")
    p.add_argument("--failed-exit", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    row = dict(run_id=args.run_id or str(uuid.uuid4()), task=args.task, method=args.method, layout=args.layout,
               processes=args.processes, process=args.process, seeds_in_process=args.seeds, exit_code=0)
    if args.failed_exit is None:
        row.update(measure(args))
    else:
        row["exit_code"] = args.failed_exit
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            header = next(csv.reader(f), None)
            if header is not None and header != FIELDS:
                raise ValueError(f"{path} has an incompatible CSV header; choose a new output file")
            writer = csv.DictWriter(f, FIELDS)
            if header is None:
                writer.writeheader()
            writer.writerow(row)
            f.flush()
    else:
        writer = csv.DictWriter(sys.stdout, FIELDS)
        writer.writeheader()
        writer.writerow(row)


def measure(args):

    import jax
    import jax.numpy as jnp
    from usrl.agents import make_agent
    from usrl.device_loop import kernels
    from usrl.envs.device import make_device_env
    from usrl.runner import resolve_run

    device = jax.devices(args.device)[0]
    seeds = [args.process * args.seeds + i for i in range(args.seeds)]
    _, env_id, suite, resolved = resolve_run(args.method, args.task, None, [])
    with jax.default_device(device):
        if env_id.startswith("EnvPool/"):
            from usrl.envs.envpool_atari import EnvPoolAtari
            env = EnvPoolAtari(env_id, seeds, resolved["env"].get("max_episode_steps"), 0)
        else:
            env = make_device_env(env_id, suite, **resolved["env"])
        agent = make_agent(resolved["agent_name"], dict(resolved["agent"], total_steps=resolved["total_steps"],
                                                        x64=False), env.spec)
        initialize, block, _ = kernels(agent, env)
        began = time.perf_counter()
        carry = initialize(jnp.asarray(seeds, dtype=jnp.uint32))
        carry, _, sums = block(carry, jnp.int32(0), 250)
        jax.block_until_ready(sums)
        compile_s = time.perf_counter() - began

        late = False
        if args.start_at is not None:
            late = time.time() > args.start_at
            time.sleep(max(0.0, args.start_at - time.time()))
        t, began = 250, time.perf_counter()
        while time.perf_counter() - began < args.seconds:
            carry, _, sums = block(carry, jnp.int32(t), 250)
            jax.block_until_ready(sums)   # synchronize every block: the window holds finished work only
            t += 250
        seconds = time.perf_counter() - began
    steps = t - 250
    stats = device.memory_stats() or {}
    return dict(device=device.device_kind, compile_s=round(compile_s, 2), late_start=int(late), steps=steps, seconds=round(seconds, 3),
               steps_per_s=round(steps / seconds, 1), seed_steps_per_s=round(steps * args.seeds / seconds, 1),
               us_per_step=round(1e6 * seconds / steps, 1),
               peak_gpu_mb=round(stats["peak_bytes_in_use"] / 2**20, 1) if "peak_bytes_in_use" in stats else "")


if __name__ == "__main__":
    main()
