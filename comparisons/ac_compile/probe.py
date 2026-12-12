"""Fresh-process measurements of the CartPole training graph on one H100."""
import argparse
import csv
import json
import os
import re
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
clock = time.perf_counter
started = clock()

if "--trace" in sys.argv:
    os.environ["TF_CPP_VMODULE"] = "hlo_pass_pipeline=1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"

import jax
from usrl import device_loop
from usrl.agents.actor_critic import StreamAC
from usrl.runner import run


def install_boundary(name):
    if name not in ("pi", "v"):
        return
    original = StreamAC.terms

    def terms(self, *args):
        state, updates, info = original(self, *args)
        term = updates[name]
        updates[name] = term._replace(grad=jax.lax.optimization_barrier(term.grad))
        return state, updates, info
    StreamAC.terms = terms


def collect_passes(log, destination):
    log.flush()
    log.seek(0)
    active = None
    pattern = re.compile(r"HLO pass: (.+?) time: .*?\(([\d.]+) us\)")
    with destination.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["signature", "pass", "seconds"])
        for line in log:
            if line.startswith("BEGIN_BLOCK "):
                active = int(line.split()[1])
            elif line.startswith("END_BLOCK"):
                active = None
            elif active is not None and (m := pattern.search(line)):
                writer.writerow([active, m[1], float(m[2]) / 1e6])


def measure(variant, out, trace, seed, method=None, barrier=None):
    assert jax.devices()[0].device_kind == "NVIDIA H100 80GB HBM3"
    install_boundary(variant)
    out.mkdir(parents=True, exist_ok=True)
    create = device_loop.kernels
    compiles = []
    execution = []

    def kernels(agent, env):
        init, block, finite = create(agent, env)
        compiled = {}

        def timed(carry, start, length):
            signature = (length, tuple((x.shape, x.dtype, x.weak_type) for x in jax.tree.leaves((carry, start))))
            if signature not in compiled:
                jax.block_until_ready(carry)
                t = clock()
                lowered = block.lower(carry, start, length)
                lower = clock() - t
                if trace:
                    print(f"BEGIN_BLOCK {len(compiles)}", file=sys.stderr, flush=True)
                t = clock()
                compiled[signature] = lowered.compile()
                seconds = clock() - t
                if trace:
                    print("END_BLOCK", file=sys.stderr, flush=True)
                compiles.append(dict(lower=lower, backend_compile=seconds))
            t = clock()
            result = jax.block_until_ready(compiled[signature](carry, start))
            execution.append(clock()-t)
            return result
        return init, timed, finite
    device_loop.kernels = kernels
    method = method or ("stream_sarsa_2026" if variant == "sarsa" else "stream_ac_2026")
    overrides = [f"agent.gradient_barrier={barrier or 'null'}"]
    path = run(method, "JAX/CartPole-v1", [seed], total_steps=10000, log_interval=1000,
               out_dir=out, overrides=overrides, checkpoint_interval=10000, verbose=False)
    status = json.loads((path / "status.json").read_text())
    assert status["finished"] and not status["diverged"]
    row = dict(variant=variant, job=os.environ.get("SLURM_JOB_ID"), seed=seed, trace=trace,
               compiles=compiles, execute=sum(execution), total=clock()-started)
    (out / "timing.json").write_text(json.dumps(row))
    print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["original", "sarsa", "pi", "v", "production"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method")
    parser.add_argument("--barrier", choices=["pi", "v", "q"])
    args = parser.parse_args()
    if args.trace:
        with tempfile.TemporaryFile(mode="w+") as log:
            old = os.dup(2)
            try:
                os.dup2(log.fileno(), 2)
                measure(args.variant, args.out, True, args.seed, args.method, args.barrier)
            finally:
                os.dup2(old, 2)
                os.close(old)
            collect_passes(log, args.out / "passes.csv")
    else:
        measure(args.variant, args.out, False, args.seed, args.method, args.barrier)
