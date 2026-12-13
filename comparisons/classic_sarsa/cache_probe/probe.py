"""Time the same five-seed learner in fresh processes with cold and warm JAX caches."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

here = Path.cwd() / "comparisons/classic_sarsa/cache_probe"
root = here.parents[2]
task = "Acrobot-v1"
worker = root/"comparisons/cartpole_streamq/device/batching/worker.py"
local_output = tempfile.TemporaryDirectory()
dest = Path(local_output.name)
print("Slurm job", os.environ.get("SLURM_JOB_ID"), flush=True)
with tempfile.TemporaryDirectory() as cache, (dest/"timing.csv").open("w", newline="") as fp:
    writer = csv.writer(fp)
    writer.writerow(["mode", "first_1000_s", "total_s", "aggregate_steps_per_second_5k_to_29k"])
    for mode in ("disabled","cold","warm1","warm2","disabled2"):
        out = dest/mode
        out.mkdir()
        start = time.perf_counter()
        env = dict(os.environ, TRIAL_START=str(start),
                   PYTHONPATH=os.pathsep.join(map(str,[here.parent,worker.parent,worker.parent.parent,root])),
                   JAX_DEFAULT_MATMUL_PRECISION="highest", JAX_COMPILATION_CACHE_DIR=cache,
                   JAX_ENABLE_COMPILATION_CACHE=str(not mode.startswith("disabled")).lower(),
                   JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
        subprocess.run([sys.executable,worker,"250","0","1","2","3","4","--method","stream_sarsa_2026",
                        "--task",task,"--initial-dir",here.parent/task/"initial"],env=env,cwd=out,check=True)
        elapsed = time.perf_counter()-start
        with (out/"timing.csv").open() as f:
            t=[float(r["seconds"]) for r in csv.DictReader(f)]
        writer.writerow([mode,t[0],elapsed,120000/(t[28]-t[4])])
        fp.flush()
        print(mode, t[0], elapsed, 120000/(t[28]-t[4]), flush=True)
        if mode!="disabled":
            for ref in (dest/"disabled").glob("seed-*/*"):
                assert ref.read_bytes()==(out/ref.relative_to(dest/"disabled")).read_bytes(),ref
print("All output checks passed", flush=True)
