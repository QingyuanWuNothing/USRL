"""Counterbalanced fresh-process timings, including interpreter startup and exit."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

seed = int(sys.argv[1])
steps = 30000
root = Path(__file__).resolve().parent
pair = Path(os.environ["PAIR_OUTPUT"]) / f"seed-{seed}"
pair.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, INITIAL_WEIGHTS=str(pair / "initial.npz"))
interpreters = {"official": os.environ["TORCH_PYTHON"], "usrl": sys.executable}
subprocess.run([interpreters["official"], root / "trial.py", "prepare", str(seed), str(steps)], env=env, check=True)
order = ["official", "usrl"] if seed % 2 == 0 else ["usrl", "official"]
for side in order:
    dest = pair / side
    dest.mkdir(exist_ok=True)
    start = time.perf_counter()
    subprocess.run([interpreters[side], root / "trial.py", side, str(seed), str(steps)],
                   cwd=dest, env=dict(env, TRIAL_START=str(start)), check=True)
    elapsed = time.perf_counter() - start
    with (dest / "timing.csv").open("a", newline="") as f:
        csv.writer(f).writerow([steps, elapsed])
    record = json.loads((dest / "trial.json").read_text())
    record.update(elapsed=elapsed, order=order, slurm_job=os.environ.get("SLURM_JOB_ID"),
                  node=os.uname().nodename)
    (dest / "trial.json").write_text(json.dumps(record, indent=2))
    print(seed, side, elapsed, flush=True)
