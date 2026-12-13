"""Train and evaluate one task per H100 allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

task = sys.argv[1]
here = Path(__file__).resolve().parent
dest = here/task
shared = here.parent/"cartpole_streamq/device/batching"
for mode, seeds in ([(m, [s]) for s in range(5) for m in ("official","scalar")]
                    + [("vmap", list(range(5)))]):
    out = dest/"runs"/mode
    if mode != "vmap":
        out /= f"seed-{seeds[0]}"
    out.mkdir(parents=True, exist_ok=False)
    initial = dest/"initial"
    if mode == "official":
        cmd = [os.environ["TORCH_PYTHON"], here.parent/"cartpole_sarsa/official.py",
               str(seeds[0]), task, initial/f"seed-{seeds[0]}/initial.npz"]
    else:
        cmd = [sys.executable, shared/"worker.py","250",*map(str,seeds),
               "--method","stream_sarsa_2026","--task",task,"--initial-dir",initial]
    start = time.perf_counter()
    subprocess.run(cmd, cwd=out, env=dict(os.environ,TRIAL_START=str(start)), check=True)
    elapsed = time.perf_counter()-start
    (out/"trial.json").write_text(json.dumps(dict(elapsed=elapsed,seeds=seeds,job=os.environ.get("SLURM_JOB_ID"))))
    print(task,mode,seeds,elapsed,flush=True)
subprocess.run([sys.executable, shared/"evaluate.py","--root",dest,"--task",task,"--expected","60"],check=True)
