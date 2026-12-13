from pathlib import Path
import json
import os
import statistics
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
out = root / "runs"


def trial(folder, width, seeds):
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    subprocess.run([sys.executable, root/"worker.py", str(width), *map(str,seeds)], cwd=folder,
                   env=dict(os.environ, TRIAL_START=str(start)), check=True)
    seconds = time.perf_counter()-start
    (folder/"trial.json").write_text(json.dumps(dict(elapsed=seconds, width=width, seeds=seeds,
            job=os.environ.get("SLURM_JOB_ID"), node=os.uname().nodename),indent=2))
    print(folder.relative_to(root), seconds, flush=True)
    return seconds


times = {250: [],256: []}
for seed in range(5):
    for width in ((250,256) if seed%2==0 else (256,250)):
        times[width].append(trial(out/f"scan{width}"/f"trial-{seed}", width, [seed]))
winner = min(times, key=lambda w: statistics.mean(times[w]))
(out/"selection.json").write_text(json.dumps(dict(width=winner,times=times),indent=2))
# Fresh sequential control and vmap are timed as complete groups on one allocation.
for mode in ("vmap", "serial"):
    start = time.perf_counter()
    groups = [list(range(5))] if mode=="vmap" else [[i] for i in range(5)]
    for i, group in enumerate(groups):
        trial(out/mode/f"trial-{i}", winner, group)
    (out/mode/"group.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,width=winner)))
for seed in range(5):
    dest=out/"gym"/f"seed-{seed}"
    dest.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable, root/"gym_checkpoints.py",str(seed)], cwd=dest,check=True)
subprocess.run([sys.executable,root/"evaluate.py"],check=True)
