import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
seed = int(sys.argv[1])
pair = root / "runs" / f"seed-{seed}"
pair.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, root / "verify_env.py", pair / "parity.json"], check=True)
for mode in (["step", "scan256"] if seed % 2 == 0 else ["scan256", "step"]):
    dest = pair / mode
    dest.mkdir(exist_ok=True)
    start = time.perf_counter()
    subprocess.run([sys.executable, root / "train.py", mode, str(seed)], cwd=dest,
                   env=dict(os.environ, TRIAL_START=str(start)), check=True)
    elapsed = time.perf_counter() - start
    with (dest / "timing.csv").open("a", newline="") as f:
        csv.writer(f).writerow([30000, elapsed])
    record = json.loads((dest / "trial.json").read_text())
    record["elapsed"] = elapsed
    (dest / "trial.json").write_text(json.dumps(record, indent=2))
    print(seed, mode, elapsed, flush=True)
