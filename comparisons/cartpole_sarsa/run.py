import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
shared=root.parent/"cartpole_streamq/device/batching"
out=root/"runs"
gpu_model = subprocess.check_output([sys.executable, "-c",
    "import jax; print(jax.devices('gpu')[0].device_kind)"], text=True).strip()

def trial(method,seeds):
    dest=out/method
    if method!="vmap":
        dest/=f"seed-{seeds[0]}"
    dest.mkdir(parents=True,exist_ok=False)
    if method=="official":
        cmd=[os.environ["TORCH_PYTHON"],root/"official.py",str(seeds[0])]
    else:
        cmd=[sys.executable,shared/"worker.py","250",*map(str,seeds),"--method","stream_sarsa_2026"]
    start=time.perf_counter()
    subprocess.run(cmd,cwd=dest,env=dict(os.environ,TRIAL_START=str(start)),check=True)
    elapsed=time.perf_counter()-start
    hashes=[hashlib.sha256((root.parent/f"cartpole_streamq/runs/seed-{s}/initial.npz").read_bytes()).hexdigest() for s in seeds]
    (dest/"trial.json").write_text(json.dumps(dict(elapsed=elapsed,seeds=seeds,method=method,hashes=hashes,
            gpu=gpu_model,job=os.environ.get("SLURM_JOB_ID")),indent=2))
    print(method,seeds,elapsed,flush=True)

for seed in range(5):
    for method in (("official","scalar") if seed%2==0 else ("scalar","official")):
        trial(method,[seed])
trial("vmap",list(range(5)))
subprocess.run([sys.executable,shared/"evaluate.py","--root",root,"--expected","60"],check=True)
