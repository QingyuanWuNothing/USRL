"""Replay the prior USRL Gym trial with an observational checkpoint hook."""
import inspect
import os
from pathlib import Path
import runpy
import sys
import time

import jax
from policy import save_policy, STEPS
from usrl import runner

root = Path(__file__).resolve().parents[2]
seed = int(sys.argv[1])
source = inspect.getsource(runner.run)
marker = "        if checkpoint_interval and t % checkpoint_interval == 0:"
assert source.count(marker)==1
hook = '        if t in STEPS:\n            save_policy(Path(f"policy-{t}.npz"), jax.tree.map(lambda x: x[0], state))\n'
scope = dict(vars(runner), save_policy=save_policy, STEPS=STEPS)
exec(compile(source.replace(marker,hook+marker),str(runner.__file__),"exec"),scope)
runner.run = scope["run"]
os.environ.update(OFFICIAL_SRC=str(root/"upstream"),INITIAL_WEIGHTS=str(root/f"runs/seed-{seed}/initial.npz"),
                  TRIAL_START=str(time.perf_counter()))
sys.argv=[str(root/"trial.py"),"usrl",str(seed),"30000"]
runpy.run_path(sys.argv[0],run_name="__main__")
