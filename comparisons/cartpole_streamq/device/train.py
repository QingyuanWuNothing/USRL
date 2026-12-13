"""Benchmark an identical device-resident online update, dispatched singly or by scan."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from cartpole import resets
from online import update
from usrl import nets
from usrl.agents import make_agent
from usrl.core.agent import EnvSpec

mode, seed = sys.argv[1], int(sys.argv[2])
assert mode in ("step", "scan256")
here = Path(__file__).resolve().parent
base = here.parent / "runs" / f"seed-{seed}"
weights = base / "initial.npz"
record = json.loads((base / "usrl/trial.json").read_text())
digest = hashlib.sha256(weights.read_bytes()).hexdigest()
assert digest == record["weights_sha256"]
cfg = json.loads(next((base / "usrl/native").glob("**/config.json")).read_text())
agent = make_agent(cfg["agent"], cfg["agent_cfg"], EnvSpec((4,), "discrete", n_actions=2, time_limit=1000,
                                                        suite="classic", env_id="CartPole-v1"))
total = cfg["total_steps"]
assert total == 30000 and agent.act_first and not agent.carry_action_across_reset
device, = jax.devices()
assert device.device_kind == record["device"] and device.platform == "gpu"
table = jnp.asarray(resets(seed, total + 1))
init_key, run_key, first_key = jax.random.split(jax.random.PRNGKey(seed), 3)
with np.load(weights) as orig:
    layers = [{"w": orig[f"{name}.weight"], "b": orig[f"{name}.bias"]}
              for name in ("fc_layer", "hidden_v", "fc_v")]


def shared_init(key, networks, scheme, sparsity):
    assert len(networks) == 1 and scheme == "sparse_2026" and sparsity == .95
    for layer, shared in zip(networks[0]["torso"] + networks[0]["heads"], layers, strict=True):
        for field, value in shared.items():
            assert layer[field].shape == value.shape
            layer[field] = jnp.asarray(value)
    return networks


nets.apply_init_scheme = shared_init
state = jax.jit(agent.init)(init_key)


@jax.jit
def first(st, raw):
    st, obs = agent.reset_obs(st, raw)
    st, action = agent.act(st, obs, jax.random.fold_in(first_key, 0))
    return st, obs, action


state, obs, action = first(state, table[0])
names = ["abs_td", "value", "q_step_size", "q_trace_l1"]


def one(carry, reset_table):
    return update(agent, names, run_key, carry, reset_table)


single = jax.jit(one)


def block(size):
    def run(carry, reset_table):
        def body(c, _):
            return one(c, reset_table), None
        return jax.lax.scan(body, carry, None, length=size)[0]
    return jax.jit(run)


blocks = {size: block(size) for size in (256, 232)}


@jax.jit
def finite(st):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree.leaves(st)
                              if jnp.issubdtype(a.dtype, jnp.floating)]))


carry = (state, obs, action, table[0], jnp.int32(0), jnp.int32(0), jnp.int32(0),
         jnp.zeros((1000, 5), jnp.float32))
start = float(os.environ["TRIAL_START"])
timings, episodes, diagnostics = [], [], []
for t in range(1000, total + 1, 1000):
    if mode == "step":
        for _ in range(1000):
            carry = single(carry, table)
    else:
        for size in (256, 256, 256, 232):
            carry = blocks[size](carry, table)
    log = np.asarray(carry[-1])
    assert bool(finite(carry[0])) and np.isfinite(log).all()
    episodes.extend((t-999+i, int(log[i, 0])) for i in np.flatnonzero(log[:, 0]))
    diagnostics.append([t, *log[:, 1:].mean(axis=0)])
    pd.DataFrame(episodes, columns=["step", "return"]).to_csv("episodes.csv", index=False)
    pd.DataFrame(diagnostics, columns=["step", *names]).to_csv("diagnostics.csv", index=False)
    timings.append((t, time.perf_counter() - start))
assert int(carry[6]) == total and int(carry[5]) == len(episodes)
with open("timing.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "seconds"])
    writer.writerows(timings[:-1])
Path("trial.json").write_text(json.dumps(dict(side=mode, seed=seed, steps=total, device=device.device_kind,
    weights_sha256=digest, nonfinite=[], version=jax.__version__, slurm_job=os.environ.get("SLURM_JOB_ID"))))
