"""Same one-transition learner and logging cadence for scalar and seed-vmapped scans."""
import argparse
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
from policy import NAMES, STEPS, save_policy
from usrl.agents import make_agent
from usrl.core.agent import EnvSpec

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("width", type=int)
parser.add_argument("seeds", nargs="+", type=int)
parser.add_argument("--method", choices=["stream_q_2026", "stream_sarsa_2026"], default="stream_q_2026")
parser.add_argument("--task", choices=["CartPole-v1", "Acrobot-v1", "MountainCar-v0"], default="CartPole-v1")
parser.add_argument("--initial-dir", type=Path)
args = parser.parse_args()
obs_size, actions = {"CartPole-v1": (4, 2), "Acrobot-v1": (6, 3), "MountainCar-v0": (2, 3)}[args.task]
observe = lambda x: x
options = {}
if args.task != "CartPole-v1":
    from dynamics import acrobot, acrobot_obs, mountain_car, reset_states
    resets = lambda seed, n: reset_states(args.task, seed, n)
    is_acrobot = args.task == "Acrobot-v1"
    if is_acrobot:
        observe = acrobot_obs
    options = dict(step_fn=acrobot if is_acrobot else mountain_car, observe=observe,
                   episode_metric=lambda length, term: -length + (term if is_acrobot else 0))
width, seeds = args.width, args.seeds
batch = len(seeds) > 1
sizes = [250]*4 if width == 250 else [256]*3 + [232]
assert width in (250, 256) and (not batch or seeds == list(range(5)))
device, = jax.devices()
assert device.device_kind == "NVIDIA H100 80GB HBM3" and device.platform == "gpu"
cfg = json.loads(next((root / "runs/seed-0/usrl/native").glob("**/config.json")).read_text())
from usrl.config import load_preset, resolve
resolved = resolve(load_preset(args.method), "classic", args.task)
agent_cfg = dict(resolved["agent_cfg"], total_steps=cfg["total_steps"], x64=resolved["x64"])
if args.method == "stream_sarsa_2026":
    assert agent_cfg["backup"] == "sampled" and agent_cfg["trace_cut"] == "none"
agent = make_agent(resolved["agent"], agent_cfg, EnvSpec((obs_size,), "discrete", n_actions=actions, time_limit=1000,
                                                       suite="classic", env_id=args.task))
names = ["abs_td", "value", "q_step_size", "q_trace_l1"]
total = cfg["total_steps"]


def inputs(seed):
    initial = args.initial_dir or root / "runs"
    with np.load(initial / f"seed-{seed}/initial.npz") as f:
        layers = [{"w": f[name+".weight"], "b": f[name+".bias"]} for name in NAMES]
    return jax.random.PRNGKey(seed), resets(seed, total+1), {"torso": layers[:2], "heads": layers[2:]}


def init(key, table, params):
    k0, k1, k2 = jax.random.split(key, 3)
    state = agent.init(k0)
    state["q"] = params  # Optimizer moments and traces start at zero.
    state, obs = agent.reset_obs(state, observe(table[0]))
    state, act = agent.act(state, obs, jax.random.fold_in(k2, 0))
    zero = jnp.int32(0)
    return (state, obs, act, table[0], zero, zero, zero, jnp.zeros((1000, 5), jnp.float32)), k1


def compile_scan(length):
    def run(carry, table, key):
        return jax.lax.scan(lambda c, _: (update(agent, names, key, c, table, **options), None),
                            carry, None, length=length)[0]
    return jax.jit(jax.vmap(run) if batch else run)


def isfinite(st):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(st)
                              if jnp.issubdtype(x.dtype, jnp.floating)]))


packed = [inputs(seed) for seed in seeds]
key, table, params = (jax.tree.map(lambda *x: jnp.stack(x), *packed) if batch
                      else jax.tree.map(jnp.asarray, packed[0]))
carry, key = jax.jit(jax.vmap(init) if batch else init)(key, table, params)
blocks = {n: compile_scan(n) for n in set(sizes)}
check = jax.jit(isfinite)
start = float(os.environ["TRIAL_START"])
episodes = [[] for _ in seeds]
diagnostics = [[] for _ in seeds]
timings = []
for seed in seeds:
    Path(f"seed-{seed}").mkdir(exist_ok=True)
for t in range(1000, total+1, 1000):
    for n in sizes:
        carry = blocks[n](carry, table, key)
    logs = np.asarray(carry[-1]).reshape(len(seeds), 1000, 5)
    assert bool(check(carry[0])) and np.isfinite(logs).all()
    for i, (seed, log) in enumerate(zip(seeds, logs)):
        dest = Path(f"seed-{seed}")
        episodes[i].extend((t-999+j, int(log[j, 0])) for j in np.flatnonzero(log[:, 0]))
        diagnostics[i].append([t, *log[:, 1:].mean(axis=0)])
        pd.DataFrame(episodes[i], columns=["step","return"]).to_csv(dest/"episodes.csv",index=False)
        pd.DataFrame(diagnostics[i], columns=["step",*names]).to_csv(dest/"diagnostics.csv",index=False)
        if t in STEPS:
            state = carry[0]
            policy = {k: state[k] for k in ("q","obs_norm")}
            if batch:
                policy = jax.tree.map(lambda x: x[i], policy)
            save_policy(dest/f"policy-{t}.npz", policy)
    timings.append([t, time.perf_counter()-start])
assert np.all(np.asarray(carry[6]) == total)
np.testing.assert_array_equal(np.asarray(carry[5]).reshape(-1), [len(e) for e in episodes])
pd.DataFrame(timings,columns=["step","seconds"]).to_csv("timing.csv",index=False)
