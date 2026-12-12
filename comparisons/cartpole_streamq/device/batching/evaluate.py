"""Frozen policies, paired held-out resets, independent Gymnasium episodes."""
import argparse
import csv
import hashlib
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from policy import NAMES
from usrl import nets

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--expected", type=int, default=100)
parser.add_argument("--task", default="CartPole-v1")
args = parser.parse_args()
root = args.root
out = root/"runs"
assert gym.__version__ == "1.2.3"
held_out = np.arange(10000,10032)
envs = [gym.make(args.task, max_episode_steps=1000) for _ in held_out]
net = nets.make_netdef("mlp",envs[0].observation_space.shape,[int(envs[0].action_space.n)],[128,128],True,"leaky_relu")


@jax.jit
def greedy(weights, mean, variance, observations):
    def choose(obs):
        z = (obs - mean) / jnp.sqrt(variance + 1e-8)
        return jnp.argmax(nets.net_apply(net, weights, z)[0])
    return jax.vmap(choose)(observations)


def evaluate(f):
    layers = [{k:f[f"{name}_{k}"] for k in ("w","b")} for name in NAMES]
    weights = {"torso":layers[:2], "heads":layers[2:]}
    obs = np.stack([e.reset(seed=int(s))[0] for e,s in zip(envs,held_out)])
    counts = np.zeros(len(obs),int)
    alive = np.ones(len(obs),bool)
    mean = f["mean"]
    var = f["moment"]/(f["count"]-1)
    assert f["count"] > 1 and (var >= 0).all()
    while alive.any():
        actions = np.asarray(greedy(weights,mean,var,obs))
        for i in np.flatnonzero(alive):
            obs[i],reward,term,trunc,_ = envs[i].step(int(actions[i]))
            counts[i] += int(reward)
            alive[i] = not(term or trunc)
    return counts


cache = {}
paths = sorted(out.rglob("policy-*.npz"))
assert len(paths) == args.expected, len(paths)
with (root/"evaluation.csv").open("w",newline="") as fd:
    writer = csv.writer(fd)
    writer.writerow(["mode","train_seed","step","eval_seed","return","policy_sha256"])
    for path in paths:
        mode = path.relative_to(out).parts[0]
        seed = int(path.parent.name.split("-")[1])
        step = int(path.stem.split("-")[1])
        with np.load(path) as f:
            digest = hashlib.sha256(b"".join(f[k].tobytes() for k in sorted(f.files))).hexdigest()
            if digest not in cache:
                cache[digest] = evaluate(f)
        writer.writerows((mode,seed,step,s,int(v),digest) for s,v in zip(held_out,cache[digest]))
    print(len(paths),"checkpoints;",len(cache),"distinct frozen policies evaluated",flush=True)
for env in envs:
    env.close()
