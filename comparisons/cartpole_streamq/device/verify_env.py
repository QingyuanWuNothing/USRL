import json
import sys
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
from cartpole import resets, transition

assert gym.__version__ == "1.2.3"
step = jax.jit(transition)
env = gym.make("CartPole-v1", max_episode_steps=1000)
worst = 0.
counts = {"termination_only": 0, "truncation_only": 0, "both": 0}
n = 0
for seed in range(32):
    rng = np.random.default_rng(seed + 91)
    table = resets(seed, 4)
    for episode in range(4):
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        np.testing.assert_array_equal(obs, table[episode])
        raw = table[episode]
        age = 0
        if episode in (2, 3):
            env._elapsed_steps = age = 999
            if episode == 3:
                env.unwrapped.state = np.array([2.39, 2., 0., 0.])
                raw = env.unwrapped.state.astype(np.float32)
        for action in rng.integers(2, size=1000):
            obs, reward, term, trunc, _ = env.step(int(action))
            raw, r, te, tr = step(raw, action, age)
            worst = max(worst, float(np.max(np.abs(np.asarray(raw) - obs))))
            np.testing.assert_allclose(raw, obs, rtol=0., atol=1e-5)
            assert (float(r), bool(te), bool(tr)) == (reward, term, trunc)
            n += 1
            age += 1
            if term or trunc:
                counts["both" if term and trunc else "termination_only" if term else "truncation_only"] += 1
                break
assert all(counts.values())
env.close()
Path(sys.argv[1]).write_text(json.dumps(dict(transitions=n, max_abs_error=worst, **counts), indent=2))
