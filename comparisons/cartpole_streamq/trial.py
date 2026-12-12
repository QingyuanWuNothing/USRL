"""One fresh process per seed and implementation. Run via pair.py."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np

side, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
reference = Path(os.environ["OFFICIAL_SRC"])
sys.path.insert(0, str(reference))
source = (reference / "stream_q.py").read_text()
assert hashlib.sha256(source.encode()).hexdigest() == "327d561535f60bdadc961bbba8f5db606fff7e2195aa917c609ba6eb1b1a21b4"
assert gym.__version__ == "1.2.3" and np.__version__ == "1.26.4"
weights_path = Path(os.environ["INITIAL_WEIGHTS"])
if side == "prepare":
    import torch
    from stream_q import StreamQ

    torch.manual_seed(seed)
    agent = StreamQ(n_obs=4, n_actions=2, total_steps=steps)
    np.savez(weights_path, **{k: v.detach().numpy() for k, v in agent.named_parameters()})
    sys.exit(0)

initial = np.load(weights_path)
start = float(os.environ["TRIAL_START"])
episodes, milestones = [], []
clock = {"steps": 0}
make = gym.make


class Record(gym.Wrapper):
    def reset(self, **kwargs):
        self.raw_return = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        t = clock["steps"]
        if t and t % 1000 == 0:
            milestones.append((t, time.perf_counter() - start))
        obs, reward, term, trunc, info = self.env.step(action)
        clock["steps"] = t + 1
        self.raw_return += float(reward)
        if term or trunc:
            episodes.append((t + 1, self.raw_return))
        return obs, reward, term, trunc, info


def matched_env(*args, **kwargs):
    env = make(*args, **kwargs)
    assert env.spec.id == "CartPole-v1" and env.spec.max_episode_steps == 1000
    return Record(env)


gym.make = matched_env
if side == "official":
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.cuda.get_device_name(0)
    assert device == "NVIDIA H100 80GB HBM3"
    # Initialize with the author's seeded CPU initializer, then transfer before
    # constructing the optimizer. Only tensor placement and Gym scalar access change.
    old = "        self.optimizer = StreamingOptimizer("
    assert source.count(old) == 1 and source.count("torch.as_tensor(") == 6
    source = source.replace(old, '        self.to("cuda")\n' + old)
    source = source.replace("dtype=torch.float32)", 'dtype=torch.float32, device="cuda")')
    source = source.replace("dtype=torch.int64)", 'dtype=torch.int64, device="cuda")')
    source = source.replace("info['episode']['r'][0]", "float(np.asarray(info['episode']['r']).item())")
    namespace = {"__name__": "official_stream_q"}
    exec(compile(source, str(reference / "stream_q.py"), "exec"), namespace)
    base = namespace["StreamQ"]
    nonfinite = []

    class CheckedQ(base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            for name, param in self.named_parameters():
                assert param.is_cuda
                np.testing.assert_array_equal(param.detach().cpu().numpy(), initial[name])

        def update_params(self, *args):
            super().update_params(*args)
            if clock["steps"] % 1000 == 0:
                tensors = list(self.parameters())
                for state in self.optimizer.state.values():
                    tensors.extend(state.values())
                if not torch.stack([v.isfinite().all() for v in tensors]).all().item():
                    nonfinite.append(clock["steps"])

    # Keep the original class binding used by the author's explicit super().
    from types import FunctionType
    main = FunctionType(namespace["main"].__code__, dict(namespace, StreamQ=CheckedQ),
                        argdefs=namespace["main"].__defaults__)
    main("CartPole-v1", seed, 3e-4, 0.99, 0.8, 0.99995, steps,
                      0.01, 1.0, 0.2, 128, False, sparsity=0.95)
    torch.cuda.synchronize()
    version = torch.__version__
else:
    import jax
    import jax.numpy as jnp
    from usrl import nets, runner

    gpu, = jax.devices()
    device = gpu.device_kind
    assert gpu.platform == "gpu" and device == "NVIDIA H100 80GB HBM3"

    def shared_initialization(key, networks, scheme, sparsity):
        assert len(networks) == 1 and scheme == "sparse_2026" and sparsity == 0.95
        layers = networks[0]["torso"] + networks[0]["heads"]
        for layer, name in zip(layers, ["fc_layer", "hidden_v", "fc_v"], strict=True):
            for target, field in [("w", "weight"), ("b", "bias")]:
                value = initial[f"{name}.{field}"]
                assert value.shape == layer[target].shape
                layer[target] = jnp.asarray(value)
        return networks

    nets.apply_init_scheme = shared_initialization
    output = runner.run("stream_q_2026", "CartPole-v1", [seed], total_steps=steps,
                        out_dir="native", log_interval=1000, verbose=False)
    status = json.loads((output / "status.json").read_text())
    assert status["finished"]
    nonfinite = list(status["diverged"].values())
    jax.effects_barrier()
    version = jax.__version__

assert clock["steps"] == steps
for filename, columns, rows in [("episodes.csv", ["step", "return"], episodes),
                                ("timing.csv", ["step", "seconds"], milestones)]:
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
Path("trial.json").write_text(json.dumps(dict(seed=seed, side=side, steps=steps, version=version,
    device=device, gymnasium=gym.__version__, numpy=np.__version__, nonfinite=nonfinite,
    weights_sha256=hashlib.sha256(weights_path.read_bytes()).hexdigest())))
