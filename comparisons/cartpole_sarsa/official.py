"""Pinned author training loop with CUDA placement, probes and snapshot output."""
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

root = Path(__file__).resolve().parent
seed = int(sys.argv[1])
assert torch.cuda.get_device_name(0) == "NVIDIA H100 80GB HBM3"
assert gym.__version__ == "1.2.3" and np.__version__ == "1.26.4"
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
source = (root/"upstream/stream_sarsa.py").read_text()
assert hashlib.sha256(source.encode()).hexdigest() == "6076904f230054550ac389341327a5ce0afd622bf49d7987c12d3aec7dd7746a"
sys.path.insert(0,str(root.parent/"cartpole_streamq/upstream"))
task = sys.argv[2] if len(sys.argv) > 2 else "CartPole-v1"
initial_path = (Path(sys.argv[3]) if len(sys.argv) > 3 else root.parent/f"cartpole_streamq/runs/seed-{seed}/initial.npz")
timings = []
start = float(os.environ["TRIAL_START"])


def check_init(agent):
    if not initial_path.exists():
        initial_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(initial_path, **{n: p.detach().cpu().numpy() for n,p in agent.named_parameters()})
    initial = np.load(initial_path)
    for name,p in agent.named_parameters():
        assert p.is_cuda
        np.testing.assert_array_equal(p.detach().cpu().numpy(),initial[name])


def record(t, agent, normalizer):
    tensors = list(agent.parameters())
    for slots in agent.optimizer.state.values():
        tensors.extend(slots.values())
    assert torch.stack([p.isfinite().all() for p in tensors]).all().item()
    if t in (10000,20000,25000,30000):
        stats = normalizer.obs_stats
        data = dict(mean=stats.mean,moment=stats.p,count=np.float32(stats.count))
        for name,p in agent.named_parameters():
            layer,field = name.split(".")
            data[layer+("_w" if field=="weight" else "_b")] = p.detach().cpu().numpy()
        np.savez(f"policy-{t}.npz",**data)
    torch.cuda.synchronize()
    timings.append([t,time.perf_counter()-start])


def replace(old,new,count=1):
    global source
    assert source.count(old)==count
    source=source.replace(old,new)


replace("        self.optimizer = StreamingOptimizer(", '        self.to("cuda")\n        self.optimizer = StreamingOptimizer(')
replace("dtype=torch.float32)",'dtype=torch.float32, device="cuda")',5)
replace("dtype=torch.int64)",'dtype=torch.int64, device="cuda")',2)
replace("info['episode']['r'][0]", "float(np.asarray(info['episode']['r']).item())",2)
replace("    if debug:\n        print(\"seed:", "    check_init(agent)\n    if debug:\n        print(\"seed:")
replace("    env.close()", "        if t % 1000 == 0:\n            record(t, agent, observation_normalizer)\n    env.close()")
ns=dict(__name__="author_sarsa",check_init=check_init,record=record)
exec(compile(source,str(root/"upstream/stream_sarsa.py"),"exec"),ns)
ns["main"](task,seed,3e-4,.99,.8,.99995,30000,.01,1.,.2,128,False,sparsity=.95)
import pickle
returns,ends,env_name=pickle.loads(next(Path.cwd().glob("data_stream_sarsa*/seed_*.pkl")).read_bytes())
assert env_name==task
for name,header,rows in [("episodes.csv",["step","return"],zip(ends,returns)),
                         ("timing.csv",["step","seconds"],timings)]:
    with open(name,"w",newline="") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
