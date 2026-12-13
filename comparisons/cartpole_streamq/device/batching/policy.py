import numpy as np

STEPS = (10000, 20000, 25000, 30000)
NAMES = ("fc_layer", "hidden_v", "fc_v")


def save_policy(path, state):
    norm = state["obs_norm"]
    arrays = dict(mean=np.asarray(norm.mean), moment=np.asarray(norm.p), count=np.asarray(norm.count))
    for layer, name in zip(state["q"]["torso"] + state["q"]["heads"], NAMES, strict=True):
        for field in ("w", "b"):
            arrays[f"{name}_{field}"] = np.asarray(layer[field])
    np.savez(path, **arrays)
