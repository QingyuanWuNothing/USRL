"""Summarize the probe and independent production CLI outputs from two Slurm arrays."""
import argparse
import csv
import json
import pickle
from pathlib import Path

import jax
import numpy as np


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def training_dir(root, arm, seed):
    path = root / arm / str(seed) / "stream_ac_2026" / "JAX_CartPole-v1" / f"seed_{seed}"
    status = json.loads((path / "status.json").read_text())
    assert status["finished"] and status["step"] == 10000 and not status["diverged"]
    return path


def verify(root, seed):
    old, new = [training_dir(root, arm, seed) for arm in ("original", "pi")]
    return compare_runs(old, new, seed)


def compare_runs(old, new, seed):
    episodes_equal = (old / "episodes.csv").read_bytes() == (new / "episodes.csv").read_bytes()
    a, b = [np.genfromtxt(p / "diagnostics.csv", delimiter=",", skip_header=1) for p in (old, new)]
    diag_close = np.allclose(a, b, rtol=1e-5, atol=1e-6)
    checkpoints = [pickle.loads((p / "checkpoint.pkl").read_bytes()) for p in (old, new)]
    trees = [(d["carry"], d["acc"]) for d in checkpoints]
    assert jax.tree.structure(trees[0]) == jax.tree.structure(trees[1])
    max_abs = 0.
    close = True
    for x, y in zip(*(jax.tree.leaves(t) for t in trees), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and x.dtype == y.dtype
        if np.issubdtype(x.dtype, np.floating):
            max_abs = max(max_abs, float(np.max(np.abs(x - y))))
            close &= np.allclose(x, y, rtol=1e-5, atol=1e-6)
        else:
            close &= np.array_equal(x, y)
    return dict(seed=seed, episodes_exact=episodes_equal, diagnostics_close=diag_close,
                carry_and_acc_close=close, max_abs_float_difference=max_abs)


def summarize(probe, cli, out):
    timings, passes, checks = [], [], []
    for arm in ("original", "pi", "v", "sarsa"):
        for seed in range(3):
            data = json.loads((probe / arm / str(seed) / "timing.json").read_text())
            block, = data["compiles"]
            timings.append(dict(arm=arm, seed=seed, **block, execute=data["execute"], probe_total=data["total"]))
        with (probe / arm / "profile/passes.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        passes.extend(dict(arm=arm, **r) for r in rows if r["pass"] == "priority-fusion")
    cli_times = []
    for seed in range(3):
        for arm in ("original", "pi"):
            cli_times.append(dict(arm=arm, seed=seed, wall_seconds=float((cli / arm / str(seed) / "elapsed").read_text())))
        for label, path in (("probe", probe), ("cli", cli)):
            checks.append(dict(run=label, **verify(path, seed)))
    write(out / "timings.csv", timings)
    write(out / "fusion.csv", passes)
    write(out / "cli.csv", cli_times)
    write(out / "equivalence.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("probe", "cli", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summarize(args.probe, args.cli, args.out)
