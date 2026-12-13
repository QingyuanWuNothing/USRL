"""Aggregate three paired H100 seeds per CartPole preset."""
import argparse
import json

from pathlib import Path
from .summarize import compare_runs, write


def summarize(root, out):
    rows = []
    for method in sorted(root.iterdir()):
        for seed in range(3):
            dirs = [method / str(seed) / arm for arm in ("off", "on")]
            runs = [p / method.name / "JAX_CartPole-v1" / f"seed_{seed}" for p in dirs]
            checks = compare_runs(*runs, seed)
            row = dict(method=method.name, **checks)
            for arm, directory, run in zip(("off", "on"), dirs, runs):
                status = json.loads((run / "status.json").read_text())
                assert status["step"] == 10000 and status["finished"] and not status["diverged"]
                timing = json.loads((directory / "timing.json").read_text())
                row[f"compile_{arm}"] = sum(x["backend_compile"] for x in timing["compiles"])
                row[f"execute_{arm}"] = timing["execute"]
                row[f"wall_{arm}"] = float((directory / "elapsed").read_text())
            rows.append(row)
    write(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
