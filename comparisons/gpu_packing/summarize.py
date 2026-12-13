"""Summarize probe rows: seed-steps per second of each layout, relative to one seed alone."""
import sys
from pathlib import Path

import pandas as pd


def summarize(paths):
    rows = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    rows["seeds"] = rows["seeds_in_process"] * rows["processes"]
    groups = rows.groupby(["task", "method", "layout", "seeds"], sort=False)
    table = groups.agg(seed_steps_per_s=("seed_steps_per_s", "sum"), slowest_process_steps_per_s=("steps_per_s", "min"),
                       compile_s=("compile_s", "max"), peak_gpu_mb=("peak_gpu_mb", "sum"),
                       late_starts=("late_start", "sum"), reported=("process", "count")).reset_index()
    alone = table[table.layout == "alone"].set_index(["task", "method"])["seed_steps_per_s"]
    table["speedup_vs_alone"] = [round(r.seed_steps_per_s / alone[(r.task, r.method)], 2) for r in table.itertuples()]
    # A shared group is only valid if every process reported and none missed the common start.
    table["valid"] = (table.late_starts == 0) & ((table.layout != "shared") | (table.reported == table.seeds))
    return table


if __name__ == "__main__":
    files = [f for a in sys.argv[1:] for f in ([a] if a.endswith(".csv") else sorted(map(str, Path(a).glob("*.csv"))))]
    print(summarize(files).to_string(index=False))
