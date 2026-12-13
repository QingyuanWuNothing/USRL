"""Summarize each packing run against its own single-seed measurement."""
import sys
from pathlib import Path

import pandas as pd


def summarize(paths):
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if "run_id" not in frame:  # Legacy output has one run per file.
            frame["run_id"] = str(Path(path).resolve())
            frame["exit_code"] = 0
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    rows["seeds"] = rows.seeds_in_process * rows.processes
    keys = ["run_id", "task", "method"]
    records = []
    for key, group in rows.groupby(keys + ["layout", "seeds"], sort=False, dropna=False):
        run_id, _, _, layout, seeds = key
        expected = seeds if layout == "shared" else 1
        complete = sorted(group.process) == list(range(expected)) and (group.processes == expected).all()
        successful = group.exit_code.eq(0)
        valid = pd.notna(run_id) and complete and successful.all() and group.late_start.eq(0).all()
        record = dict(zip(keys + ["layout", "seeds"], key))
        record.update(valid=valid, reported=int(successful.sum()), failed=int((~successful).sum()),
                      late_starts=group.late_start.sum(min_count=1),
                      seed_steps_per_s=group.seed_steps_per_s.sum() if valid else None,
                      slowest_process_steps_per_s=group.steps_per_s.min() if valid else None,
                      compile_s=group.compile_s.max() if valid else None,
                      peak_gpu_mb=group.peak_gpu_mb.sum(min_count=len(group)) if valid else None)
        records.append(record)
    table = pd.DataFrame(records)
    for column in ("seed_steps_per_s", "slowest_process_steps_per_s", "compile_s", "peak_gpu_mb"):
        table[column] = pd.to_numeric(table[column])
    alone = table.loc[(table.layout == "alone") & (table.seeds == 1) & table.valid,
                      keys + ["seed_steps_per_s"]].rename(columns={"seed_steps_per_s": "baseline"})
    table = table.merge(alone, on=keys, how="left")
    table["speedup_vs_alone"] = (table.seed_steps_per_s / table.pop("baseline")).round(2)
    return table


if __name__ == "__main__":
    files = [f for a in sys.argv[1:] for f in ([a] if a.endswith(".csv") else sorted(map(str, Path(a).glob("*.csv"))))]
    print(summarize(files).to_string(index=False, na_rep=""))
