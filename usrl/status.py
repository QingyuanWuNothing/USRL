"""Summarize sweep progress as JSON for the project control-room page.

    usrl-status                      # all sweeps/*.yaml, printed as JSON
    usrl-status sweeps/replicate_2026_minatar.yaml --out status.json

Paste the output into the control room's "Import status" box (or let Claude
write it to the page's database).  Per sweep it reports job counts (finished /
running / stale / not started) and mean progress; per (method, suite) it reports
the same over all sweeps that contain that pair.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

import yaml

from .config import REPO_ROOT
from .envs import infer_suite
from .slurm import expand, job_dir


def _job_state(sweep: dict, job: dict, stale_after: float) -> tuple[str, float]:
    st = job_dir(sweep, job) / "status.json"
    if not st.exists():
        return "not_started", 0.0
    try:
        s = json.loads(st.read_text())
    except Exception:
        return "running", 0.0
    frac = min(1.0, s.get("step", 0) / max(s.get("total_steps", 1), 1))
    if s.get("finished"):
        return "finished", 1.0
    age = time.time() - st.stat().st_mtime
    return ("stale" if age > stale_after else "running"), frac


def summarize(sweep_files: list[str], stale_hours: float = 6.0) -> dict:
    sweeps, pairs = [], defaultdict(lambda: defaultdict(float))
    for f in sweep_files:
        sweep = yaml.safe_load(open(f))
        sweep.setdefault("name", Path(f).stem)
        counts, prog = defaultdict(int), 0.0
        jobs = expand(sweep, strict=False)
        tuning = bool(sweep.get("search"))  # hyperparameter searches are not replication cells
        for job in jobs:
            state, frac = _job_state(sweep, job, stale_hours * 3600)
            counts[state] += 1
            prog += frac
            if tuning:
                continue
            p = pairs[(job["method"], infer_suite(job["env"]))]
            p["jobs"] += 1
            p[state] += 1
            p["progress"] += frac
        sweeps.append({
            "name": sweep["name"],
            "file": str(Path(f).resolve().relative_to(REPO_ROOT)) if Path(f).resolve().is_relative_to(REPO_ROOT) else f,
            "jobs": len(jobs),
            "finished": counts["finished"],
            "running": counts["running"],
            "stale": counts["stale"],
            "not_started": counts["not_started"],
            "progress": round(prog / max(len(jobs), 1), 4),
        })
    pair_rows = [
        {"method": m, "suite": s, "jobs": int(v["jobs"]), "finished": int(v["finished"]), "running": int(v["running"]),
         "stale": int(v["stale"]), "progress": round(v["progress"] / max(v["jobs"], 1), 4)}
        for (m, s), v in sorted(pairs.items())
    ]
    return {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "sweeps": sweeps, "pairs": pair_rows}


def main(argv=None):
    p = argparse.ArgumentParser(description="Summarize sweep progress as JSON.")
    p.add_argument("sweeps", nargs="*", help="sweep files (default: sweeps/*.yaml)")
    p.add_argument("--stale-hours", type=float, default=6.0, help="unfinished jobs not updated for this long count as stale")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    files = args.sweeps or sorted(glob.glob(str(REPO_ROOT / "sweeps" / "*.yaml")))
    text = json.dumps(summarize(files, args.stale_hours), indent=1)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
