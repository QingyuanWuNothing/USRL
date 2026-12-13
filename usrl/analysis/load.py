"""Read run directories written by :mod:`usrl.runner`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _variant(run_name: str) -> str:
    """Grid tag of a sweep run name ('lamda0.9__seeds_0-9' -> 'lamda0.9'; plain runs -> '')."""
    return run_name.split("__")[0] if "__" in run_name else ""


def load_runs(root: str | Path, finished_only: bool = False) -> pd.DataFrame:
    """Concatenate every ``episodes.csv`` under ``root``.

    Columns: method, variant, env, suite, run, seed, step, return, length,
    total_steps, diverged (the seed's agent state or action became non-finite).
    ``method`` is the preset name, suffixed with the grid tag for sweep grids
    (e.g. ``stream_q_2026[layer_normFalse]``) so that each configuration is its
    own "method" for aggregation.
    """
    frames = []
    for cfg_path in Path(root).rglob("config.json"):
        run_dir = cfg_path.parent
        ep_path = run_dir / "episodes.csv"
        if not ep_path.exists():
            continue
        if finished_only:
            try:
                if not json.loads((run_dir / "status.json").read_text()).get("finished"):
                    continue
            except Exception:
                continue
        cfg = json.loads(cfg_path.read_text())
        try:
            div = json.loads((run_dir / "status.json").read_text()).get("diverged", {}) or {}
        except Exception:
            div = {}
        df = pd.read_csv(ep_path)
        if df.empty:
            continue
        df["diverged"] = df["seed"].astype(str).isin(set(div))
        variant = _variant(run_dir.name)
        df["method"] = cfg["method"] + (f"[{variant}]" if variant else "")
        df["variant"] = variant
        df["env"] = cfg["env_id"]
        df["suite"] = cfg["suite"]
        df["run"] = str(run_dir)
        df["total_steps"] = cfg["total_steps"]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["method", "variant", "env", "suite", "run", "seed", "step", "return", "length", "total_steps", "diverged"])
    return pd.concat(frames, ignore_index=True)


def learning_curves(episodes: pd.DataFrame, n_bins: int = 100) -> pd.DataFrame:
    """Per (method, env, seed): mean episodic return in ``n_bins`` equal step bins.

    Empty bins are forward-filled (then back-filled for leading empties) so that
    curves can be averaged across seeds.  Returns columns method, env, seed, bin,
    step (bin end), return.
    """
    rows = []
    for (m, e, s), g in episodes.groupby(["method", "env", "seed"]):
        T = int(g["total_steps"].iloc[0])
        edges = np.linspace(0, T, n_bins + 1)
        idx = np.clip(np.searchsorted(edges, g["step"].to_numpy(), side="left") - 1, 0, n_bins - 1)
        sums = np.bincount(idx, weights=g["return"].to_numpy(), minlength=n_bins)
        cnts = np.bincount(idx, minlength=n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            vals = sums / cnts
        vals = pd.Series(vals).ffill().bfill().to_numpy()
        rows.append(pd.DataFrame({"method": m, "env": e, "seed": s, "bin": np.arange(n_bins), "step": edges[1:], "return": vals}))
    if not rows:
        return pd.DataFrame(columns=["method", "env", "seed", "bin", "step", "return"])
    return pd.concat(rows, ignore_index=True)
