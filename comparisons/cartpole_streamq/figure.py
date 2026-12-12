"""Regenerate the figure and per-seed summary from the 10 recorded trials."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

root = Path(__file__).resolve().parent
x = np.arange(1000, 30001, 1000)
sides = {"official": ("Official · PyTorch", "#B65116"), "usrl": ("USRL · JAX", "#1765A1")}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
rows = []
for side, (label, color) in sides.items():
    returns, variability, times = [], [], []
    for seed in range(5):
        folder = root / "runs" / f"seed-{seed}" / side
        record = json.loads((folder / "trial.json").read_text())
        assert record["side"] == side and record["steps"] == x[-1] and record["seed"] == seed
        ep = np.genfromtxt(folder / "episodes.csv", delimiter=",", skip_header=1)
        t, r = ep.T
        assert np.isfinite(r).all() and np.all(np.diff(np.r_[0, t]) == r)
        timing = np.loadtxt(folder / "timing.csv", delimiter=",", skiprows=1)
        np.testing.assert_array_equal(timing[:, 0], x)
        assert np.all(np.diff(timing[:, 1]) > 0)
        elapsed = timing[:, 1]
        windows = [r[(t > step - 3000) & (t <= step)] for step in x]
        assert min(map(len, windows)) >= 2
        returns.append([w.mean() for w in windows])
        variability.append([w.std(ddof=1) for w in windows])
        times.append(elapsed)
        rows.append(dict(side=side, seed=seed, episodes=len(t),
                         final_return=r[t > 25000].mean(),
                         final_within_seed_sd=r[t > 25000].std(ddof=1), total_seconds=elapsed[-1],
                         steady_steps_per_sec=24000 / (elapsed[28] - elapsed[4]),
                         nonfinite_checks_detected=bool(record["nonfinite"]),
                         initial_weights=record["weights_sha256"], slurm_job=record["slurm_job"]))
    for ax, values in zip(axes, (returns, variability, times)):
        values = np.asarray(values)
        assert np.isfinite(values).all()
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)
        ax.plot(x, mean, color=color, lw=1.35 if ax is axes[2] else 2.4, label=label)
for seed in range(5):
    pair = [r for r in rows if r["seed"] == seed]
    assert pair[0]["initial_weights"] == pair[1]["initial_weights"]
    assert pair[0]["slurm_job"] == pair[1]["slurm_job"]
for ax, title, ylabel in zip(axes, ("A   Online performance", "B   Within-run stability", "C   Wall-clock efficiency"),
                             ("Raw episode return", "SD of episode returns", "Elapsed seconds")):
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10)
    ax.set_xlabel("Environment steps per seed")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 30000)
    ax.set_xticks(np.arange(0, 30001, 5000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
axes[2].set_ylim(bottom=0)
fig.subplots_adjust(left=.053, right=.982, bottom=.24, top=.76, wspace=.26)
fig.text(.053, .93, "Stream Q(λ) on CartPole-v1", fontsize=19, weight="bold")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98, .985),
           ncol=2, frameon=False)
fig.text(.053, .085, "Mean ± 1 sample SD across 5 paired seeds. A and B use completed episodes from the trailing 3,000 steps. Smaller values in B indicate more consistent returns.", fontsize=9)
fig.text(.053, .042, "Each run uses one H100. Timing includes process startup and JIT compilation; environment staging and queue time are excluded.", fontsize=9)
for ext in ("png", "pdf"):
    fig.savefig(root / f"comparison.{ext}", dpi=210, bbox_inches="tight")
with (root / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
for side in sides:
    for key in ("final_return", "final_within_seed_sd", "total_seconds", "steady_steps_per_sec"):
        vals = [r[key] for r in rows if r["side"] == side]
        print(side, key, np.mean(vals), np.std(vals, ddof=1))
