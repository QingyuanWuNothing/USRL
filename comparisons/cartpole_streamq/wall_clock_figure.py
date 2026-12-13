"""Align seed-level learning curves on elapsed seconds using measured milestones."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(8.4, 4.9))
for side, label, color in [("official", "Official · PyTorch", "#B65116"),
                           ("usrl", "USRL · JAX", "#1765A1")]:
    curves = []
    for seed in range(5):
        run = root / "runs" / f"seed-{seed}" / side
        step, elapsed = np.loadtxt(run / "timing.csv", delimiter=",", skiprows=1).T
        ends, returns = np.loadtxt(run / "episodes.csv", delimiter=",", skiprows=1).T
        scores = [returns[(ends > s - 3000) & (ends <= s)].mean() for s in step]
        assert np.all(np.diff(elapsed) > 0) and np.all(np.isfinite(scores))
        curves.append((elapsed, scores))
    start = max(times[0] for times, _ in curves)
    stop = min(times[-1] for times, _ in curves)
    grid = np.unique(np.r_[start, np.arange(np.ceil(start * 4), np.floor(stop * 4) + 1) / 4, stop])
    values = np.array([np.interp(grid, times, scores) for times, scores in curves])
    mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
    ax.fill_between(grid, mean - sd, mean + sd, color=color, alpha=.19, linewidth=0)
    ax.plot(grid, mean, color=color, linewidth=2.6, label=label)
    ax.scatter(stop, mean[-1], color=color, s=21)
    print(label, "at 20 seconds:", mean[grid == 20].item(), sd[grid == 20].item())

ax.set(xlabel="Wall-clock time (seconds)", ylabel="Mean episode return", xlim=(0, 40))
ax.set_title("Stream Q(λ) on CartPole-v1", loc="left", weight="bold", fontsize=16)
ax.legend(loc="lower right", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=.2)
fig.subplots_adjust(bottom=.22, left=.11, right=.98)
fig.text(.11, .045, "5 paired seeds · mean ± 1 SD · trailing 3,000 steps · one H100 per run", fontsize=9)
for ext in ["png", "pdf"]:
    fig.savefig(root / f"performance_vs_wall_clock.{ext}", dpi=200, bbox_inches="tight")
