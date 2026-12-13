"""Rebuild the four-way comparison from the per-seed milestone and episode logs."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
lines = {
    "official": ("Official · PyTorch + Gym", "#B85219", "--"),
    "usrl": ("USRL · JAX + Gym", "#526679", "--"),
    "step": ("JAX CartPole · step", "#137F80", "-"),
    "scan256": ("JAX CartPole · scan 256", "#743EB0", "-"),
}
fig, ax = plt.subplots(figsize=(9.2, 5.25))
fig.subplots_adjust(left=.10, right=.98, bottom=.22, top=.83)
rows = []
for seed in range(5):
    pair = root / "runs" / f"seed-{seed}"
    parity = json.loads((pair / "parity.json").read_text())
    assert parity["max_abs_error"] <= 1e-5
    assert min(parity[k] for k in ("termination_only", "truncation_only", "both")) > 0
    reports = [json.loads((pair / mode / "trial.json").read_text()) for mode in ("step", "scan256")]
    assert reports[0]["slurm_job"] == reports[1]["slurm_job"]
    for filename in ("episodes.csv", "diagnostics.csv"):
        same = (pair / "step" / filename).read_bytes() == (pair / "scan256" / filename).read_bytes()
        print(f"seed {seed} {filename}: identical={same}")
for method, (label, color, style) in lines.items():
    curves = []
    for seed in range(5):
        pair = f"seed-{seed}"
        trial = (root if method in ("step", "scan256") else root.parent) / "runs" / pair / method
        ref = root.parent / "runs" / pair
        meta = json.loads((trial / "trial.json").read_text())
        assert meta["weights_sha256"] == hashlib.sha256((ref / "initial.npz").read_bytes()).hexdigest()
        assert meta["device"] == json.loads((ref / "usrl/trial.json").read_text())["device"] and meta["steps"] == 30000 and not meta["nonfinite"]
        steps, sec = np.loadtxt(trial / "timing.csv", delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(steps, np.arange(1000, 30001, 1000))
        assert np.all(np.diff(sec) > 0) and sec[-1] == meta["elapsed"]
        end, ret = np.loadtxt(trial / "episodes.csv", delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(ret, np.diff(np.r_[0, end]))
        assert (ret <= 1000).all() and 0 <= 30000-end[-1] < 1000
        scores = np.array([np.mean(ret[(end > s-3000) & (end <= s)]) for s in steps])
        assert np.isfinite(scores).all()
        above = scores >= 900
        i = np.flatnonzero(above[:-2] & above[1:-1] & above[2:])
        rows.append(dict(method=method, seed=seed, elapsed=sec[-1], first_1000=sec[0],
                         steady_sps=24000/(sec[28]-sec[4]), tail_return=ret[end > 25000].mean(),
                         onset_900_s=sec[i[0]] if i.size else np.nan,
                         confirmed_900_s=sec[i[0]+2] if i.size else np.nan))
        curves.append((sec, scores))
    start = max(t[0] for t, _ in curves)
    stop = min(t[-1] for t, _ in curves)
    assert start < stop
    grid = np.linspace(start, stop, 400)
    ys = np.array([np.interp(grid, t, s) for t, s in curves])
    mean, sd = ys.mean(0), ys.std(0, ddof=1)
    ax.fill_between(grid, mean-sd, mean+sd, color=color, alpha=.12, linewidth=0)
    ax.plot(grid, mean, style, color=color, lw=2.2, label=label)
    ax.scatter(stop, mean[-1], color=color, s=16)
ax.set(xlabel="Wall-clock time (seconds)", ylabel="Mean episode return", xlim=(0, None))
ax.spines[["right", "top"]].set_visible(False)
ax.grid(axis="y", alpha=.2)
ax.legend(loc="lower right", frameon=True, framealpha=.94)
fig.text(.10, .92, "Stream Q(λ)  /  CartPole-v1", fontsize=17, weight="bold")
fig.text(.10, .065, "Mean ± 1 sample SD across 5 paired seeds · trailing 3,000 environment steps · H100 80GB")
fig.text(.10, .023, "Time includes process startup and compilation. Each line ends at the shortest run of its group.", fontsize=9)
for ext in ("pdf", "png"):
    fig.savefig(root / f"wall_clock.{ext}", bbox_inches="tight", dpi=200)
with (root / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
for method in lines:
    group = [r for r in rows if r["method"] == method]
    print(method)
    for key in list(group[0])[2:]:
        values = np.array([r[key] for r in group])
        print(key, "mean", np.nanmean(values), "sd", np.nanstd(values, ddof=1), "median", np.nanmedian(values),
              "n", np.isfinite(values).sum())
