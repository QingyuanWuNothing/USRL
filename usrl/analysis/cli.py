"""Command-line report: ``usrl-analyze results --out report``.

Writes to ``--out``:

* ``scores.csv``      one score per (method, env, seed)
* ``per_task.csv``    seed-mean ± standard error per (method, env), raw returns
* ``normalized.csv``  normalized run scores (if a normalization is possible)
* ``aggregate.csv``   IQM / median / mean / optimality gap with 95% bootstrap CIs
* ``coverage.csv``    number of tasks with normalized score >= 0.25
* ``curves.png`` / ``aggregate.png`` (if matplotlib is installed)
* with ``--select-best FILE``: ``best_configs.csv`` and FILE, a YAML map
  ``{method: {env: [overrides]}}`` of the best sweep variant per task, to be
  used as ``env_overrides`` of a follow-up sweep (tune-then-run protocol of
  stream-x v3 App. E.1)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .load import learning_curves, load_runs
from .metrics import aggregate, coverage, normalize, probability_of_improvement, run_scores, select_best_config


def _plot(episodes, agg, out: Path, n_bins: int):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[analyze] matplotlib not installed; skipping plots")
        return
    lc = learning_curves(episodes, n_bins)
    envs = sorted(lc["env"].unique())
    cols = min(5, len(envs))
    rows = int(np.ceil(len(envs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    for ax, env in zip(axes.flat, envs):
        for m, g in lc[lc["env"] == env].groupby("method"):
            piv = g.pivot(index="bin", columns="seed", values="return")
            mean = piv.mean(axis=1)
            se = piv.std(axis=1, ddof=1) / np.sqrt(max(piv.shape[1], 1))
            x = g.groupby("bin")["step"].first()
            ax.plot(x, mean, label=m, lw=1.2)
            ax.fill_between(x, mean - se, mean + se, alpha=0.2)
        ax.set_title(env, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(envs):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)
    if agg is not None and len(agg):
        fig, axes = plt.subplots(1, 3, figsize=(11, 0.5 + 0.35 * len(agg)))
        for ax, k in zip(axes, ["IQM", "median", "mean"]):
            y = np.arange(len(agg))
            ax.errorbar(agg[k], y, xerr=[agg[k] - agg[f"{k}_lo"], agg[f"{k}_hi"] - agg[k]], fmt="o", capsize=3)
            ax.set_yticks(y, agg["method"] if k == "IQM" else [""] * len(y), fontsize=8)
            ax.set_title(k)
            ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "aggregate.png", dpi=150)
        plt.close(fig)


def _select_best(eps, scores, out: Path, yaml_path: Path):
    import yaml

    best = select_best_config(scores)
    best.to_csv(out / "best_configs.csv", index=False)
    runs = eps.groupby(["method", "env"])["run"].first()

    def overrides(method, env):
        return list(json.loads((Path(runs[(method, env)]) / "config.json").read_text()).get("overrides", []))

    # Overrides shared by every variant of a (method, env) are sweep-wide settings of
    # the tuning run (e.g. its shorter budget's epsilon schedule), not part of the
    # selected configuration: keep only the variant-specific ones.
    variants = scores.assign(base=scores["method"].str.replace(r"\[.*\]$", "", regex=True)).groupby(["base", "env"])["method"].unique()
    table: dict = {}
    for row in best.itertuples():
        common = set.intersection(*[set(overrides(m, row.env)) for m in variants[(row.base_method, row.env)]])
        table.setdefault(row.base_method, {})[row.env] = [o for o in overrides(row.method, row.env) if o not in common]
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(table, sort_keys=True))
    n_div = int((best["score"] == -np.inf).sum())
    print(f"[analyze] best configurations for {len(best)} (method, env) pairs -> {yaml_path}"
          + (f"; {n_div} pairs diverged in every configuration (first variant kept)" if n_div else ""))


def main(argv=None):
    p = argparse.ArgumentParser(description="Aggregate streaming-RL benchmark results.")
    p.add_argument("results", nargs="+", help="results directories")
    p.add_argument("--out", default="report")
    p.add_argument("--metric", default="final", choices=["final", "auc", "all"])
    p.add_argument("--final-frac", type=float, default=0.1)
    p.add_argument("--normalize", default="best_observed", choices=["best_observed", "reference", "none"])
    p.add_argument("--random-method", default="random")
    p.add_argument("--reference", default=None, help="CSV with columns env[,low][,high]")
    p.add_argument("--methods", nargs="*", default=None, help="restrict to these methods (random is always kept)")
    p.add_argument("--envs", nargs="*", default=None)
    p.add_argument("--compare", nargs=2, action="append", default=[], metavar=("X", "Y"), help="probability of improvement X over Y")
    p.add_argument("--finished-only", action="store_true")
    p.add_argument("--bins", type=int, default=100)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--select-best", default=None, metavar="YAML", help="write the best sweep variant per (method, env) as env_overrides")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = pd.concat([load_runs(r, args.finished_only) for r in args.results], ignore_index=True)
    if args.methods:
        eps = eps[eps["method"].isin(set(args.methods) | {args.random_method})]
    if args.envs:
        eps = eps[eps["env"].isin(args.envs)]
    if eps.empty:
        print("[analyze] no episodes found")
        return
    scores = run_scores(eps, args.metric, args.final_frac, args.bins)
    scores.to_csv(out / "scores.csv", index=False)
    per_task = scores.groupby(["method", "env"])["score"].agg(["mean", "sem", "count"]).reset_index()
    per_task.to_csv(out / "per_task.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(per_task.pivot(index="env", columns="method", values="mean").round(2))

    if args.select_best:
        _select_best(eps, scores[scores["method"] != args.random_method], out, Path(args.select_best))

    ref = pd.read_csv(args.reference) if args.reference else None
    agg = None
    try:
        norm = normalize(scores, args.normalize, args.random_method, ref)
        norm.to_csv(out / "normalized.csv", index=False)
        agg = aggregate(norm)
        agg.to_csv(out / "aggregate.csv", index=False)
        cov = coverage(norm)
        cov.to_csv(out / "coverage.csv", index=False)
        with pd.option_context("display.width", 160):
            print(agg[["method", "n_tasks", "n_runs", "IQM", "IQM_lo", "IQM_hi", "median", "mean"]].round(3).to_string(index=False))
            print(cov.to_string(index=False))
        for x, y in args.compare:
            print(probability_of_improvement(norm, x, y))
    except ValueError as e:
        print(f"[analyze] skipping normalized aggregates: {e}")
    if not args.no_plots:
        _plot(eps[eps["method"] != args.random_method], agg, out, args.bins)
    print(f"[analyze] wrote {out}")


if __name__ == "__main__":
    main()
