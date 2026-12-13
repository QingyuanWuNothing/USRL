"""Predicted-versus-realized overshoot from runs made with ``agent.overshoot_diagnostics=true``.

    python -m usrl.analysis.overshoot results [--out report] [--min-step N]

Reads every ``diagnostics.csv`` with the ``ov_*`` columns (core/overshoot.py) under the
given directory and prints, per run, for the realized overshoot xi = (δ − δ⁺)/δ and each
surrogate (jvp = first-order prediction along the applied step, obgd = ObGD's bound,
int = Intentional, zz = implicit TD(λ), ks = state-only floor):

* ``mean_*``   mean over valid steps (|δ| above the guard) of the clipped value
* ``corr_*``   Pearson correlation with the realized xi over valid steps
* ``rmse_*``   root-mean-square difference from the realized xi over valid steps
* ``wxi`` / ``wxi_jvp``  δ²-weighted realized / first-order xi (ratio of sums, no per-step ratio)
* rates: xi > 1, xi < 0, κ < 0, κ > k_s, ObGD's bound violated, xi clipped

The statistics are computed from interval means of first and second moments, so they are
exact for the per-step (clipped) values when the logging intervals have equal length (a
shorter final interval is weighted like a full one).  They are Pearson, not rank,
correlations: ranks cannot be recovered from interval means.

With ``--out`` it also writes ``overshoot.csv`` and, if matplotlib is installed,
``overshoot.png``: per surrogate, its interval mean against the realized interval mean.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SURROGATES = ("jvp", "obgd", "int", "zz", "ks")
KEYS = ["method", "env", "hidden", "run"]
RATES_VALID = ["rate_xi_gt1", "rate_xi_neg", "rate_jvp_gt1", "rate_obgd_violated", "rate_xi_clipped"]
RATES_ALL = ["rate_kappa_neg", "rate_kappa_gt_ks"]


def load(root: str | Path, min_step: int = 0) -> pd.DataFrame:
    """Every diagnostics.csv with overshoot columns under ``root``, with method, env,
    hidden (the network widths) and run directory attached."""
    frames = []
    for cfg_path in sorted(Path(root).rglob("config.json")):
        path = cfg_path.parent / "diagnostics.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if "ov_valid" not in frame.columns or frame.empty:
            continue
        cfg = json.loads(cfg_path.read_text())
        frame = frame[frame["step"] > min_step]
        frames.append(frame.assign(method=cfg["method"], env=cfg["env_id"], run=str(cfg_path.parent),
                                   hidden=json.dumps(cfg["agent_cfg"].get("hidden"))))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEYS + ["step", "seed", "ov_valid"])


def _stats(g: pd.DataFrame) -> dict:
    m = g.mean(numeric_only=True)
    v = m["ov_valid"]
    out = {"seeds": g["seed"].nunique(), "valid": v}
    if not v > 0:
        return out
    e_x, e_xx = m["ov_xi"] / v, m["ov_xi_sq"] / v
    var_x = max(e_xx - e_x**2, 0.0)
    out.update(mean_xi=e_x, std_xi=np.sqrt(var_x), wxi=m["ov_d_real"] / m["ov_d2"], wxi_jvp=m["ov_d_jvp"] / m["ov_d2"])
    for k in SURROGATES:
        e_p, e_pp, e_px = m[f"ov_xi_{k}"] / v, m[f"ov_xi_{k}_sq"] / v, m[f"ov_xi_{k}_x"] / v
        var_p = max(e_pp - e_p**2, 0.0)
        out[f"mean_{k}"] = e_p
        out[f"rmse_{k}"] = np.sqrt(max(e_pp - 2.0 * e_px + e_xx, 0.0))
        out[f"corr_{k}"] = (e_px - e_p * e_x) / np.sqrt(var_p * var_x) if var_p > 0 and var_x > 0 else np.nan
    out.update({r: m["ov_" + r] / v for r in RATES_VALID})
    out.update({r: m["ov_" + r] for r in RATES_ALL})
    out.update(kappa=m["ov_kappa"], ks=m["ov_ks"], zz=m["ov_zz"], z_l1=m["ov_z_l1"])
    return out


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per run (seeds and logging intervals pooled)."""
    rows = [dict(zip(KEYS, key), **_stats(g)) for key, g in frame.groupby(KEYS, sort=True)]
    return pd.DataFrame(rows)


def format_table(table: pd.DataFrame) -> str:
    lines = []
    for _, r in table.iterrows():
        lines.append(f"{r['method']}  {r['env']}  hidden={r['hidden']}  ({r['run']})")
        if not r["valid"] > 0:
            lines.append("  no valid steps")
            continue
        lines.append(f"  seeds {int(r['seeds'])}; valid steps {r['valid']:.1%}; realized xi: mean {r['mean_xi']:.4g}, "
                     f"std {r['std_xi']:.4g}, δ²-weighted {r['wxi']:.4g} (first-order {r['wxi_jvp']:.4g})")
        lines.append(f"  rates (valid steps): xi>1 {r['rate_xi_gt1']:.3%}  xi<0 {r['rate_xi_neg']:.2%}  "
                     f"xi_jvp>1 {r['rate_jvp_gt1']:.3%}  ObGD bound violated {r['rate_obgd_violated']:.3%}  "
                     f"clipped {r['rate_xi_clipped']:.3%}")
        lines.append(f"  rates (all steps):   κ<0 {r['rate_kappa_neg']:.2%}  κ>k_s {r['rate_kappa_gt_ks']:.2%}   "
                     f"means: κ {r['kappa']:.4g}  k_s {r['ks']:.4g}  <z,z⊘D> {r['zz']:.4g}  ‖z⊘D‖₁ {r['z_l1']:.4g}")
        lines.append(f"  {'surrogate':<10}{'mean':>12}{'corr with xi':>14}{'rmse vs xi':>12}")
        for k in SURROGATES:
            lines.append(f"  {'xi_' + k:<10}{r[f'mean_{k}']:>12.4g}{r[f'corr_{k}']:>14.3f}{r[f'rmse_{k}']:>12.4g}")
    return "\n".join(lines)


def plot(frame: pd.DataFrame, path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[overshoot] matplotlib not installed; skipping the plot")
        return False
    fig, axes = plt.subplots(1, len(SURROGATES), figsize=(3.2 * len(SURROGATES), 3.2), squeeze=False)
    for ax, k in zip(axes[0], SURROGATES):
        for key, g in frame.groupby(KEYS, sort=True):
            v = g["ov_valid"].where(g["ov_valid"] > 0)
            ax.scatter(g["ov_xi"] / v, g[f"ov_xi_{k}"] / v, s=6, alpha=0.6, label=f"{key[0]} {key[2]}")
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
        ax.set_xlabel("realized xi (interval mean)", fontsize=8)
        ax.set_title(f"xi_{k}", fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("predicted (interval mean)", fontsize=8)
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", help="results directory")
    ap.add_argument("--out", default=None, help="directory for overshoot.csv and overshoot.png")
    ap.add_argument("--min-step", type=int, default=0, help="ignore logging intervals ending at or before this step")
    args = ap.parse_args(argv)
    frame = load(args.root, args.min_step)
    if frame.empty:
        print(f"[overshoot] no diagnostics.csv with ov_* columns under {args.root}; run with --set agent.overshoot_diagnostics=true")
        return 1
    table = summarize(frame)
    print(format_table(table))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "overshoot.csv", index=False)
        plot(frame, out / "overshoot.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
