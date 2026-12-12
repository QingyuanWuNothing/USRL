"""Per-run scores, normalization and aggregate metrics with bootstrap CIs.

Aggregate metrics follow Agarwal et al. (2021, "Deep RL at the edge of the
statistical precipice"): IQM and mean over all runs, median of per-task means,
optimality gap, probability of improvement, each with stratified bootstrap
confidence intervals (seeds are resampled within each task).

Normalization modes:

* ``best_observed`` -- the stream-x v3 Figure 1b protocol: per task,
  0 = random-policy score and 1 = the best seed-averaged score among all
  methods present (optionally including external references), with scores at
  or below random clipped to 0.
* ``reference``     -- per task (score - low) / (high - low) from a table
  (e.g. random/human scores for Atari), no clipping.
* ``none``          -- raw returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .load import learning_curves


def run_scores(episodes: pd.DataFrame, metric: str = "final", final_frac: float = 0.1, n_bins: int = 100) -> pd.DataFrame:
    """One score per (method, env, seed).

    * ``final``: mean return of episodes that end in the last ``final_frac`` of
      training (the last episode if none do).
    * ``auc``:   mean of the binned learning curve (area under the curve).
    * ``all``:   mean return over all episodes.
    """
    keys = ["method", "env", "suite", "seed"]
    if "diverged" not in episodes:
        episodes = episodes.assign(diverged=False)
    div = episodes.groupby(keys)["diverged"].any().rename("diverged").reset_index()
    return _run_scores(episodes, metric, final_frac, n_bins, keys).merge(div, on=keys, how="left")


def _run_scores(episodes, metric, final_frac, n_bins, keys):
    if metric == "auc":
        lc = learning_curves(episodes, n_bins)
        s = lc.groupby(["method", "env", "seed"])["return"].mean().reset_index()
        suites = episodes.groupby(["method", "env"])["suite"].first().reset_index()
        return s.merge(suites, on=["method", "env"]).rename(columns={"return": "score"})[keys + ["score"]]
    rows = []
    for k, g in episodes.groupby(keys):
        if metric == "final":
            T = g["total_steps"].iloc[0]
            tail = g[g["step"] > (1 - final_frac) * T]
            val = tail["return"].mean() if len(tail) else g.sort_values("step")["return"].iloc[-1]
        elif metric == "all":
            val = g["return"].mean()
        else:
            raise ValueError(metric)
        rows.append((*k, float(val)))
    return pd.DataFrame(rows, columns=keys + ["score"])


def normalize(
    scores: pd.DataFrame,
    mode: str = "best_observed",
    random_method: str | None = "random",
    reference: pd.DataFrame | None = None,
    clip_below_random: bool = True,
) -> pd.DataFrame:
    """Add a ``norm`` column.  ``reference`` columns: env, low and/or high.

    Runs flagged ``diverged`` get the task's random/low score (stream-x v3
    App. E.2: "Diverged runs receive the task's random-policy score")."""
    s = scores.copy()
    if "diverged" not in s:
        s["diverged"] = False
    if mode == "none":
        s["norm"] = s["score"]
        return s[s["method"] != random_method] if random_method else s
    task_mean = s.groupby(["method", "env"])["score"].mean().reset_index()
    if mode == "best_observed":
        if random_method is not None and (s["method"] == random_method).any():
            low = task_mean[task_mean["method"] == random_method].set_index("env")["score"]
        elif reference is not None and "low" in reference:
            low = reference.set_index("env")["low"]
        else:
            raise ValueError("best_observed needs random-policy scores: run the 'random' method or pass reference lows")
        s = _diverged_to_low(s, low, random_method)
        task_mean = s.groupby(["method", "env"])["score"].mean().reset_index()
        learners = task_mean[task_mean["method"] != random_method]
        high = learners.groupby("env")["score"].max()
        if reference is not None and "high" in reference:
            high = pd.concat([high, reference.set_index("env")["high"]], axis=1).max(axis=1)
    elif mode == "reference":
        if reference is None:
            raise ValueError("reference mode needs a reference table")
        ref = reference.set_index("env")
        low, high = ref["low"], ref["high"]
        s = _diverged_to_low(s, low, random_method)
    else:
        raise ValueError(mode)
    s = s[s["method"] != random_method] if random_method else s
    s = s[s["env"].isin(low.index) & s["env"].isin(high.index)].copy()
    lo = s["env"].map(low).astype(float)
    hi = s["env"].map(high).astype(float)
    s["norm"] = (s["score"] - lo) / (hi - lo).where((hi - lo).abs() > 1e-12, np.nan)
    if mode == "best_observed" and clip_below_random:
        s["norm"] = s["norm"].clip(lower=0.0)
    return s


def _diverged_to_low(s: pd.DataFrame, low: pd.Series, random_method) -> pd.DataFrame:
    s = s.copy()
    mask = s["diverged"].fillna(False).astype(bool) & s["env"].isin(low.index)
    if random_method:
        mask &= s["method"] != random_method
    s.loc[mask, "score"] = s.loc[mask, "env"].map(low).astype(float)
    return s


def select_best_config(scores: pd.DataFrame) -> pd.DataFrame:
    """stream-x v3 App. E.1 selection: for each base method (the name before
    ``[variant]``) and task, pick the variant with the highest seed-averaged
    score; a variant with any diverged run scores -inf.  Returns columns
    base_method, env, method (the chosen variant), score, n_variants."""
    s = scores.copy()
    if "diverged" not in s:
        s["diverged"] = False
    s["base_method"] = s["method"].str.replace(r"\[.*\]$", "", regex=True)
    g = s.groupby(["base_method", "method", "env"]).agg(score=("score", "mean"), any_div=("diverged", "any")).reset_index()
    g.loc[g["any_div"], "score"] = -np.inf
    rows = []
    for (b, e), grp in g.groupby(["base_method", "env"], sort=True):
        # stable: ties (e.g. all -inf) keep the first variant in name order, i.e. the defaults first
        grp = grp.sort_values("method", kind="stable")
        best = grp.iloc[int(np.argmax(grp["score"].to_numpy()))]
        rows.append((b, e, best["method"], float(best["score"]), len(grp)))
    return pd.DataFrame(rows, columns=["base_method", "env", "method", "score", "n_variants"])


# --------------------------------------------------------------------------
# Aggregates
# --------------------------------------------------------------------------


def _iqm(x: np.ndarray) -> float:
    x = np.sort(x.reshape(-1))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(np.mean(x[lo:hi])) if hi > lo else float(np.mean(x))


def _stats(tasks: list[np.ndarray]) -> dict:
    flat = np.concatenate(tasks)
    means = np.array([t.mean() for t in tasks])
    return {
        "IQM": _iqm(flat),
        "median": float(np.median(means)),
        "mean": float(np.mean(flat)),
        "optimality_gap": float(np.mean(np.maximum(1.0 - flat, 0.0))),
    }


def aggregate(norm: pd.DataFrame, value: str = "norm", reps: int = 2000, ci: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """IQM, median-of-task-means, mean and optimality gap per method, with
    stratified-bootstrap CIs.  Methods are compared only on tasks they all have."""
    rng = np.random.default_rng(seed)
    envs_per_method = norm.groupby("method")["env"].apply(set)
    common = set.intersection(*envs_per_method) if len(envs_per_method) else set()
    rows = []
    for m, g in norm.groupby("method"):
        g = g[g["env"].isin(common)]
        tasks = [grp[value].to_numpy(float) for _, grp in g.groupby("env")]
        tasks = [t[~np.isnan(t)] for t in tasks]
        tasks = [t for t in tasks if len(t)]
        if not tasks:
            continue
        point = _stats(tasks)
        boot = {k: [] for k in point}
        for _ in range(reps):
            sample = [t[rng.integers(0, len(t), len(t))] for t in tasks]
            for k, v in _stats(sample).items():
                boot[k].append(v)
        row = {"method": m, "n_tasks": len(tasks), "n_runs": int(sum(len(t) for t in tasks))}
        a = (1 - ci) / 2
        for k, v in point.items():
            row[k] = v
            row[f"{k}_lo"] = float(np.quantile(boot[k], a))
            row[f"{k}_hi"] = float(np.quantile(boot[k], 1 - a))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("IQM", ascending=False).reset_index(drop=True)


def coverage(norm: pd.DataFrame, threshold: float = 0.25, value: str = "norm") -> pd.DataFrame:
    """Number of tasks whose seed-averaged normalized score is >= threshold
    (the 'coverage' counts of stream-x v3 Figure 3)."""
    tm = norm.groupby(["method", "env"])[value].mean().reset_index()
    out = tm.groupby("method")[value].agg(lambda x: int((x >= threshold).sum())).rename("n_tasks_ge").reset_index()
    out["n_tasks"] = tm.groupby("method")["env"].nunique().values
    out["threshold"] = threshold
    return out


def probability_of_improvement(norm: pd.DataFrame, x: str, y: str, value: str = "norm", reps: int = 2000, seed: int = 0) -> dict:
    """P(X > Y): average over shared tasks of P(run of X beats run of Y) (ties count 1/2)."""
    rng = np.random.default_rng(seed)
    gx = {e: g[value].to_numpy(float) for e, g in norm[norm["method"] == x].groupby("env")}
    gy = {e: g[value].to_numpy(float) for e, g in norm[norm["method"] == y].groupby("env")}
    envs = sorted(set(gx) & set(gy))
    if not envs:
        raise ValueError("no shared tasks")

    def poi(dx, dy):
        vals = []
        for e in envs:
            a, b = dx[e][:, None], dy[e][None, :]
            vals.append(np.mean((a > b) + 0.5 * (a == b)))
        return float(np.mean(vals))

    point = poi(gx, gy)
    boot = []
    for _ in range(reps):
        bx = {e: gx[e][rng.integers(0, len(gx[e]), len(gx[e]))] for e in envs}
        by = {e: gy[e][rng.integers(0, len(gy[e]), len(gy[e]))] for e in envs}
        boot.append(poi(bx, by))
    return {"x": x, "y": y, "P(X>Y)": point, "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)), "n_tasks": len(envs)}
