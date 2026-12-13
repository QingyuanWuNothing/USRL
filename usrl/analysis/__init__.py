"""Loading results and computing benchmark scores.

Typical use::

    from usrl.analysis import load_runs, run_scores, normalize, aggregate
    eps = load_runs("results")                   # one row per finished episode
    scores = run_scores(eps, metric="final")     # one row per (method, env, seed)
    norm = normalize(scores, mode="best_observed", random_method="random")
    table = aggregate(norm)                       # IQM / median / mean with bootstrap CIs
"""

from .load import load_runs, learning_curves  # noqa: F401
from .metrics import aggregate, coverage, normalize, probability_of_improvement, run_scores  # noqa: F401
