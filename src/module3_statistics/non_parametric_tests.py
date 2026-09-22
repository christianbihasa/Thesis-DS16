"""Friedman test + Nemenyi post-hoc (thesis Ch. III, p. 30-33, 37-38).

Non-parametric counterpart to parametric_tests.py, used when
normality_tests.run_shapiro() finds a metric's samples are NOT normally
distributed. Nemenyi was chosen in the thesis over Wilcoxon signed-rank
specifically because all models are compared pairwise without needing
separate multiple-testing correction (p. 37).
"""

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare

ALPHA = 0.05


def run_friedman(arrays, metric, alpha=ALPHA):
    """Runs the Friedman test on one metric across all models.

    Returns {"metric", "statistic", "p_value", "significant", "nemenyi": {...}
    or None}. `nemenyi` (populated only if significant) is a dict of
    {"model_a|model_b": p_value} for every pair, symmetric.
    """
    model_arrays = arrays.get(metric, {})
    models = list(model_arrays)
    lengths = {m: len(v) for m, v in model_arrays.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Unequal sample counts for '{metric}' across models: {lengths}")

    samples = [model_arrays[m] for m in models]
    statistic, p_value = friedmanchisquare(*samples)
    statistic, p_value = float(statistic), float(p_value)
    significant = bool(p_value < alpha)

    nemenyi_pairs = None
    if significant:
        # posthoc_nemenyi_friedman expects one column per model (block design):
        # rows = subjects (folds / matched image indices), columns = models.
        block_df = pd.DataFrame(np.array(samples).T, columns=models)
        nemenyi_matrix = sp.posthoc_nemenyi_friedman(block_df)
        nemenyi_pairs = {}
        for i, model_a in enumerate(models):
            for model_b in models[i + 1:]:
                nemenyi_pairs[f"{model_a}|{model_b}"] = float(nemenyi_matrix.loc[model_a, model_b])

    return {
        "metric": metric,
        "statistic": statistic,
        "p_value": p_value,
        "significant": significant,
        "nemenyi": nemenyi_pairs,
    }
