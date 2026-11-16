"""Repeated Measures ANOVA + Tukey HSD post-hoc (thesis Ch. III, p. 30-31, 35-37), with the
Greenhouse-Geisser sphericity correction and Holm-corrected paired t-tests reported alongside.

Used when normality_tests.run_shapiro() finds a metric's samples normally
distributed. Compares the three models' means on one metric, where each
"subject" is a matched observation across all three models -- a CV fold
index for cv_accuracy/cv_f1, or an image index for latency_ms (profile_model
in evaluate.py iterates the same held-out images in the same order for every
model, so image index is a valid repeated-measures subject).
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution
from scipy.stats import ttest_rel
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05


def _to_long_form(arrays, metric):
    """Converts arrays[metric] = {model: [v0, v1, ...]} into a long-form
    DataFrame with columns [subject, model, value], one row per (subject, model).

    Raises ValueError if models don't all have the same number of observations
    (repeated measures requires every subject to have a value for every model).
    """
    model_arrays = arrays.get(metric, {})
    lengths = {model: len(vals) for model, vals in model_arrays.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Unequal sample counts for '{metric}' across models: {lengths}")

    rows = []
    for model, values in model_arrays.items():
        for subject, value in enumerate(values):
            rows.append({"subject": subject, "model": model, "value": value})
    return pd.DataFrame(rows)


def greenhouse_geisser_epsilon(matrix):
    """Greenhouse-Geisser epsilon for an (n subjects x k conditions) matrix: 1 when sphericity
    holds, down to 1/(k-1) at the worst. AnovaRM applies no sphericity correction itself."""
    k = matrix.shape[1]
    centering = np.eye(k) - np.ones((k, k)) / k
    s = centering @ np.cov(matrix, rowvar=False) @ centering
    denominator = (k - 1) * np.trace(s @ s)
    return float(np.trace(s) ** 2 / denominator) if denominator > 0 else 1.0


def paired_t_holm(arrays, metric, alpha=ALPHA):
    """Paired t-tests on the subject-matched values for every model pair, Holm-corrected.

    Tukey HSD treats the groups as independent samples; this respects the repeated-measures
    design (the same folds / images for every model) and is reported alongside it."""
    model_arrays = arrays[metric]
    pairs = list(combinations(model_arrays, 2))
    results = [ttest_rel(model_arrays[a], model_arrays[b]) for a, b in pairs]
    reject, p_holm, _, _ = multipletests([float(r.pvalue) for r in results], alpha=alpha, method="holm")
    return [
        {
            "group1": a,
            "group2": b,
            "meandiff": float(np.mean(model_arrays[b]) - np.mean(model_arrays[a])),
            "t_statistic": float(r.statistic),
            "p_value": float(r.pvalue),
            "p_holm": float(ph),
            "reject": bool(rj),
        }
        for (a, b), r, ph, rj in zip(pairs, results, p_holm, reject)
    ]


def run_anova_rm(arrays, metric, alpha=ALPHA):
    """Runs Repeated Measures ANOVA on one metric across all models.

    Returns {"metric", "f_statistic", "p_value", "significant", "gg_epsilon", "p_value_gg",
    "significant_gg", "tukey": [...] or None, "paired_t_holm": [...] or None}. `tukey` is a list of
    {"group1", "group2", "meandiff", "p_adj", "reject"} rows from Tukey's HSD; `paired_t_holm` the
    paired-design check (see paired_t_holm). Both are populated only if the ANOVA is significant.
    `significant` uses the uncorrected p-value; the Greenhouse-Geisser-corrected one is reported
    next to it so a sphericity violation is visible.
    """
    long_df = _to_long_form(arrays, metric)

    model = AnovaRM(long_df, depvar="value", subject="subject", within=["model"])
    result = model.fit()
    row = result.anova_table.iloc[0]
    f_statistic, p_value = float(row["F Value"]), float(row["Pr > F"])
    significant = p_value < alpha

    wide = long_df.pivot(index="subject", columns="model", values="value").to_numpy()
    n, k = wide.shape
    epsilon = greenhouse_geisser_epsilon(wide)
    p_value_gg = float(f_distribution.sf(f_statistic, epsilon * (k - 1), epsilon * (n - 1) * (k - 1)))

    tukey_rows = None
    paired_rows = None
    if significant:
        paired_rows = paired_t_holm(arrays, metric, alpha=alpha)
        tukey = pairwise_tukeyhsd(endog=long_df["value"], groups=long_df["model"], alpha=alpha)
        tukey_rows = [
            {
                "group1": str(g1),
                "group2": str(g2),
                "meandiff": float(meandiff),
                "p_adj": float(p_adj),
                "reject": bool(reject),
            }
            for g1, g2, meandiff, p_adj, lower, upper, reject in tukey.summary().data[1:]
        ]

    return {
        "metric": metric,
        "f_statistic": f_statistic,
        "p_value": p_value,
        "significant": significant,
        "gg_epsilon": epsilon,
        "p_value_gg": p_value_gg,
        "significant_gg": p_value_gg < alpha,
        "tukey": tukey_rows,
        "paired_t_holm": paired_rows,
    }
