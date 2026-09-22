"""Repeated Measures ANOVA + Tukey HSD post-hoc (thesis Ch. III, p. 30-31, 35-37).

Used when normality_tests.run_shapiro() finds a metric's samples normally
distributed. Compares the three models' means on one metric, where each
"subject" is a matched observation across all three models -- a CV fold
index for cv_accuracy/cv_f1, or an image index for latency_ms (profile_model
in evaluate.py iterates the same held-out images in the same order for every
model, so image index is a valid repeated-measures subject).
"""

import pandas as pd
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multicomp import pairwise_tukeyhsd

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


def run_anova_rm(arrays, metric, alpha=ALPHA):
    """Runs Repeated Measures ANOVA on one metric across all models.

    Returns {"metric", "f_statistic", "p_value", "significant", "tukey": [...]
    or None}. `tukey` is a list of {"group1", "group2", "meandiff", "p_adj",
    "reject"} rows from Tukey's HSD, populated only if the ANOVA is significant.
    """
    long_df = _to_long_form(arrays, metric)

    model = AnovaRM(long_df, depvar="value", subject="subject", within=["model"])
    result = model.fit()
    row = result.anova_table.iloc[0]
    f_statistic, p_value = float(row["F Value"]), float(row["Pr > F"])
    significant = p_value < alpha

    tukey_rows = None
    if significant:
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
        "tukey": tukey_rows,
    }
