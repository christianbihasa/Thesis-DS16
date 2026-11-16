"""Paired tests on the holdout test set (thesis Ch. III F): exact McNemar between every model
pair, Holm-corrected, plus the Wilson score interval for each model's accuracy.

Every model predicts the same test images, so McNemar compares them image by image -- the only
high-powered paired comparison available (fold-level tests have n = 5). Uses only the y_true /
y_pred arrays from performance_metrics.json.
"""

from itertools import combinations

from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ALPHA = 0.05


def wilson_interval(y_true, y_pred, alpha=ALPHA):
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    low, high = proportion_confint(correct, len(y_true), alpha=alpha, method="wilson")
    return {"accuracy": correct / len(y_true), "low": float(low), "high": float(high), "n": len(y_true)}


def run_mcnemar(arrays, alpha=ALPHA):
    """Exact McNemar for each model pair on the shared test set, Holm-corrected across pairs.

    Returns {"n_images", "pairs": [{"model_a", "model_b", "only_a_correct", "only_b_correct",
    "p_value", "p_holm", "reject"}]} or {"skipped": reason}.
    """
    y_true, y_pred = arrays.get("y_true", {}), arrays.get("y_pred", {})
    models = list(y_pred)
    if len(models) < 2:
        return {"skipped": "Need predictions from at least 2 models."}
    reference = y_true[models[0]]
    if any(y_true[m] != reference for m in models):
        return {"skipped": "Models were not evaluated on the same test images."}

    rows = []
    for a, b in combinations(models, 2):
        correct_a = [p == t for p, t in zip(y_pred[a], reference)]
        correct_b = [p == t for p, t in zip(y_pred[b], reference)]
        only_a = sum(x and not y for x, y in zip(correct_a, correct_b))
        only_b = sum(y and not x for x, y in zip(correct_a, correct_b))
        result = mcnemar([[0, only_a], [only_b, 0]], exact=True)
        rows.append({"model_a": a, "model_b": b, "only_a_correct": only_a, "only_b_correct": only_b,
                     "p_value": float(result.pvalue)})

    reject, p_holm, _, _ = multipletests([r["p_value"] for r in rows], alpha=alpha, method="holm")
    for row, ph, rj in zip(rows, p_holm, reject):
        row["p_holm"] = float(ph)
        row["reject"] = bool(rj)
    return {"n_images": len(reference), "pairs": rows}
