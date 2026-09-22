"""Shapiro-Wilk normality testing (thesis Ch. III, p. 32-35).

Decides, per metric, whether the parametric (ANOVA-RM) or non-parametric
(Friedman) branch should be used downstream. The thesis frames this as a
single "was the dataset normally distributed?" question; since each metric
here has one sample array PER MODEL (e.g. 5 CV-fold accuracies for
mobilenetv2, 5 for resnet18, 5 for vgg16), a metric is only treated as
normal if every model's array individually passes Shapiro-Wilk at `alpha`.
That's a conservative reading (one non-normal model sends the whole metric
to the non-parametric branch) chosen because ANOVA-RM's normality assumption
is on the response within each condition.
"""

from scipy.stats import shapiro

ALPHA = 0.05
MIN_SAMPLES = 3  # scipy.stats.shapiro requires at least 3 observations.


def run_shapiro(arrays, metric, alpha=ALPHA):
    """Runs Shapiro-Wilk on each model's sample array for one metric.

    `arrays` is the "arrays" section of performance_metrics.json, e.g.
    `arrays["cv_accuracy"] = {"mobilenetv2": [...], "resnet18": [...], ...}`.

    Returns {"metric", "alpha", "per_model": {model: {statistic, p_value,
    is_normal} or {"error": ...} if too few samples}, "overall_normal": bool}.
    `overall_normal` is None if no model had enough samples to test.
    """
    per_model = {}
    for model, samples in arrays.get(metric, {}).items():
        if len(samples) < MIN_SAMPLES:
            per_model[model] = {
                "error": f"Need >= {MIN_SAMPLES} samples for Shapiro-Wilk, got {len(samples)}.",
            }
            continue
        statistic, p_value = shapiro(samples)
        per_model[model] = {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "is_normal": bool(p_value >= alpha),
        }

    testable = [r["is_normal"] for r in per_model.values() if "is_normal" in r]
    overall_normal = all(testable) if testable else None

    return {"metric": metric, "alpha": alpha, "per_model": per_model, "overall_normal": overall_normal}


def run_all_shapiro(arrays, metrics=("cv_accuracy", "cv_f1", "latency_ms"), alpha=ALPHA):
    """Runs run_shapiro() for each metric in `metrics`. Returns {metric: result}."""
    return {metric: run_shapiro(arrays, metric, alpha) for metric in metrics}
