"""Module 3 entry point: statistical hypothesis validation (thesis Ch. III/IV).

Reads outputs/logs/performance_metrics.json (written by
src/module2_training/evaluate.py) and writes a markdown report plus a raw
JSON of every test result to outputs/statistical_reports/.

Deliberately does not import anything from module1/module2 -- this module's
only input is the metrics JSON (see the thesis's own Module 3 description,
Ch. IV.B: "Input source: Module 2"), so it can run standalone without torch,
a GPU, or the dataset present.

Pipeline per metric (cv_accuracy, cv_f1, latency_ms):
  Shapiro-Wilk (normality_tests) --normal--> Repeated Measures ANOVA (parametric_tests) --significant--> Tukey HSD
                                |-not normal-> Friedman (non_parametric_tests) --significant--> Nemenyi
Plus: Pearson correlations (correlation_tests, reformats evaluate.py's output)
and explicit H01/H02 verdicts + a model ranking table.
"""

import argparse
import json
import os
import sys

# Ensures the repo root is on sys.path so `src.*` absolute imports resolve
# regardless of the working directory this script is launched from (same
# pattern as train_all.py / evaluate.py).
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module3_statistics.correlation_tests import format_correlations
from src.module3_statistics.non_parametric_tests import run_friedman
from src.module3_statistics.normality_tests import run_all_shapiro
from src.module3_statistics.parametric_tests import run_anova_rm

METRICS_PATH = os.path.join(REPO_ROOT, "outputs", "logs", "performance_metrics.json")
REPORT_DIR = os.path.join(REPO_ROOT, "outputs", "statistical_reports")

ALPHA = 0.05
METRICS = ("cv_accuracy", "cv_f1", "latency_ms")

# Thesis Ch. IV, pp. 36-38: "Pass" gate the models were trained against.
# Kept as a local constant (matching train_all.TARGET_VAL_ACCURACY) rather
# than importing train_all.py, to avoid pulling in torch/the dataset for a
# module that should run off the JSON file alone.
H01_ACCURACY_THRESHOLD = 0.95
PRIMARY_MODEL = "mobilenetv2"


# ---------------------------------------------------------------------------
# Per-metric branch: normality -> {ANOVA-RM+Tukey | Friedman+Nemenyi}
# ---------------------------------------------------------------------------

def run_metric_pipeline(arrays, metric, alpha=ALPHA):
    """Runs the full normality -> parametric/non-parametric branch for one metric.

    Returns a dict describing what ran and why, or a {"skipped": reason} dict
    if the metric has no data (e.g. cv_accuracy/cv_f1 when evaluate.py was
    run with --skip-cv) or too few models/samples to test.
    """
    model_arrays = arrays.get(metric, {})
    if not model_arrays:
        return {"metric": metric, "skipped": f"No '{metric}' data in performance_metrics.json (CV skipped?)."}
    if len(model_arrays) < 3:
        return {"metric": metric, "skipped": f"Need >= 3 models for Friedman/ANOVA-RM, found {len(model_arrays)}."}

    normality = run_all_shapiro(arrays, metrics=(metric,), alpha=alpha)[metric]

    if normality["overall_normal"] is None:
        return {"metric": metric, "normality": normality, "skipped": "Not enough samples to test normality."}

    if normality["overall_normal"]:
        branch = "parametric"
        test_result = run_anova_rm(arrays, metric, alpha=alpha)
    else:
        branch = "non_parametric"
        test_result = run_friedman(arrays, metric, alpha=alpha)

    return {"metric": metric, "normality": normality, "branch": branch, "test": test_result}


# ---------------------------------------------------------------------------
# Hypothesis verdicts (thesis Ch. III.A, p. 27)
# ---------------------------------------------------------------------------

def evaluate_h01(payload, threshold=H01_ACCURACY_THRESHOLD, primary_model=PRIMARY_MODEL):
    """H01: MobileNetV2 fails to reach an acceptable classification
    performance level (accuracy/precision/recall/F1/specificity) vs.
    H11: it does. Operationalized here as test-set accuracy >= threshold,
    the same 95% gate used during training (Ch. IV, pp. 36-38) -- the PDF
    does not give a numeric threshold for H01 itself, so this reuses the
    only concrete number the thesis specifies anywhere in the pipeline.
    """
    model = payload["models"].get(primary_model)
    if model is None:
        return {"verdict": "undetermined", "reason": f"No results for '{primary_model}'."}

    metrics = model["test_metrics"]
    accuracy = metrics["accuracy"]
    reject_null = accuracy >= threshold

    return {
        "threshold": threshold,
        "primary_model": primary_model,
        "test_accuracy": accuracy,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "specificity": metrics["specificity"],
        "reject_null": reject_null,
        "verdict": "H11 (acceptable performance)" if reject_null else "Fail to reject H01",
    }


def evaluate_h02(payload, primary_model=PRIMARY_MODEL, other_models=("resnet18", "vgg16")):
    """H02: MobileNetV2 has the same processing power / file size as ResNet
    and VGG16 vs. H12: it is more lightweight. Params and checkpoint size are
    single scalars per model (not distributions), so this is a direct
    descriptive comparison rather than a significance test -- consistent
    with the audit note that n=3 models gives no statistical power here.
    Latency's per-image distribution IS tested (see run_metric_pipeline for
    "latency_ms") and is reported alongside this as supporting evidence, not
    as the criterion itself.
    """
    models = payload["models"]
    if primary_model not in models or any(m not in models for m in other_models):
        return {"verdict": "undetermined", "reason": "Missing model(s) in performance_metrics.json."}

    primary_profile = models[primary_model]["profile"]
    comparisons = {}
    lighter_than_all = True
    for other in other_models:
        other_profile = models[other]["profile"]
        fewer_params = primary_profile["params"] < other_profile["params"]
        smaller_size = primary_profile["size_mb"] < other_profile["size_mb"]
        comparisons[other] = {
            "params": {primary_model: primary_profile["params"], other: other_profile["params"], "lighter": fewer_params},
            "size_mb": {primary_model: primary_profile["size_mb"], other: other_profile["size_mb"], "lighter": smaller_size},
        }
        lighter_than_all = lighter_than_all and fewer_params and smaller_size

    return {
        "primary_model": primary_model,
        "comparisons": comparisons,
        "reject_null": lighter_than_all,
        "verdict": "H12 (more lightweight)" if lighter_than_all else "Fail to reject H02",
    }


def rank_models(payload):
    """Ranks models by test-set accuracy (descending); ties broken by F1."""
    rows = []
    for name, entry in payload["models"].items():
        m = entry["test_metrics"]
        rows.append({
            "model": name,
            "accuracy": m["accuracy"],
            "f1": m["f1"],
            "params": entry["profile"]["params"],
            "size_mb": entry["profile"]["size_mb"],
            "latency_ms_mean": entry["profile"]["latency_ms_mean"],
        })
    rows.sort(key=lambda r: (r["accuracy"], r["f1"]), reverse=True)
    return rows


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt_p(p):
    return f"{p:.4g}"


def render_markdown(payload, metric_results, correlation_rows, h01, h02, ranking):
    lines = ["# Module 3 — Statistical Analysis Report", ""]
    lines.append(f"Classes: {payload['config']['class_names']} | Device used for evaluation: {payload['config']['device']}")
    lines.append("")

    lines.append("## Hypothesis Verdicts")
    lines.append("")
    lines.append("### H01 / H11 — Classification performance")
    if "verdict" in h01 and "reason" in h01:
        lines.append(f"Undetermined: {h01['reason']}")
    else:
        lines.append(
            f"- {h01['primary_model']} test accuracy: **{h01['test_accuracy']:.4f}** "
            f"(threshold: {h01['threshold']:.0%})"
        )
        lines.append(
            f"- Precision: {h01['precision']:.4f} | Recall: {h01['recall']:.4f} | "
            f"F1: {h01['f1']:.4f} | Specificity: {h01['specificity']:.4f}"
        )
        lines.append(f"- **Verdict: {h01['verdict']}**")
    lines.append("")

    lines.append("### H02 / H12 — Lightweight comparison")
    if "verdict" in h02 and "reason" in h02:
        lines.append(f"Undetermined: {h02['reason']}")
    else:
        for other, comp in h02["comparisons"].items():
            p, s = comp["params"], comp["size_mb"]
            lines.append(
                f"- vs {other}: params {p[h02['primary_model']]:,} vs {p[other]:,} "
                f"({'lighter' if p['lighter'] else 'not lighter'}); "
                f"size {s[h02['primary_model']]:.2f}MB vs {s[other]:.2f}MB "
                f"({'lighter' if s['lighter'] else 'not lighter'})"
            )
        lines.append(f"- **Verdict: {h02['verdict']}** (descriptive comparison; see latency_ms below for the tested distribution)")
    lines.append("")

    lines.append("## Model Ranking (by test accuracy, then F1)")
    lines.append("")
    lines.append("| Rank | Model | Accuracy | F1 | Params | Size (MB) | Latency (ms/img) |")
    lines.append("|---|---|---|---|---|---|---|")
    for i, r in enumerate(ranking, start=1):
        lines.append(
            f"| {i} | {r['model']} | {r['accuracy']:.4f} | {r['f1']:.4f} | "
            f"{r['params']:,} | {r['size_mb']:.2f} | {r['latency_ms_mean']:.3f} |"
        )
    lines.append("")

    lines.append("## Per-Metric Statistical Tests")
    lines.append("")
    for metric, result in metric_results.items():
        lines.append(f"### {metric}")
        if "skipped" in result:
            lines.append(f"Skipped: {result['skipped']}")
            lines.append("")
            continue

        normality = result["normality"]
        lines.append(f"**Shapiro-Wilk (alpha={normality['alpha']}):**")
        for model, r in normality["per_model"].items():
            if "error" in r:
                lines.append(f"- {model}: {r['error']}")
            else:
                lines.append(
                    f"- {model}: W={r['statistic']:.4f}, p={_fmt_p(r['p_value'])}, "
                    f"{'normal' if r['is_normal'] else 'not normal'}"
                )
        lines.append(f"- Overall: {'normal' if normality['overall_normal'] else 'NOT normal'} -> "
                      f"branch = **{result['branch']}**")
        lines.append("")

        test = result["test"]
        if result["branch"] == "parametric":
            lines.append(
                f"**Repeated Measures ANOVA:** F={test['f_statistic']:.4f}, p={_fmt_p(test['p_value'])}, "
                f"{'significant' if test['significant'] else 'not significant'}"
            )
            if test["tukey"]:
                lines.append("")
                lines.append("**Tukey HSD post-hoc:**")
                lines.append("| Group 1 | Group 2 | Mean diff | p-adj | Reject H0 |")
                lines.append("|---|---|---|---|---|")
                for row in test["tukey"]:
                    lines.append(
                        f"| {row['group1']} | {row['group2']} | {row['meandiff']:.4f} | "
                        f"{_fmt_p(row['p_adj'])} | {row['reject']} |"
                    )
        else:
            lines.append(
                f"**Friedman test:** chi2={test['statistic']:.4f}, p={_fmt_p(test['p_value'])}, "
                f"{'significant' if test['significant'] else 'not significant'}"
            )
            if test["nemenyi"]:
                lines.append("")
                lines.append("**Nemenyi post-hoc (pairwise p-values):**")
                lines.append("| Pair | p-value |")
                lines.append("|---|---|")
                for pair, p in test["nemenyi"].items():
                    lines.append(f"| {pair.replace('|', ' vs ')} | {_fmt_p(p)} |")
        lines.append("")

    lines.append("## Pearson Correlations (complexity vs. performance)")
    lines.append("")
    lines.append(f"n = {correlation_rows[0]['n'] if correlation_rows else 'N/A'} models — "
                  "with only 3 models, treat r as descriptive; p-values are not meaningful (see evaluate.py).")
    lines.append("")
    lines.append("| x | y | r | p-value |")
    lines.append("|---|---|---|---|")
    for row in correlation_rows:
        lines.append(f"| {row['x']} | {row['y']} | {row['r']:.4f} | {_fmt_p(row['p_value'])} |")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(metrics_path=METRICS_PATH, report_dir=REPORT_DIR, alpha=ALPHA):
    with open(metrics_path, encoding="utf-8") as f:
        payload = json.load(f)

    arrays = payload["arrays"]
    metric_results = {metric: run_metric_pipeline(arrays, metric, alpha=alpha) for metric in METRICS}
    correlation_rows = format_correlations(payload["correlations"])
    h01 = evaluate_h01(payload)
    h02 = evaluate_h02(payload)
    ranking = rank_models(payload)

    os.makedirs(report_dir, exist_ok=True)

    report_md = render_markdown(payload, metric_results, correlation_rows, h01, h02, ranking)
    md_path = os.path.join(report_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    results_json = {
        "metric_results": metric_results,
        "correlations": correlation_rows,
        "h01": h01,
        "h02": h02,
        "ranking": ranking,
    }
    json_path = os.path.join(report_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2)

    print(f"Report saved to: {md_path}")
    print(f"Raw results saved to: {json_path}")
    return results_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 3: statistical analysis of Module 2's evaluation output.")
    parser.add_argument("--metrics-path", default=METRICS_PATH, help="Path to performance_metrics.json.")
    parser.add_argument("--report-dir", default=REPORT_DIR, help="Directory to write report.md / results.json into.")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="Significance level (default 0.05).")
    args = parser.parse_args()

    main(metrics_path=args.metrics_path, report_dir=args.report_dir, alpha=args.alpha)
