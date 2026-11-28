"""Every table and number Chapters III-V quote, generated from the run outputs (corn-only revision).

Writes outputs/runs/<tag>/thesis_tables.md with the tables in the same layout as the manuscript, so
the values can be copied straight in and every figure in the text has one traceable source. Reads:

  datasets/manifest.csv, outputs/reports/corn/split_lock.json         (dataset and split)
  outputs/reports/corn/lr_sweep/decision.json                        (LR sweep, Table IV.3)
  outputs/reports/corn/ablation/decision.json                        (ablation, Table IV.4)
  outputs/runs/<tag>/performance_metrics.json                        (Module 2 aggregate)
  outputs/runs/<tag>/statistical_reports/results.json                (Module 3)
  outputs/runs/<checkpoint tag>/train/<model>_history.json           (training results)
  outputs/runs/<tag>/error_analysis/summary.json                     (error analysis, optional)

    python -m src.module3_statistics.thesis_tables --tag corn-final
"""

import argparse
import csv
import json
import os
import time
from collections import Counter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODELS = ("mobilenetv2", "resnet18", "vgg16")
LABELS = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}
REPORTS = os.path.join(REPO_ROOT, "outputs", "reports", "corn")


def read_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def num(x, d=4):
    return "n/a" if x is None else f"{x:.{d}f}"


def p_fmt(p):
    if p is None:
        return "n/a"
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"


def bold_best(values, lower_is_better=False, fmt=str):
    """Formats a row of values and bolds the best one(s) (ties all bold)."""
    valid = [v for v in values if v is not None]
    if not valid:
        return [fmt(v) for v in values]
    best = fmt(min(valid) if lower_is_better else max(valid))
    # Compared as displayed, so values that print the same (a tie at the shown precision) are all bold.
    return [f"**{fmt(v)}**" if v is not None and fmt(v) == best else fmt(v) for v in values]


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def dataset_section():
    path = os.path.join(REPO_ROOT, "datasets", "manifest.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by = Counter((r.get("source", r["crop"]), r["binary_label"]) for r in rows)
    labels = Counter((r.get("source", r["crop"]), r["disease_status"], r["binary_label"]) for r in rows)
    sources = sorted({s for s, _ in by})
    L = ["## Table III.1: Dataset composition after removing exact duplicates", ""]
    body = [[s, f"{by[(s, '0')]:,}", f"{by[(s, '1')]:,}", f"{by[(s, '0')] + by[(s, '1')]:,}"] for s in sources]
    h, d = sum(by[(s, "0")] for s in sources), sum(by[(s, "1")] for s in sources)
    body.append(["**Total**", f"**{h:,} ({h / (h + d):.1%})**", f"**{d:,} ({d / (h + d):.1%})**", f"**{h + d:,}**"])
    L += table(["Source", "Healthy", "Diseased", "Total"], body) + [""]
    L += ["Source labels (Figure IV.4 mapping):", ""]
    L += table(["Source", "Source label", "Binary class", "Images"],
               [[s, st, "healthy" if b == "0" else "diseased", f"{n:,}"] for (s, st, b), n in sorted(labels.items())])
    L.append("")

    lock = read_json(os.path.join(REPORTS, "split_lock.json"))
    if lock:
        y = {int(i): int(r["binary_label"]) for i, r in enumerate(rows)}
        src = {i: r.get("source", r["crop"]) for i, r in enumerate(rows)}
        L += ["## Split (80/10/10, seed 42) and test set per source (Table IV.2)", ""]
        split_rows = []
        for name in ("train", "val", "test"):
            idx = lock.get(f"{name}_indices") or []
            hh = sum(1 for i in idx if y[i] == 0)
            split_rows.append([name, f"{len(idx):,}", f"{hh:,}", f"{len(idx) - hh:,}"])
        L += table(["Split", "Images", "Healthy", "Diseased"], split_rows) + [""]
        test = lock.get("test_indices") or []
        per = Counter((src[i], y[i]) for i in test)
        L += table(["Source", "Test images", "Healthy", "Diseased"],
                   [[s, per[(s, 0)] + per[(s, 1)], per[(s, 0)], per[(s, 1)]] for s in sources]
                   + [["**Total**", f"**{len(test)}**", f"**{lock['test_healthy']}**", f"**{lock['test_diseased']}**"]])
        train = lock.get("train_indices") or []
        if train:
            c0 = sum(1 for i in train if y[i] == 0)
            c1 = len(train) - c0
            L += ["", f"Class weights (training split, n / (2 x count)): healthy **{len(train) / (2 * c0):.4f}**, "
                      f"diseased **{len(train) / (2 * c1):.4f}**."]
        L.append("")
    return L


def lr_section():
    d = read_json(os.path.join(REPORTS, "lr_sweep", "decision.json"))
    if not d:
        return ["## Table IV.3: Learning-rate sweep -- not run yet", ""]
    L = [f"## Table IV.3: Learning-rate sweep, best validation loss (chosen: {float(d['learning_rate']):g})", ""]
    runs = d["runs"]
    rows = []
    for r in d["rates"]:
        cells = []
        for m in MODELS:
            s = runs[str(r)][m] if str(r) in runs else runs[r][m]
            c = f"{s['best_val_loss']:.4f}" + (" (failed " + ", ".join(g.split("_")[0] for g in s["failed_gates"]) + ")"
                                               if s["failed_gates"] else "")
            cells.append(f"**{c}**" if float(d["per_model_best"][m]) == float(r) else c)
        rows.append([f"{float(r):g}", *cells])
    L += table(["LR", *[LABELS[m] for m in MODELS]], rows)
    L += ["", f"*Note. Bold marks each model's lowest validation loss. "
              f"{'All three models agree.' if d['all_models_agree'] else 'Models disagree; the rate with the lowest mean rank was chosen.'}*", ""]
    return L


def ablation_section():
    d = read_json(os.path.join(REPORTS, "ablation", "decision.json"))
    if not d:
        return ["## Table IV.4: Ablation -- not run yet", ""]
    L = [f"## Table IV.4: Ablation, best validation loss (decision: configuration {d['winner']})", ""]
    vals = {}
    for c in d["comparisons"]:
        for m, r in c["per_model"].items():
            vals[(c["challenger"], m)] = r["challenger"]
            vals[(c["incumbent"], m)] = r["incumbent"]
    names = {"A": "A. Adam, constant LR", "B": "B. A + scheduler", "C": "C. B + augmentation + AdamW"}
    rows = [[names[c], *[num(vals.get((c, m))) for m in MODELS]] for c in ("A", "B", "C")]
    rows.append(["Noise band δ", *[num(d["noise_band"][m]) for m in MODELS]])
    L += table(["Config", *[LABELS[m] for m in MODELS]], rows) + [""]
    for c in d["comparisons"]:
        verdict = "adopted" if c["challenger_wins"] else f"not adopted; {c['incumbent']} kept"
        outcomes = ", ".join(f"{LABELS[m]} {r['outcome']}" for m, r in c["per_model"].items())
        L.append(f"- {c['challenger']} vs {c['incumbent']}: {verdict} ({outcomes}; seeds "
                 f"{c['seeds_challenger']} vs {c['seeds_incumbent']}).")
    L.append("")
    return L


def config_section():
    """Table III.2 from the two decisions (kept in step with CONFIGS in train_all.py, which needs torch)."""
    lr = read_json(os.path.join(REPORTS, "lr_sweep", "decision.json"))
    ab = read_json(os.path.join(REPORTS, "ablation", "decision.json"))
    if not (lr and ab):
        return ["## Table III.2: Final training configuration -- not decided yet", ""]
    w, rate = ab["winner"], float(lr["learning_rate"])
    optimizer = (f"AdamW, learning rate {rate:g}, weight decay 1e-2" if w == "C"
                 else f"Adam, learning rate {rate:g}, no weight decay")
    schedule = ("Constant learning rate" if w == "A"
                else "ReduceLROnPlateau on validation loss (factor 0.1, patience 1, minimum 1e-6)")
    augment = ("Random horizontal and vertical flips, rotation up to ±15°, color jitter (training images only)"
               if w == "C" else "None")
    L = [f"## Table III.2: Final training configuration (configuration {w})", ""]
    L += table(["Setting", "Value"], [["Optimizer", optimizer], ["Batch size", "32"],
                                      ["Learning-rate schedule", schedule], ["Augmentation", augment]])
    L += ["", f"Placeholders: [[CONFIG]] = {w}; [[T32_OPTIMIZER]] = {optimizer}; [[T32_SCHEDULE]] = {schedule}", ""]
    return L


def training_section(pm):
    L = ["## Training results of the final models (new table: training results)", ""]
    rows, ok = [], False
    for m in MODELS:
        tag = pm["models"][m]["checkpoint"]["tag"]
        h = read_json(os.path.join(REPO_ROOT, "outputs", "runs", tag, "train", f"{m}_history.json"))
        if not h:
            rows.append([LABELS[m], *["n/a"] * 9])
            continue
        ok = True
        b = h["best_epoch"] - 1
        rows.append([LABELS[m], len(h["val_loss"]), h["best_epoch"], h["stopped_by"], h.get("target_pass_epoch") or "never",
                     f"{h['train_loss'][b]:.4f} / {h['val_loss'][b]:.4f}",
                     f"{pct(h['train_acc'][b])} / {pct(h['val_acc'][b])}",
                     f"{h['val_loss'][b] - h['train_loss'][b]:+.4f}",
                     f"{h['train_seconds'] / 60:.1f}", f"{sum(h['epoch_seconds']) / len(h['epoch_seconds']):.1f}"])
    L += table(["Model", "Epochs run", "Best epoch", "Stopped by", "First epoch ≥ 95% val acc",
                "Loss train / val @ best", "Accuracy train / val @ best", "Val − train loss @ best",
                "Training time (min)", "Seconds per epoch"], rows)
    if ok:
        L += ["", f"Checkpoints: {', '.join(sorted({pm['models'][m]['checkpoint']['tag'] for m in MODELS}))} "
                  "(lowest validation loss epoch)."]
    L.append("")
    return L


def results_section(pm, st):
    ms = [pm["models"][m] for m in MODELS]
    L = ["## Table IV.1: Final results (seed 42 holdout unless stated)", ""]

    def row(label, values, fmt, lower=False):
        return [label, *bold_best(values, lower, fmt)]

    acc = [e["test_metrics"]["accuracy"] for e in ms]
    ci = [e["accuracy_wilson_ci"] for e in ms]
    acc_cells = bold_best(acc, False, lambda v: pct(v))
    acc_cells = [f"{a} [{100 * c['low']:.2f}, {100 * c['high']:.2f}]" for a, c in zip(acc_cells, ci)]
    rows = [["Test accuracy [95% Wilson CI], seed 42", *acc_cells],
            row("Sensitivity (diseased recall)", [e["per_class"]["recall"][1] for e in ms], pct),
            row("Specificity (healthy recall)", [e["per_class"]["recall"][0] for e in ms], pct),
            row("Precision (diseased)", [e["per_class"]["precision"][1] for e in ms], pct),
            row("F1-score (diseased)", [e["per_class"]["f1"][1] for e in ms], pct),
            row("Macro-F1", [e["test_metrics"]["f1"] for e in ms], lambda v: f"{v:.3f}")]
    seeds = [e.get("seed_replicates") for e in ms]
    if all(seeds):
        rows.append(["Holdout accuracy, seeds " + "/".join(t.split("-s")[-1] if "-s" in t else "42" for t in seeds[0]["tags"]),
                     *[f"{100 * s['accuracy_mean']:.2f} ± {100 * s['accuracy_std']:.2f}%" for s in seeds]])
    cvs = [e.get("cross_validation") for e in ms]
    if all(cvs):
        rows.append(["5-fold CV accuracy", *[f"{100 * c['accuracy_mean']:.2f} ± {100 * c['accuracy_std']:.2f}%" for c in cvs]])
    prof = [e["profile"] for e in ms]
    rows += [row("Parameters", [p["params"] for p in prof], lambda v: f"{v:,}", True),
             row("Checkpoint size", [p["size_mb"] for p in prof], lambda v: f"{v:.2f} MB", True)]
    if all("flops" in p for p in prof):
        rows.append(row("GFLOPs per 224x224 image", [p["flops"] / 1e9 for p in prof], lambda v: f"{v:.3f}", True))
    if all("cpu_latency_ms_mean" in p for p in prof):
        rows.append(row("CPU latency, batch 1, 4 threads", [p["cpu_latency_ms_mean"] for p in prof],
                        lambda v: f"{v:.2f} ms", True))
    gpu_label = ("GPU latency, batch 1 (median of repeats)" if "median" in prof[0].get("latency_source", "")
                 else "GPU latency, batch 1")
    rows.append(row(gpu_label,
                    [p["latency_ms_mean"] for p in prof], lambda v: f"{v:.3f} ms", True))
    L += table(["Measure", *[LABELS[m] for m in MODELS]], rows) + [""]

    mob, res, vgg = prof
    L += ["### Ratios quoted in the text (MobileNetV2 vs ResNet18 / VGG16)", ""]
    ratios = [("fewer parameters", "params"), ("smaller checkpoint", "size_mb")]
    if "flops" in mob:
        ratios.append(("fewer FLOPs", "flops"))
    for label, k in ratios:
        L.append(f"- {label}: {res[k] / mob[k]:.1f}x and {vgg[k] / mob[k]:.1f}x")
    if "cpu_latency_ms_mean" in mob:
        L.append(f"- CPU latency: {res['cpu_latency_ms_mean'] / mob['cpu_latency_ms_mean']:.2f}x and "
                 f"{vgg['cpu_latency_ms_mean'] / mob['cpu_latency_ms_mean']:.1f}x faster")
    g = mob["latency_ms_mean"]
    L.append(f"- GPU latency: ResNet18 / MobileNetV2 = {res['latency_ms_mean'] / g:.2f}; VGG16 / MobileNetV2 = "
             f"{vgg['latency_ms_mean'] / g:.2f} (>1 means MobileNetV2 is faster)")
    cm = ms[0]["confusion_matrix"]
    (tn, fp), (fn, tp) = cm
    L += [f"- MobileNetV2 negative predictive value (healthy predictions that are truly healthy): "
          f"{pct(tn / (tn + fn) if tn + fn else None)} ({fn} missed diseased leaves); precision {pct(tp / (tp + fp))} "
          f"({fp} false alarms of {tn + fp} healthy)", ""]

    L += ["## Table IV.5: Confusion matrices (seed 42; diseased = positive class)", ""]
    L += table(["Model", "Healthy → Healthy", "Healthy → Diseased", "Diseased → Healthy", "Diseased → Diseased"],
               [[LABELS[m], e["confusion_matrix"][0][0], e["confusion_matrix"][0][1], e["confusion_matrix"][1][0],
                 e["confusion_matrix"][1][1]] for m, e in zip(MODELS, ms)]) + [""]

    if all(e.get("per_subgroup") for e in ms):
        for kind, title in (("by_source", "Table IV.6: Results per source dataset, per model"),
                            ("by_label", "Table IV.7: Results per source label (disease), per model")):
            groups = list(ms[0]["per_subgroup"][kind])
            L += [f"## {title}", "",
                  "Accuracy [95% Wilson CI]; healthy recall / diseased recall; n = healthy / diseased test images.", ""]
            body = []
            for g in groups:
                r0 = ms[0]["per_subgroup"][kind][g]
                cells = []
                for e in ms:
                    r = e["per_subgroup"][kind][g]
                    hr = "–" if r["healthy_recall"] is None else f"{100 * r['healthy_recall']:.2f}"
                    dr = "–" if r["diseased_recall"] is None else f"{100 * r['diseased_recall']:.2f}"
                    c = r["accuracy_wilson_ci"]
                    cells.append(f"{pct(r['accuracy'])} [{100 * c['low']:.1f}, {100 * c['high']:.1f}] ({hr} / {dr})")
                body.append([g, f"{r0['n_healthy']} / {r0['n_diseased']}", *cells])
            L += table(["Group", "n (H / D)", *[LABELS[m] for m in MODELS]], body) + [""]

    if all(seeds):
        L += ["## Holdout accuracy across seeds", ""]
        L += table(["Model", *[f"Seed {t.split('-s')[-1] if '-s' in t else '42'}" for t in seeds[0]["tags"]], "Mean ± SD"],
                   [[LABELS[m], *[pct(a) for a in s["accuracy"]],
                     f"{100 * s['accuracy_mean']:.2f}% ± {100 * s['accuracy_std']:.2f}%"] for m, s in zip(MODELS, seeds)]) + [""]
    if all(cvs):
        L += ["## 5-fold CV held-out accuracy", ""]
        L += table(["Model", "F1", "F2", "F3", "F4", "F5", "Mean ± SD", "Macro-F1"],
                   [[LABELS[m], *[f"{100 * a:.2f}" for a in c["fold_accuracy"]],
                     f"{100 * c['accuracy_mean']:.2f} ± {100 * c['accuracy_std']:.2f}",
                     f"{c['f1_mean']:.3f} ± {c['f1_std']:.3f}"] for m, c in zip(MODELS, cvs)])
        failed = {LABELS[m]: c["fold_gates_failed"] for m, c in zip(MODELS, cvs) if c.get("fold_gates_failed")}
        L += ["", f"CV folds with failed blocking gates: {failed or 'none'}", ""]

    if st:
        L += ["## Statistical tests (Section IV.E text)", ""]
        for metric, r in st["metric_results"].items():
            norm = r["normality"]["per_model"]
            ps = "/".join(p_fmt(norm[m]["p_value"]) if isinstance(norm.get(m), dict) else "n/a" for m in MODELS)
            t = r["test"] or {}
            if r["branch"].startswith("param") or "f_statistic" in t:
                L.append(f"- **{metric}**: Shapiro-Wilk p = {ps} -> repeated-measures ANOVA F = {num(t.get('f_statistic'), 2)}, "
                         f"p = {p_fmt(t.get('p_value'))}; Greenhouse-Geisser ε = {num(t.get('gg_epsilon'), 3)}, "
                         f"corrected p = {p_fmt(t.get('p_value_gg'))}; post-hoc run: {t.get('tukey') is not None}")
            else:
                L.append(f"- **{metric}**: Shapiro-Wilk p = {ps} -> Friedman χ² = {num(t.get('statistic'), 2)}, "
                         f"p = {p_fmt(t.get('p_value'))}; Nemenyi run: {t.get('nemenyi') is not None}")
                if t.get("nemenyi"):
                    L.append(f"  - Nemenyi: {json.dumps(t['nemenyi'].get('p_values', t['nemenyi']))[:300]}")
        L += ["", "### Table IV.9: Pairwise exact McNemar tests (Holm-corrected)", ""]
        L += table(["Pair", "Only first correct", "Only second correct", "p", "Holm p"],
                   [[f"{LABELS[r['model_a']]} vs {LABELS[r['model_b']]}", r["only_a_correct"], r["only_b_correct"],
                     p_fmt(r["p_value"]), p_fmt(r["p_holm"])] for r in st["mcnemar"]["pairs"]])
        h01, h02 = st["h01"], st["h02"]
        L += ["", f"- H01: {h01.get('verdict')} -- MobileNetV2 accuracy {pct(h01.get('test_accuracy'))}, Wilson CI "
                  f"[{pct(h01['wilson_ci'][0])}, {pct(h01['wilson_ci'][1])}], CI includes 95%: {h01.get('ci_includes_threshold')}",
              f"- H02: {h02.get('verdict')}", ""]
        L += ["### Pearson correlations (descriptive, n = 3)", ""]
        L += table(["x", "y", "r"], [[c["x"], c["y"], num(c["r"], 3)] for c in st["correlations"]]) + [""]
    return L


def error_section(tag):
    s = read_json(os.path.join(REPO_ROOT, "outputs", "runs", tag, "error_analysis", "summary.json"))
    if not s:
        return ["## Error analysis -- not run yet", ""]
    return ["## Error analysis", "",
            f"See outputs/runs/{tag}/error_analysis/error_analysis.md for the full tables and figures "
            "(Tables IV.E1-IV.E4).", ""]


def main(tag):
    base = os.path.join(REPO_ROOT, "outputs", "runs", tag)
    pm = read_json(os.path.join(base, "performance_metrics.json"))
    st = read_json(os.path.join(base, "statistical_reports", "results.json"))
    L = [f"# Thesis tables and numbers (run `{tag}`)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m src.module3_statistics.thesis_tables`.", ""]
    L += dataset_section() + config_section() + lr_section() + ablation_section()
    if pm:
        L += training_section(pm) + results_section(pm, st) + error_section(tag)
    else:
        L += [f"(No performance_metrics.json for {tag} yet.)", ""]
    path = os.path.join(base, "thesis_tables.md")
    os.makedirs(base, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"Thesis tables written to {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write every manuscript table from the run outputs.")
    parser.add_argument("--tag", default="corn-final")
    main(parser.parse_args().tag)
