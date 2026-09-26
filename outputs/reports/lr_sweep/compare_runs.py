"""Regenerates the learning-rate comparison from the archived run folders next to this file.

Prints a per-run diagnostics table and paired exact McNemar tests (every run predicts the same
seed-42 test set), and writes lr_comparison_curves.png. Needs only the files in this folder:

    python outputs/reports/lr_sweep/compare_runs.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_EPOCHS = 25
MODELS = [("mobilenetv2", "MobileNetV2"), ("resnet18", "ResNet18"), ("vgg16", "VGG16")]
RUNS = [("1e-3", "lr-0.001"), ("1e-4", "lr-0.0001"), ("1e-5", "lr-0.00001"), ("1e-6", "lr-0.000001")]
PAIRS = [("1e-4", "1e-5"), ("1e-4", "1e-6"), ("1e-5", "1e-6"), ("1e-3", "1e-4")]


def load(folder, name):
    with open(os.path.join(HERE, folder, name), encoding="utf-8") as f:
        return json.load(f)


def diagnose(h):
    vl = h["val_loss"]
    n = len(vl)
    best = min(range(n), key=vl.__getitem__)
    return {
        "epochs_run": n,
        "stopped_by": "early stop" if n < MAX_EPOCHS else "epoch cap",
        "best_epoch": best + 1,
        "target_pass_epoch": h.get("target_pass_epoch"),
        "best_val_loss": vl[best],
        "final_val_loss": vl[-1],
        "final_train_loss": h["train_loss"][-1],
        # Largest epoch-to-epoch relative rise in val loss: instability / overshoot signal.
        "max_val_jump_pct": 100 * max(((b - a) / a for a, b in zip(vl, vl[1:]) if a > 0), default=0.0),
    }


def main():
    hist = {lr: load(folder, "training_history.json") for lr, folder in RUNS}
    perf = {lr: load(folder, "performance_metrics.json") for lr, folder in RUNS}

    print(f"{'LR':<5} {'Model':<12} {'Ep':>3} {'Stop':<10} {'Best':>4} {'>=95%':>5} "
          f"{'BestVL':>7} {'FinalVL':>7} {'Jump%':>6} {'TestAcc':>8} {'F1':>6} "
          f"{'HealthyR':>8} {'DisR':>6} {'Lat(ms)':>11}")
    for lr, _ in RUNS:
        for key, name in MODELS:
            d = diagnose(hist[lr][key])
            m = perf[lr]["models"][key]
            (tn, fp), (fn, tp) = m["confusion_matrix"]
            p = m["profile"]
            print(f"{lr:<5} {name:<12} {d['epochs_run']:>3} {d['stopped_by']:<10} {d['best_epoch']:>4} "
                  f"{str(d['target_pass_epoch']):>5} {d['best_val_loss']:>7.4f} {d['final_val_loss']:>7.4f} "
                  f"{d['max_val_jump_pct']:>6.0f} {m['test_metrics']['accuracy']:>8.4f} "
                  f"{m['test_metrics']['f1']:>6.4f} {tn / (tn + fp):>8.4f} {tp / (tp + fn):>6.4f} "
                  f"{p['latency_ms_mean']:>5.2f}±{p['latency_ms_std']:.2f}")

    y_true = perf["1e-4"]["arrays"]["y_true"]["mobilenetv2"]
    assert all(perf[lr]["arrays"]["y_true"][k] == y_true for lr, _ in RUNS for k, _ in MODELS), \
        "runs were not evaluated on the same test set"
    print(f"\nPaired exact McNemar tests (n = {len(y_true)} test images; "
          f"Bonferroni threshold for {len(MODELS) * len(PAIRS)} tests = {0.05 / (len(MODELS) * len(PAIRS)):.4f})")
    for key, name in MODELS:
        for a, b in PAIRS:
            ca = [p == t for p, t in zip(perf[a]["arrays"]["y_pred"][key], y_true)]
            cb = [p == t for p, t in zip(perf[b]["arrays"]["y_pred"][key], y_true)]
            only_a = sum(x and not y for x, y in zip(ca, cb))
            only_b = sum(y and not x for x, y in zip(ca, cb))
            pval = mcnemar([[0, only_a], [only_b, 0]], exact=True).pvalue
            print(f"  {name:<12} {a} vs {b}: only {a} correct = {only_a:>3}, only {b} correct = {only_b:>3}, p = {pval:.3g}")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    for col, (key, name) in enumerate(MODELS):
        for lr, _ in RUNS:
            h = hist[lr][key]
            ep = range(1, len(h["val_loss"]) + 1)
            line, = axes[0, col].plot(ep, h["val_loss"], marker="o", ms=3, label=f"lr={lr}")
            axes[0, col].plot(ep, h["train_loss"], ls="--", color=line.get_color(), alpha=0.45)
            axes[1, col].plot(ep, h["val_acc"], marker="o", ms=3, color=line.get_color())
        axes[0, col].set_title(f"{name} - loss (solid=val, dashed=train)")
        axes[0, col].set_yscale("log")
        axes[1, col].set_title(f"{name} - validation accuracy")
        axes[1, col].axhline(0.95, color="grey", ls=":", lw=1)
        axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross-entropy loss (log)")
    axes[1, 0].set_ylabel("Accuracy")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "lr_comparison_curves.png")
    fig.savefig(out, dpi=130)
    print(f"\nPlot written to {out}")


if __name__ == "__main__":
    main()
