"""Chooses the learning rate from the corn-only LR sweep, on validation data only.

The sweep trains all three models with configuration A (Adam, constant LR, no augmentation) at
1e-3, 1e-4, 1e-5 and 1e-6 (tags corn-lr-<rate>). One rate is then used for every model, as in the
original study. Decision rule, fixed before any sweep run:

  1. For each model, rank the four rates by best validation loss (1 = lowest). A run that fails a
     blocking training gate (G1 collapse, G2 did not learn) gets the worst rank for that model.
  2. Choose the rate with the lowest mean rank across the three models.
  3. Ties: the lower mean best validation loss wins.

Reads only outputs/runs/<prefix>*/train/*_history.json and *_run.json -- never test-set files.

    python -m src.module2_training.select_lr                   # tags corn-lr-*
"""

import argparse
import glob
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module2_training.run_utils import read_json, write_json  # noqa: E402

MODELS = ("mobilenetv2", "resnet18", "vgg16")
LABELS = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}
RANKING_GATES = ("G1_no_collapse", "G2_learned")


def load_sweep(runs_dir, prefix):
    """{lr: {model: summary}} for every finished model run of the sweep."""
    sweep = {}
    for run_path in glob.glob(os.path.join(runs_dir, f"{prefix}*", "train", "*_run.json")):
        run = read_json(run_path)
        history_path = run_path.replace("_run.json", "_history.json")
        if not os.path.isfile(history_path):
            continue
        h = read_json(history_path)
        vl, va = h["val_loss"], h["val_acc"]
        best = min(range(len(vl)), key=vl.__getitem__)
        failed = [g for g in RANKING_GATES if g in h.get("gates", {}) and not h["gates"][g]["passed"]]
        sweep.setdefault(run["recipe"]["learning_rate"], {})[run["model"]] = {
            "tag": run["tag"], "best_val_loss": vl[best], "best_epoch": best + 1, "val_acc_at_best": va[best],
            "epochs_run": len(vl), "stopped_by": h.get("stopped_by"), "failed_gates": failed,
            "train_seconds": h.get("train_seconds"),
        }
    return sweep


def decide(sweep):
    rates = sorted(r for r, by_model in sweep.items() if all(m in by_model for m in MODELS))
    missing = sorted(r for r in sweep if r not in rates)
    if not rates:
        raise SystemExit("No learning rate has finished runs for all three models.")
    ranks = {r: {} for r in rates}
    for m in MODELS:
        def key(r):
            s = sweep[r][m]
            return (1 if s["failed_gates"] else 0, s["best_val_loss"])
        for rank, r in enumerate(sorted(rates, key=key), start=1):
            ranks[r][m] = rank
    mean_rank = {r: sum(ranks[r].values()) / len(MODELS) for r in rates}
    mean_loss = {r: sum(sweep[r][m]["best_val_loss"] for m in MODELS) / len(MODELS) for r in rates}
    chosen = min(rates, key=lambda r: (mean_rank[r], mean_loss[r]))
    per_model_best = {m: min(rates, key=lambda r: (1 if sweep[r][m]["failed_gates"] else 0,
                                                   sweep[r][m]["best_val_loss"])) for m in MODELS}
    return {"learning_rate": chosen, "rates": rates, "incomplete_rates": missing, "ranks": ranks,
            "mean_rank": mean_rank, "mean_best_val_loss": mean_loss, "per_model_best": per_model_best,
            "all_models_agree": len(set(per_model_best.values())) == 1}


def render(sweep, d):
    lines = ["# Learning-rate sweep (corn only): choice of the learning rate", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m src.module2_training.select_lr`. "
             "Configuration A (Adam, constant rate, no augmentation), seed 42. Validation data only.", "",
             f"## Decision: **learning rate {d['learning_rate']:g}**"
             + (" (lowest best validation loss for all three models)" if d["all_models_agree"]
                else " (lowest mean rank across the three models)"), "",
             "## Best validation loss (Table IV.3)", "",
             "| LR | " + " | ".join(LABELS[m] for m in MODELS) + " | Mean rank |",
             "|---|" + "---|" * (len(MODELS) + 1)]
    for r in d["rates"]:
        cells = []
        for m in MODELS:
            s = sweep[r][m]
            cell = f"{s['best_val_loss']:.4f}"
            if s["failed_gates"]:
                cell += f" ({', '.join(g.split('_')[0] for g in s['failed_gates'])} failed)"
            if d["per_model_best"][m] == r:
                cell = f"**{cell}**"
            cells.append(cell)
        lines.append(f"| {r:g} | " + " | ".join(cells) + f" | {d['mean_rank'][r]:.2f} |")
    lines += ["", "## Runs", "",
              "| LR | Model | Best val loss | Best epoch | Val acc @ best | Epochs | Stopped by | Train time (min) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in d["rates"]:
        for m in MODELS:
            s = sweep[r][m]
            t = f"{s['train_seconds'] / 60:.1f}" if s.get("train_seconds") else "-"
            lines.append(f"| {r:g} | {LABELS[m]} | {s['best_val_loss']:.4f} | {s['best_epoch']} | "
                         f"{s['val_acc_at_best']:.4f} | {s['epochs_run']} | {s['stopped_by']} | {t} |")
    if d["incomplete_rates"]:
        lines += ["", f"Incomplete rates (ignored): {', '.join(f'{r:g}' for r in d['incomplete_rates'])}"]
    return "\n".join(lines) + "\n"


def main(runs_dir, prefix, out_dir):
    sweep = load_sweep(runs_dir, prefix)
    decision = decide(sweep)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "lr_summary.md"), "w", encoding="utf-8") as f:
        f.write(render(sweep, decision))
    write_json(os.path.join(out_dir, "decision.json"), {**decision, "runs": sweep})
    print(f"Chosen learning rate: {decision['learning_rate']:g}")
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply the fixed learning-rate rule (validation data only).")
    parser.add_argument("--runs-dir", default=os.path.join(REPO_ROOT, "outputs", "runs"))
    parser.add_argument("--prefix", default="corn-lr-")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "outputs", "reports", "corn", "lr_sweep"))
    args = parser.parse_args()
    main(args.runs_dir, args.prefix, args.out_dir)
