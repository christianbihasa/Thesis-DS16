"""Chooses the final training configuration (A, B or C) from validation data only.

Applies the decision rule fixed before any ablation run (final_benchmark_plan.md §5.2):

  noise band  delta_m = max(|best val loss(A, seed 1) - best val loss(A, seed 2)|, 0.005), per model
  X replaces the simpler Y (B vs A, then C vs the winner) only if ALL hold:
    1. best val loss(X) < best val loss(Y) - delta_m for at least 2 of the 3 models
    2. no model has best val loss(X) > best val loss(Y) + delta_m
    3. every X run passes the blocking sanity gates (G1, G2, G4)
  otherwise the simpler config is kept. If any model sits within 25% of delta_m of a threshold,
  the result is flagged borderline and a second seed of the leading config is recommended; once it
  exists, comparisons use the mean over the seeds both configs share.

Reads only outputs/runs/<tag>/train/*_history.json and *_run.json -- never test-set files.

    python -m src.module2_training.compare_ablation            # all runs tagged abl-*
"""

import argparse
import glob
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module2_training.gates import failed_blocking  # noqa: E402
from src.module2_training.run_utils import read_json, write_json  # noqa: E402

MODELS = ("mobilenetv2", "resnet18", "vgg16")
ORDER = ("A", "B", "C")
DELTA_FLOOR = 0.005
BORDERLINE_FRACTION = 0.25


def load_runs(runs_dir, prefix):
    """{config: {seed: {model: {"history", "run", "tag"}}}} for every finished model run."""
    runs = {}
    for run_path in glob.glob(os.path.join(runs_dir, f"{prefix}*", "train", "*_run.json")):
        run = read_json(run_path)
        history_path = run_path.replace("_run.json", "_history.json")
        if not os.path.isfile(history_path):
            continue
        cfg, seed, model = run["recipe"]["config"], run["seed"], run["model"]
        runs.setdefault(cfg, {}).setdefault(seed, {})[model] = {
            "history": read_json(history_path), "run": run, "tag": run["tag"]}
    return runs


def summarize(history):
    vl, va, tl = history["val_loss"], history["val_acc"], history["train_loss"]
    best = min(range(len(vl)), key=vl.__getitem__)
    lr = history.get("lr", [])
    cut = next((i + 1 for i in range(1, len(lr)) if lr[i] < lr[0]), None)
    return {
        "best_val_loss": vl[best],
        "best_epoch": best + 1,
        "val_acc_at_best": va[best],
        "epochs_run": len(vl),
        "stopped_by": history.get("stopped_by"),
        "lr_first_cut_epoch": cut,
        "train_val_gap_at_best": vl[best] - tl[best],
        "failed_gates": failed_blocking(history["gates"]) if "gates" in history else ["gates missing"],
    }


def complete_seeds(runs, cfg):
    """Seeds for which all three models finished."""
    return sorted(s for s, by_model in runs.get(cfg, {}).items() if all(m in by_model for m in MODELS))


def mean_best_loss(runs, cfg, seeds, model):
    values = [summarize(runs[cfg][s][model]["history"])["best_val_loss"] for s in seeds]
    return sum(values) / len(values)


def noise_band(runs):
    seeds = complete_seeds(runs, "A")
    if len(seeds) < 2:
        return {m: DELTA_FLOOR for m in MODELS}, f"only {len(seeds)} complete A seed(s); using the floor {DELTA_FLOOR}"
    band = {}
    for m in MODELS:
        values = [summarize(runs["A"][s][m]["history"])["best_val_loss"] for s in seeds]
        band[m] = max(max(values) - min(values), DELTA_FLOOR)
    return band, f"from A seeds {seeds} (floor {DELTA_FLOOR})"


def compare(runs, x, y, band):
    """Applies the §5.2 rule to challenger x vs incumbent y."""
    shared = sorted(set(complete_seeds(runs, x)) & set(complete_seeds(runs, y)))
    seeds_x = shared or complete_seeds(runs, x)
    seeds_y = shared or complete_seeds(runs, y)
    rows, better, worse, borderline = {}, 0, 0, []
    for m in MODELS:
        vx, vy = mean_best_loss(runs, x, seeds_x, m), mean_best_loss(runs, y, seeds_y, m)
        diff, d = vx - vy, band[m]
        outcome = "better" if diff < -d else ("worse" if diff > d else "tie")
        better += outcome == "better"
        worse += outcome == "worse"
        if min(abs(diff - d), abs(diff + d)) < BORDERLINE_FRACTION * d:
            borderline.append(m)
        rows[m] = {"challenger": vx, "incumbent": vy, "diff": diff, "delta": d, "outcome": outcome}

    gate_failures = {f"{m} seed {s}": summarize(runs[x][s][m]["history"])["failed_gates"]
                     for s in complete_seeds(runs, x) for m in MODELS
                     if summarize(runs[x][s][m]["history"])["failed_gates"]}
    checks = {
        "rule1_better_in_2_of_3": better >= 2,
        "rule2_no_model_worse": worse == 0,
        "rule3_gates_pass": not gate_failures,
    }
    return {
        "challenger": x, "incumbent": y, "seeds_challenger": seeds_x, "seeds_incumbent": seeds_y,
        "per_model": rows, "checks": checks, "gate_failures": gate_failures,
        "challenger_wins": all(checks.values()), "borderline_models": borderline,
    }


def decide(runs):
    if not complete_seeds(runs, "A"):
        raise SystemExit("No complete config-A run (all three models) found; nothing to decide.")
    band, band_note = noise_band(runs)
    winner, comparisons = "A", []
    for challenger in ORDER[1:]:
        if not complete_seeds(runs, challenger):
            continue
        result = compare(runs, challenger, winner, band)
        comparisons.append(result)
        if result["challenger_wins"]:
            winner = challenger

    borderline = [c for c in comparisons if c["borderline_models"]]
    second_seed = None
    if borderline and len(complete_seeds(runs, winner)) < 2:
        second_seed = winner
    return {"winner": winner, "noise_band": band, "noise_band_source": band_note,
            "comparisons": comparisons, "recommend_second_seed_for": second_seed}


def render(runs, decision):
    lines = ["# Ablation summary: choice of the final training configuration", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m src.module2_training.compare_ablation`. "
             "Uses validation data only (training histories); the test set was not read.", "",
             f"## Decision: **config {decision['winner']}**", ""]
    if decision["recommend_second_seed_for"]:
        lines += [f"> **Borderline:** at least one model sits within {BORDERLINE_FRACTION:.0%} of the noise band. "
                  f"Run a second seed of config {decision['recommend_second_seed_for']} and re-run this script "
                  "before Phase 4 (plan §5.2).", ""]

    lines += ["## Runs", "",
              "| Config | Seed | Model | Best val loss | Best epoch | Val acc @ best | Epochs | Stopped by | "
              "LR cut @ epoch | Val - train loss @ best | Failed gates |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cfg in ORDER:
        for seed in sorted(runs.get(cfg, {})):
            for m in MODELS:
                if m not in runs[cfg][seed]:
                    lines.append(f"| {cfg} | {seed} | {m} | *missing* | | | | | | | |")
                    continue
                s = summarize(runs[cfg][seed][m]["history"])
                lines.append(
                    f"| {cfg} | {seed} | {m} | {s['best_val_loss']:.4f} | {s['best_epoch']} | "
                    f"{s['val_acc_at_best']:.4f} | {s['epochs_run']} | {s['stopped_by']} | "
                    f"{s['lr_first_cut_epoch'] or '-'} | {s['train_val_gap_at_best']:.4f} | "
                    f"{', '.join(s['failed_gates']) or 'none'} |")

    lines += ["", f"## Noise band ({decision['noise_band_source']})", "",
              "| Model | delta |", "|---|---|"]
    lines += [f"| {m} | {d:.4f} |" for m, d in decision["noise_band"].items()]

    for c in decision["comparisons"]:
        lines += ["", f"## {c['challenger']} vs {c['incumbent']}: "
                      f"{'**' + c['challenger'] + ' wins**' if c['challenger_wins'] else 'keep ' + c['incumbent']}", "",
                  f"Seeds: {c['challenger']} {c['seeds_challenger']}, {c['incumbent']} {c['seeds_incumbent']}", "",
                  "| Model | Challenger | Incumbent | Difference | delta | Outcome |", "|---|---|---|---|---|---|"]
        for m, r in c["per_model"].items():
            flag = " (borderline)" if m in c["borderline_models"] else ""
            lines.append(f"| {m} | {r['challenger']:.4f} | {r['incumbent']:.4f} | {r['diff']:+.4f} | "
                         f"{r['delta']:.4f} | {r['outcome']}{flag} |")
        lines += [""] + [f"- {name.replace('_', ' ')}: {'yes' if ok else 'NO'}" for name, ok in c["checks"].items()]
        for run, failed in c["gate_failures"].items():
            lines.append(f"  - gate failure {run}: {', '.join(failed)}")
    return "\n".join(lines) + "\n"


def main(runs_dir, prefix, out_dir):
    runs = load_runs(runs_dir, prefix)
    decision = decide(runs)
    os.makedirs(out_dir, exist_ok=True)
    md_path = os.path.join(out_dir, "ablation_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render(runs, decision))
    write_json(os.path.join(out_dir, "decision.json"), decision)
    print(f"Winner: config {decision['winner']}"
          + (f" (borderline: run a second seed of {decision['recommend_second_seed_for']})"
             if decision["recommend_second_seed_for"] else ""))
    print(f"Summary written to {md_path}")
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply the fixed ablation decision rule (validation data only).")
    parser.add_argument("--runs-dir", default=os.path.join(REPO_ROOT, "outputs", "runs"))
    parser.add_argument("--prefix", default="abl-", help="Only runs whose tag starts with this (default abl-).")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "outputs", "reports", "ablation"))
    args = parser.parse_args()
    main(args.runs_dir, args.prefix, args.out_dir)
