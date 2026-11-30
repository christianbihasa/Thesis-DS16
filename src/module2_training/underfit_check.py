"""Underfitting checks for the three final models (MobileNetV2, ResNet18, VGG16).

A model underfits when it cannot fit even its own training data: training accuracy stays low,
training loss barely falls, or training stops while the model is still improving. These checks
look for each of those signs.

Part 1, from the saved training histories (no GPU needed). Runs checked: the three seeds of the
final recipe (42, 43, 44) and the 15 cross-validation folds.
  U1  training accuracy at the kept epoch is at least 98%
  U2  training loss at the kept epoch is at most a quarter of the epoch-1 training loss
  U3  training ended by early stopping (validation loss stopped improving), not at the epoch cap
A control set (the learning-rate sweep's rejected rates, 1e-3 and 1e-6) is run through the same
checks and is expected to fail some of them; it shows the checks can fail. It does not count
toward the result.

Part 2, --live (GPU and saved checkpoints; run on the training machine):
  U4  each kept checkpoint, re-scored in eval mode on the whole training split (3,636 images),
      gets at least 98% accuracy
  U5  starting from ImageNet weights with the final recipe (Adam, LR 1e-4, weighted
      cross-entropy), each model fits one fixed batch of 32 training images to 100% within 50 steps

Usage:
  python -m src.module2_training.underfit_check            # part 1
  python -m src.module2_training.underfit_check --live     # parts 1 and 2
Writes outputs/runs/corn-final/underfit_check.md (and .json).
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

RUNS_DIR = os.path.join(REPO_ROOT, "outputs", "runs")
OUT_DIR = os.path.join(RUNS_DIR, "corn-final")
MODELS = ("mobilenetv2", "resnet18", "vgg16")
PRETTY = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}

SEED_RUNS = {42: "corn-abl-A-s42", 43: "corn-abl-A-s43", 44: "corn-final-train-s44"}
CONTROL_RUNS = {"LR 1e-3": "corn-lr-0.001", "LR 1e-6": "corn-lr-0.000001"}
CV_DIR = os.path.join(OUT_DIR, "cv_folds")

MIN_TRAIN_ACC = 0.98      # U1, U4
MAX_LOSS_RATIO = 0.25     # U2
ONE_BATCH_STEPS = 50      # U5
ONE_BATCH_SIZE = 32


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _max_epochs(run_json, history):
    if run_json and run_json.get("recipe", {}).get("max_epochs"):
        return run_json["recipe"]["max_epochs"]
    return 25


def history_checks(history, max_epochs):
    """U1-U3 for one training history."""
    vl = history["val_loss"]
    best = min(range(len(vl)), key=vl.__getitem__)
    tr_acc, tr_loss, tr_loss_1 = history["train_acc"][best], history["train_loss"][best], history["train_loss"][0]
    ratio = tr_loss / tr_loss_1 if tr_loss_1 > 0 else 0.0
    epochs = len(vl)
    capped = epochs >= max_epochs and best + 1 == epochs
    return {
        "epochs": epochs, "kept_epoch": best + 1, "max_epochs": max_epochs,
        "train_acc": tr_acc, "val_acc": history["val_acc"][best],
        "train_loss_1": tr_loss_1, "train_loss": tr_loss, "val_loss": vl[best], "loss_ratio": ratio,
        "U1": tr_acc >= MIN_TRAIN_ACC,
        "U2": ratio <= MAX_LOSS_RATIO,
        "U3": not capped,
    }


def collect_histories():
    rows = []
    for seed, tag in SEED_RUNS.items():
        for m in MODELS:
            d = os.path.join(RUNS_DIR, tag, "train")
            h = _read(os.path.join(d, f"{m}_history.json"))
            run = _read(os.path.join(d, f"{m}_run.json")) if os.path.isfile(os.path.join(d, f"{m}_run.json")) else None
            rows.append({"group": "final", "model": m, "run": f"seed {seed}", **history_checks(h, _max_epochs(run, h))})
    for m in MODELS:
        for k in range(1, 6):
            rec = _read(os.path.join(CV_DIR, f"{m}_fold{k}.json"))
            rows.append({"group": "final", "model": m, "run": f"CV fold {k}",
                         **history_checks(rec["history"], _max_epochs(rec, rec["history"]))})
    for name, tag in CONTROL_RUNS.items():
        for m in MODELS:
            d = os.path.join(RUNS_DIR, tag, "train")
            path = os.path.join(d, f"{m}_history.json")
            if os.path.isfile(path):
                h = _read(path)
                run = _read(os.path.join(d, f"{m}_run.json")) if os.path.isfile(os.path.join(d, f"{m}_run.json")) else None
                rows.append({"group": "control", "model": m, "run": name, **history_checks(h, _max_epochs(run, h))})
    return rows


def live_checks():
    """U4 and U5. Imports torch and the data pipeline only here."""
    import torch
    from src.module1_preprocessing.preprocessing import (
        BATCH_SIZE, class_weights, full_dataset, make_loader, train_indices, val_indices)
    from src.module2_training.evaluate import load_saved_model, predict
    from src.module2_training.models import MODEL_BUILDERS
    from src.module2_training.run_utils import set_seed
    from src.module2_training.train_all import CONFIGS, build_training_components
    from torch.utils.data import Subset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_loader = make_loader(Subset(full_dataset, train_indices), shuffle=False)
    val_loader = make_loader(Subset(full_dataset, val_indices), shuffle=False)

    u4 = []
    for seed, tag in SEED_RUNS.items():
        for m in MODELS:
            model, _ = load_saved_model(m, device, tag)
            yt, yp = predict(model, train_loader, device)
            vt, vp = predict(model, val_loader, device)
            tr, va = float((yt == yp).mean()), float((vt == vp).mean())
            u4.append({"model": m, "run": f"seed {seed}", "train_acc": tr, "val_acc": va,
                       "train_errors": int((yt != yp).sum()), "n_train": int(len(yt)), "U4": tr >= MIN_TRAIN_ACC})
            print(f"  U4 {PRETTY[m]:<12} seed {seed}: train {tr:.4%} ({int((yt != yp).sum())} wrong of {len(yt)}), "
                  f"val {va:.4%}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # One fixed batch: the first 16 healthy and first 16 diseased images of the training split.
    healthy = [i for i in train_indices if full_dataset.targets[i] == 0][:ONE_BATCH_SIZE // 2]
    diseased = [i for i in train_indices if full_dataset.targets[i] == 1][:ONE_BATCH_SIZE // 2]
    xb = torch.stack([full_dataset[i][0] for i in healthy + diseased]).to(device)
    yb = torch.tensor([0] * len(healthy) + [1] * len(diseased), device=device)

    u5 = []
    for m in MODELS:
        set_seed(42)
        model = MODEL_BUILDERS[m]().to(device)
        criterion, optimizer, _ = build_training_components(model, class_weights.to(device), CONFIGS["A"], 1e-4)
        model.eval()
        with torch.no_grad():
            first_loss = float(criterion(model(xb), yb))
            first_acc = float((model(xb).argmax(1) == yb).float().mean())
        reached, losses = None, []
        for step in range(1, ONE_BATCH_STEPS + 1):
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                out = model(xb)
                acc = float((out.argmax(1) == yb).float().mean())
                losses.append(float(criterion(out, yb)))
            if acc == 1.0 and reached is None:
                reached = step
            if reached is not None and step >= reached + 5:
                break
        u5.append({"model": m, "start_loss": first_loss, "start_acc": first_acc, "steps_to_100": reached,
                   "end_loss": losses[-1], "U5": reached is not None})
        print(f"  U5 {PRETTY[m]:<12}: start acc {first_acc:.0%}, loss {first_loss:.3f} -> "
              f"{'100% at step ' + str(reached) if reached else 'never 100% in %d steps' % ONE_BATCH_STEPS}, "
              f"loss {losses[-1]:.4f}")
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return u4, u5


def _mark(ok):
    return "pass" if ok else "FAIL"


def report(rows, u4=None, u5=None):
    final = [r for r in rows if r["group"] == "final"]
    control = [r for r in rows if r["group"] == "control"]
    lines = ["# Underfitting checks: MobileNetV2, ResNet18, VGG16", "",
             "Generated by `python -m src.module2_training.underfit_check"
             + (" --live`." if u4 is not None else "`."), "",
             "A model underfits when it cannot fit its own training data. Checks (thresholds fixed in the script):", "",
             f"- **U1** training accuracy at the kept epoch ≥ {MIN_TRAIN_ACC:.0%}",
             f"- **U2** training loss at the kept epoch ≤ {MAX_LOSS_RATIO:g} × the epoch-1 training loss",
             "- **U3** training ended by early stopping, not at the epoch cap while still improving"]
    if u4 is not None:
        lines += [f"- **U4** kept checkpoint re-scored in eval mode on the whole training split ≥ {MIN_TRAIN_ACC:.0%}",
                  f"- **U5** from ImageNet weights, the final recipe fits one fixed batch of {ONE_BATCH_SIZE} "
                  f"training images to 100% within {ONE_BATCH_STEPS} steps"]

    lines += ["", "## Summary", "", "| Model | U1 | U2 | U3 |" + (" U4 | U5 |" if u4 is not None else ""),
              "|---|---|---|---|" + ("---|---|" if u4 is not None else "")]
    all_ok = True
    for m in MODELS:
        rs = [r for r in final if r["model"] == m]
        cells = [f"{sum(r[k] for r in rs)}/{len(rs)}" for k in ("U1", "U2", "U3")]
        ok = all(r["U1"] and r["U2"] and r["U3"] for r in rs)
        if u4 is not None:
            a = [r for r in u4 if r["model"] == m]
            b = [r for r in u5 if r["model"] == m]
            cells += [f"{sum(r['U4'] for r in a)}/{len(a)}", "pass" if all(r["U5"] for r in b) else "FAIL"]
            ok = ok and all(r["U4"] for r in a) and all(r["U5"] for r in b)
        all_ok = all_ok and ok
        lines.append(f"| {PRETTY[m]} | " + " | ".join(cells) + " |")
    lines += ["", f"**Result: {'no sign of underfitting in any model' if all_ok else 'at least one check failed'}.**", ""]

    def table(rs, title):
        out = [f"## {title}", "",
               "| Model | Run | Epochs (kept) | Train acc | Val acc | Train loss ep 1 → kept | U1 | U2 | U3 |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            out.append(f"| {PRETTY[r['model']]} | {r['run']} | {r['epochs']} ({r['kept_epoch']}) of {r['max_epochs']} | "
                       f"{r['train_acc']:.2%} | {r['val_acc']:.2%} | {r['train_loss_1']:.3f} → {r['train_loss']:.4f} "
                       f"(×{r['loss_ratio']:.3f}) | {_mark(r['U1'])} | {_mark(r['U2'])} | {_mark(r['U3'])} |")
        return out + [""]

    lines += table(sorted(final, key=lambda r: (MODELS.index(r["model"]), r["run"])),
                   "Part 1: final runs (3 seeds + 15 CV folds)")
    if control:
        lines += table(control, "Control: rejected learning rates (expected to fail some checks; not counted)")
    if u4 is not None:
        lines += ["## Part 2: live checks", "",
                  "| Model | Run | Train acc (eval mode, 3,636 images) | Wrong | Val acc | U4 |", "|---|---|---|---|---|---|"]
        lines += [f"| {PRETTY[r['model']]} | {r['run']} | {r['train_acc']:.2%} | {r['train_errors']} | {r['val_acc']:.2%} "
                  f"| {_mark(r['U4'])} |" for r in u4]
        lines += ["", "| Model | Start acc | Start loss | Steps to 100% | Loss at end | U5 |", "|---|---|---|---|---|---|"]
        lines += [f"| {PRETTY[r['model']]} | {r['start_acc']:.0%} | {r['start_loss']:.3f} | {r['steps_to_100'] or '-'} | "
                  f"{r['end_loss']:.4f} | {_mark(r['U5'])} |" for r in u5]
        lines.append("")
    return "\n".join(lines), all_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="also run U4 and U5 (needs checkpoints; GPU recommended)")
    args = parser.parse_args()

    rows = collect_histories()
    for r in rows:
        if r["group"] == "final":
            print(f"  {PRETTY[r['model']]:<12} {r['run']:<10} train acc {r['train_acc']:.4f}  loss x{r['loss_ratio']:.3f}  "
                  f"epochs {r['epochs']} (kept {r['kept_epoch']}) of {r['max_epochs']}  "
                  f"U1 {_mark(r['U1'])}  U2 {_mark(r['U2'])}  U3 {_mark(r['U3'])}")
    u4 = u5 = None
    if args.live:
        u4, u5 = live_checks()
    md, ok = report(rows, u4, u5)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "underfit_check.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    with open(os.path.join(OUT_DIR, "underfit_check.json"), "w", encoding="utf-8") as f:
        json.dump({"history_checks": rows, "U4": u4, "U5": u5, "all_passed": ok}, f, indent=2)
    print(f"\n{'PASS' if ok else 'FAIL'}: report written to outputs/runs/corn-final/underfit_check.md")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
