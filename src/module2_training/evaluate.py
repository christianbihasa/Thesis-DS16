"""Module 2 evaluation, in stages that can run separately (and in parallel on several GPUs):

  --holdout    test-set metrics, Wilson CI, per-source / per-disease tables, per-image probabilities
               (for the error analysis), confusion matrices, gates G5/G6
  --latency    batch-size-1 latency for all models back to back, measured twice (2nd pass reversed)
  --cv         stratified k-fold CV, one result file per (model, fold); finished folds are skipped
  --aggregate  combines the pieces into performance_metrics.json for Module 3

With no stage flags it runs all four in that order (--skip-cv leaves out --cv). Holdout and latency
run before CV so latency is never measured on a GPU that has just spent hours training.

Outputs go to outputs/runs/<tag>/; checkpoints are read from saved_models/<checkpoint-tag>/.
"""

import argparse
import os
import platform
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from scipy.stats import pearsonr
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from statsmodels.stats.proportion import proportion_confint
from torch.utils.data import Subset

# Ensures the repo root is on sys.path so `src.*` absolute imports resolve
# regardless of the working directory this script is launched from.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module1_preprocessing.preprocessing import (
    EXPECTED_TEST_FINGERPRINT,
    SPLIT_SEED,
    compute_class_weights,
    full_dataset,
    make_loader,
    sha256_file,
    test_dataset,
    test_fingerprint,
    test_indices,
    train_augmented_dataset,
)
from src.module2_training import gates
from src.module2_training.run_utils import (
    MODELS_DIR, keep_awake, provenance, read_json, run_dir, set_seed, warn_if_dirty, write_json)
from src.module2_training.train_all import (
    CONFIGS,
    DEFAULT_SEED,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    MODEL_BUILDERS,
    NUM_CLASSES,
    TARGET_VAL_ACCURACY,
    LEARNING_RATE,
    build_training_components,
    recipe,
)
from src.module2_training.trainer import ModelTrainer

N_FOLDS = 5
CV_SEED = SPLIT_SEED    # Fold assignment and each fold's inner validation split (fixed, like the holdout split).
CV_VAL_FRACTION = 0.1   # Share of each CV training fold held out for early stopping / best-weight selection.
LATENCY_WARMUP = 50     # D8: the sweep's first ~28 timed samples after a 10-image warm-up were still slow.
LATENCY_RUNS = 100
CPU_THREADS = 4         # Plan D7: fixed thread count so CPU latency is reproducible (closer to a phone than all cores).


# ---------------------------------------------------------------------------
# Prediction and metrics
# ---------------------------------------------------------------------------

def predict(model, loader, device, with_probs=False):
    """Runs `model` over `loader`; returns (y_true, y_pred) as integer numpy arrays, plus the softmax
    probability of 'diseased' per image when `with_probs` (used by the error analysis)."""
    model.eval()
    y_true, y_pred, p_diseased = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device, non_blocking=True))
            y_pred.append(outputs.argmax(dim=1).cpu())
            p_diseased.append(torch.softmax(outputs.float(), dim=1)[:, 1].cpu())
            y_true.append(labels)
    result = (torch.cat(y_true).numpy(), torch.cat(y_pred).numpy())
    return (*result, torch.cat(p_diseased).numpy()) if with_probs else result


def compute_metrics(y_true, y_pred, num_classes=NUM_CLASSES):
    """Computes overall and macro-averaged classification metrics from predictions.

    Specificity is TN / (TN + FP) per class (one-vs-rest), then macro-averaged.
    `macro_accuracy` is the mean of the one-vs-rest accuracies; `accuracy` is the
    standard overall accuracy (correct / total).
    """
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn

    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
    ovr_accuracy = (tp + tn) / total

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    return {
        "accuracy": float(tp.sum() / total),
        "macro_accuracy": float(ovr_accuracy.mean()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "specificity": float(specificity.mean()),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "specificity": specificity.tolist(),
        },
        "confusion_matrix": cm.tolist(),
    }


def wilson_ci(correct, total, alpha=0.05):
    low, high = proportion_confint(correct, total, alpha=alpha, method="wilson")
    return {"low": float(low), "high": float(high), "confidence": 1 - alpha, "method": "wilson"}


def subgroup_breakdown(y_true, y_pred, groups):
    """Accuracy and per-class recall for each subgroup (source dataset, or source label), always with
    counts: some cells are small (e.g. TARI healthy leaves), so a rate must never be read without n.
    Each accuracy also carries its 95% Wilson interval."""
    rows = {}
    for group in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == group]
        t, p = y_true[idx], y_pred[idx]
        correct = int((t == p).sum())
        row = {"n": len(idx), "n_healthy": int((t == 0).sum()), "n_diseased": int((t == 1).sum()),
               "correct": correct, "errors": len(idx) - correct, "accuracy": correct / len(idx),
               "accuracy_wilson_ci": wilson_ci(correct, len(idx))}
        for cls, key in ((0, "healthy_recall"), (1, "diseased_recall")):
            mask = t == cls
            row[key] = float((p[mask] == cls).mean()) if mask.any() else None
        rows[group] = row
    return rows


def per_subgroup(y_true, y_pred, indices):
    """Results per source dataset and per source label (the corn-only replacement of the per-crop table)."""
    sources = [full_dataset.sources[i] for i in indices]
    labels = [f"{full_dataset.sources[i]} | {full_dataset.disease_statuses[i]}" for i in indices]
    return {"by_source": subgroup_breakdown(y_true, y_pred, sources),
            "by_label": subgroup_breakdown(y_true, y_pred, labels)}


def normalize_confusion_matrix(cm):
    """Row-normalizes a confusion matrix so each true-class row sums to 1 (empty rows stay 0)."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)


def save_confusion_matrix_plot(cm, class_names, model_name, out_dir):
    """Saves a row-normalized confusion matrix heatmap as <model_name>_confusion_matrix.png."""
    os.makedirs(out_dir, exist_ok=True)
    normalized = normalize_confusion_matrix(cm)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Proportion of true class"},
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{model_name} - Normalized Confusion Matrix")
    fig.tight_layout()

    path = os.path.join(out_dir, f"{model_name}_confusion_matrix.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Model loading and latency
# ---------------------------------------------------------------------------

def load_saved_model(name, device, checkpoint_tag):
    """Rebuilds the architecture (no pretrained download) and loads <name>_best.pth into it."""
    path = os.path.join(MODELS_DIR, checkpoint_tag, f"{name}_best.pth")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing checkpoint '{path}'. Run train_all.py --tag {checkpoint_tag} first.")

    model = MODEL_BUILDERS[name](pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval(), path


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure_latency(model, samples, device, warmup):
    """Batch-size-1 inference time (ms) for each sample image."""
    latencies_ms = []
    with torch.inference_mode():
        # Warm-up runs absorb cuDNN autotuning / lazy CUDA initialization costs.
        for _ in range(warmup):
            model(samples[0])
        _sync(device)

        for image in samples:
            _sync(device)  # Ensures earlier queued GPU work is not billed to this image.
            start = time.perf_counter()
            model(image)
            _sync(device)  # Kernel launches are asynchronous; wait for completion before stopping the clock.
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
    return latencies_ms


def latency_stats(samples):
    q1, median, q3 = np.percentile(samples, [25, 50, 75])
    return {
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0,
        "median": float(median),
        "iqr": float(q3 - q1),
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def stage_holdout(tag, checkpoint_tag, model_names, device, prov):
    """Test-set evaluation (the first and only time a final configuration touches the test set)."""
    loader = make_loader(test_dataset, shuffle=False)
    out_dir = run_dir(tag, "holdout")

    for name in model_names:
        print(f"\n{'=' * 60}\nHoldout: {name}\n{'=' * 60}")
        model, checkpoint_path = load_saved_model(name, device, checkpoint_tag)
        y_true, y_pred, p_diseased = predict(model, loader, device, with_probs=True)
        metrics = compute_metrics(y_true, y_pred)
        correct = int((y_true == y_pred).sum())

        entry = {
            "model": name,
            "checkpoint": {"tag": checkpoint_tag, "path": checkpoint_path, "sha256": sha256_file(checkpoint_path)},
            "test_metrics": {k: v for k, v in metrics.items() if k not in ("per_class", "confusion_matrix")},
            "per_class": metrics["per_class"],
            "confusion_matrix": metrics["confusion_matrix"],
            "confusion_matrix_normalized": normalize_confusion_matrix(metrics["confusion_matrix"]).tolist(),
            "confusion_matrix_plot": save_confusion_matrix_plot(
                metrics["confusion_matrix"], full_dataset.classes, name, run_dir(tag, "confusion_matrices")),
            "accuracy_wilson_ci": wilson_ci(correct, len(y_true)),
            "per_subgroup": per_subgroup(y_true, y_pred, test_indices),
            "gates": gates.holdout_gates(y_true.tolist(), y_pred.tolist(), test_fingerprint,
                                         EXPECTED_TEST_FINGERPRINT),
            "predictions": {"y_true": y_true.tolist(), "y_pred": y_pred.tolist()},
            # One row per test image, in test-set order, for the error analysis.
            "test_items": [
                {"index": int(i), "file_path": full_dataset.file_paths[i], "source": full_dataset.sources[i],
                 "disease_status": full_dataset.disease_statuses[i], "y_true": int(t), "y_pred": int(p),
                 "p_diseased": float(q)}
                for i, t, p, q in zip(test_indices, y_true, y_pred, p_diseased)],
            "provenance": prov,
        }
        write_json(os.path.join(out_dir, f"{name}.json"), entry)

        ci = entry["accuracy_wilson_ci"]
        print(f"Test  Acc: {metrics['accuracy']:.4f} [95% CI {ci['low']:.4f}, {ci['high']:.4f}] | "
              f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | "
              f"F1: {metrics['f1']:.4f} | Spec: {metrics['specificity']:.4f}")
        for kind in ("by_source", "by_label"):
            for group, row in entry["per_subgroup"][kind].items():
                hr = "n/a" if row["healthy_recall"] is None else f"{row['healthy_recall']:.3f}"
                dr = "n/a" if row["diseased_recall"] is None else f"{row['diseased_recall']:.3f}"
                print(f"  {group[:58]:<58} n={row['n']:>4} ({row['n_healthy']} H / {row['n_diseased']} D) "
                      f"acc={row['accuracy']:.4f} healthy recall={hr} diseased recall={dr}")
        gates.print_gates(name, entry["gates"])

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def stage_latency(tag, checkpoint_tag, model_names, device, warmup, runs, prov):
    """Latency for all models back to back, then again in reverse order (plan §6.3): if a model's
    mean moves by more than one std between the passes, the measurement is unstable (scenario S16)."""
    n_images = min(runs, len(test_dataset))
    samples = [test_dataset[i][0].unsqueeze(0).to(device) for i in range(n_images)]
    passes = {name: {} for name in model_names}

    for pass_name, order in (("pass1", model_names), ("pass2_reversed", list(reversed(model_names)))):
        for name in order:
            model, checkpoint_path = load_saved_model(name, device, checkpoint_tag)
            passes[name][pass_name] = measure_latency(model, samples, device, warmup)
            passes[name]["checkpoint_path"] = checkpoint_path
            passes[name]["params"] = int(sum(p.numel() for p in model.parameters()))
            print(f"Latency {pass_name:<15} {name:<12} {np.mean(passes[name][pass_name]):.3f} ms/image")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out_dir = run_dir(tag, "latency")
    for name in model_names:
        p1, p2 = latency_stats(passes[name]["pass1"]), latency_stats(passes[name]["pass2_reversed"])
        agree = abs(p1["mean"] - p2["mean"]) <= p1["std"]
        write_json(os.path.join(out_dir, f"{name}.json"), {
            "model": name,
            "params": passes[name]["params"],
            "size_mb": os.path.getsize(passes[name]["checkpoint_path"]) / (1024 ** 2),
            "settings": {"batch_size": 1, "warmup": warmup, "runs": n_images,
                         "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
            "pass1": {**p1, "samples": passes[name]["pass1"]},
            "pass2_reversed": {**p2, "samples": passes[name]["pass2_reversed"]},
            "passes_agree": agree,
            "provenance": prov,
        })
        if not agree:
            print(f"WARNING: {name} latency differs between passes by more than 1 std "
                  f"({p1['mean']:.3f} vs {p2['mean']:.3f} ms) -- see scenario S16.")


def count_flops(model, sample):
    """Floating-point operations for one image (a multiply-add counts as 2, so MACs = FLOPs / 2)."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter, torch.inference_mode():
        model(sample)
    return int(counter.get_total_flops())


def stage_cpu_profile(tag, checkpoint_tag, model_names, warmup, runs, threads, prov):
    """Supplementary computational profile (plan D7): FLOPs per image and batch-size-1 CPU latency
    with a fixed thread count, measured like the GPU stage -- all models back to back, then again in
    reverse order (scenario S16 check)."""
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    n_images = min(runs, len(test_dataset))
    samples = [test_dataset[i][0].unsqueeze(0) for i in range(n_images)]
    passes = {name: {} for name in model_names}

    for pass_name, order in (("pass1", model_names), ("pass2_reversed", list(reversed(model_names)))):
        for name in order:
            model, checkpoint_path = load_saved_model(name, device, checkpoint_tag)
            if "flops" not in passes[name]:
                passes[name]["flops"] = count_flops(model, samples[0])
            passes[name][pass_name] = measure_latency(model, samples, device, warmup)
            print(f"CPU latency {pass_name:<15} {name:<12} {np.mean(passes[name][pass_name]):.3f} ms/image")
            del model

    out_dir = run_dir(tag, "cpu_profile")
    for name in model_names:
        p1, p2 = latency_stats(passes[name]["pass1"]), latency_stats(passes[name]["pass2_reversed"])
        agree = abs(p1["mean"] - p2["mean"]) <= p1["std"]
        write_json(os.path.join(out_dir, f"{name}.json"), {
            "model": name,
            "flops": passes[name]["flops"],
            "macs": passes[name]["flops"] // 2,
            "settings": {"batch_size": 1, "warmup": warmup, "runs": n_images, "device": "cpu",
                         "threads": threads, "cpu": platform.processor()},
            "pass1": {**p1, "samples": passes[name]["pass1"]},
            "pass2_reversed": {**p2, "samples": passes[name]["pass2_reversed"]},
            "passes_agree": agree,
            "provenance": prov,
        })
        print(f"{name}: {passes[name]['flops'] / 1e9:.3f} GFLOPs per image")
        if not agree:
            print(f"WARNING: {name} CPU latency differs between passes by more than 1 std "
                  f"({p1['mean']:.3f} vs {p2['mean']:.3f} ms) -- see scenario S16.")


def cv_splits(n_folds):
    targets = np.array(full_dataset.targets)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_SEED)
    return targets, list(skf.split(np.arange(len(targets)), targets))


def stage_cv(tag, config_name, seed, model_names, n_folds, fold_ids, cv_epochs, device, prov, lr=LEARNING_RATE):
    """Stratified k-fold CV, retraining each model from pretrained weights per fold with the same
    recipe as train_all.py. Each fold's training portion is split again (stratified) into
    train/validation, so early stopping never sees the held-out fold. Augmentation (config C)
    applies to the fold's training images only."""
    cfg = CONFIGS[config_name]
    targets, splits = cv_splits(n_folds)
    out_dir = run_dir(tag, "cv_folds")
    fold_recipe = {**recipe(config_name, cv_epochs, lr), "seed": seed, "n_folds": n_folds,
                   "cv_seed": CV_SEED, "cv_val_fraction": CV_VAL_FRACTION}

    for name in model_names:
        for fold in fold_ids:
            path = os.path.join(out_dir, f"{name}_fold{fold}.json")
            if os.path.isfile(path):
                if read_json(path).get("recipe") == fold_recipe:
                    print(f"{name} fold {fold}/{n_folds}: already done, skipping")
                    continue
                raise SystemExit(f"{path} exists with a different recipe; use a new --tag instead of mixing.")

            print(f"\n--- {name}: CV fold {fold}/{n_folds} ({config_name}, seed {seed + fold}) ---")
            train_val_idx, held_out_idx = splits[fold - 1]
            train_idx, val_idx = train_test_split(
                train_val_idx, test_size=CV_VAL_FRACTION, stratify=targets[train_val_idx], random_state=CV_SEED)

            source = train_augmented_dataset if cfg["augment"] else full_dataset
            train_loader = make_loader(Subset(source, train_idx.tolist()), shuffle=True)
            val_loader = make_loader(Subset(full_dataset, val_idx.tolist()), shuffle=False)
            held_out_loader = make_loader(Subset(full_dataset, held_out_idx.tolist()), shuffle=False)

            set_seed(seed + fold)
            model = MODEL_BUILDERS[name](pretrained=True)
            # Class weights from this fold's own training split, same approach as train_all.py.
            fold_weights = compute_class_weights(targets[train_idx].tolist()).to(device)
            criterion, optimizer, scheduler = build_training_components(model, fold_weights, cfg, lr)

            # Fold checkpoints are throwaway, so they go to a temp dir and never touch saved_models/.
            with tempfile.TemporaryDirectory() as tmp_dir:
                trainer = ModelTrainer(
                    model=model, train_loader=train_loader, val_loader=val_loader, criterion=criterion,
                    optimizer=optimizer, scheduler=scheduler, epochs=cv_epochs,
                    patience=EARLY_STOPPING_PATIENCE, save_dir=tmp_dir, model_name=f"{name}_fold{fold}",
                    target_val_accuracy=TARGET_VAL_ACCURACY,
                )
                history = trainer.train()

            y_true, y_pred = predict(trainer.model, held_out_loader, device)
            metrics = compute_metrics(y_true, y_pred)
            history["gates"] = gates.training_gates(history, targets[val_idx].tolist(), cv_epochs)
            write_json(path, {
                "model": name, "fold": fold, "recipe": fold_recipe,
                "accuracy": metrics["accuracy"], "f1": metrics["f1"], "metrics": metrics,
                "n_train": len(train_idx), "n_val": len(val_idx), "n_held_out": len(held_out_idx),
                "history": history, "provenance": prov,
            })
            print(f"{name} fold {fold} held-out accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")
            gates.print_gates(f"{name} fold {fold}", history["gates"])

            del trainer, model, optimizer, scheduler
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Aggregation (performance_metrics.json, same schema Module 3 has always read)
# ---------------------------------------------------------------------------

def complexity_correlations(models):
    """Pearson r between complexity (params, size) and performance (latency, test accuracy).

    Computed across the evaluated models, so n equals the number of models. With
    only three models the p-values are not meaningful; treat r as descriptive.
    """
    names = list(models)
    series = {
        "params": [models[n]["profile"]["params"] for n in names],
        "size_mb": [models[n]["profile"]["size_mb"] for n in names],
        "latency_ms": [models[n]["profile"]["latency_ms_mean"] for n in names],
        "accuracy": [models[n]["test_metrics"]["accuracy"] for n in names],
    }

    result = {"models": names, "n": len(names), "pairs": {}}
    for x_key in ("params", "size_mb"):
        for y_key in ("latency_ms", "accuracy"):
            x, y = np.array(series[x_key], dtype=float), np.array(series[y_key], dtype=float)
            if len(names) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
                r, p = float("nan"), float("nan")  # Undefined for <3 points or a constant series.
            else:
                r, p = pearsonr(x, y)
            result["pairs"][f"{x_key}_vs_{y_key}"] = {"r": float(r), "p_value": float(p)}
    return result


def build_module3_arrays(models):
    """Groups raw per-observation arrays by metric, then model, for direct use in Module 3 tests."""
    arrays = {"latency_ms": {}, "cv_accuracy": {}, "cv_f1": {}, "y_true": {}, "y_pred": {}}
    for name, entry in models.items():
        arrays["latency_ms"][name] = entry["profile"]["latency_ms_samples"]
        if "cpu_latency_ms_samples" in entry["profile"]:
            arrays.setdefault("cpu_latency_ms", {})[name] = entry["profile"]["cpu_latency_ms_samples"]
        arrays["y_true"][name] = entry["predictions"]["y_true"]
        arrays["y_pred"][name] = entry["predictions"]["y_pred"]
        if entry["cross_validation"] is not None:
            arrays["cv_accuracy"][name] = entry["cross_validation"]["fold_accuracy"]
            arrays["cv_f1"][name] = entry["cross_validation"]["fold_f1"]
    return arrays


def collect_cv(tag, name, n_folds):
    folds = []
    for fold in range(1, n_folds + 1):
        path = os.path.join(REPO_ROOT, "outputs", "runs", tag, "cv_folds", f"{name}_fold{fold}.json")
        if not os.path.isfile(path):
            return None, fold
        folds.append(read_json(path))
    acc = [f["accuracy"] for f in folds]
    f1 = [f["f1"] for f in folds]
    return {
        "fold_accuracy": acc,
        "fold_f1": f1,
        "accuracy_mean": float(np.mean(acc)),
        "accuracy_std": float(np.std(acc, ddof=1)),
        "f1_mean": float(np.mean(f1)),
        "f1_std": float(np.std(f1, ddof=1)),
        "recipe": folds[0]["recipe"],
        "fold_gates_failed": {f["fold"]: gates.failed_blocking(f["history"]["gates"]) for f in folds
                              if gates.failed_blocking(f["history"]["gates"])},
    }, None


def latency_from_repeats(name, repeat_tags):
    """Scenario S16 (plan §9): when a measurement is unstable, it is re-measured several times and the
    median of the repeats is reported. Each repeat's value per image is the mean of its two passes
    (both model orders); the per-image series is the median of that across repeats, so Module 3 still
    pairs models by image. The headline latency is the median of the repeats' means."""
    repeats = [read_json(os.path.join(REPO_ROOT, "outputs", "runs", t, "latency", f"{name}.json"))
               for t in repeat_tags]
    per_repeat = [(np.array(r["pass1"]["samples"]) + np.array(r["pass2_reversed"]["samples"])) / 2
                  for r in repeats]
    per_image = np.median(np.stack(per_repeat), axis=0)
    return {
        "per_image": per_image.tolist(),
        "repeat_means": [float(x.mean()) for x in per_repeat],
        "median_of_repeat_means": float(np.median([x.mean() for x in per_repeat])),
        "all_repeats_agree": all(r["passes_agree"] for r in repeats),
        "settings": {**repeats[0]["settings"], "repeat_tags": list(repeat_tags)},
    }


def collect_seed_replicates(tag, name, seed_tags):
    """Holdout accuracy/F1 of the same config trained with other seeds (reported as mean +/- std)."""
    tags = [tag, *seed_tags]
    metrics = [read_json(os.path.join(REPO_ROOT, "outputs", "runs", t, "holdout", f"{name}.json"))["test_metrics"]
               for t in tags]
    acc, f1 = [m["accuracy"] for m in metrics], [m["f1"] for m in metrics]
    return {"tags": tags, "accuracy": acc, "f1": f1,
            "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc, ddof=1)),
            "f1_mean": float(np.mean(f1)), "f1_std": float(np.std(f1, ddof=1))}


def stage_aggregate(tag, model_names, n_folds, device, latency_repeat_tags=None, seed_tags=None):
    base = os.path.join(REPO_ROOT, "outputs", "runs", tag)
    models, missing_cv, prov = {}, [], None
    for name in model_names:
        holdout_path = os.path.join(base, "holdout", f"{name}.json")
        latency_path = os.path.join(base, "latency", f"{name}.json")
        for p in (holdout_path, latency_path):
            if not os.path.isfile(p):
                raise SystemExit(f"Cannot aggregate: missing {p}. Run --holdout and --latency first.")
        holdout, latency = read_json(holdout_path), read_json(latency_path)
        prov = prov or holdout["provenance"]
        cv, missing_fold = collect_cv(tag, name, n_folds)
        if cv is None:
            missing_cv.append(f"{name} fold {missing_fold}")

        profile = {
            "params": latency["params"],
            "size_mb": latency["size_mb"],
            "latency_ms_mean": latency["pass1"]["mean"],
            "latency_ms_std": latency["pass1"]["std"],
            "latency_ms_median": latency["pass1"]["median"],
            "latency_ms_iqr": latency["pass1"]["iqr"],
            "latency_ms_samples": latency["pass1"]["samples"],
            "latency_ms_repeat_reversed": latency["pass2_reversed"],
            "latency_passes_agree": latency["passes_agree"],
            "latency_settings": latency["settings"],
            "latency_source": "single measurement (pass 1)",
        }
        if latency_repeat_tags:
            rep = latency_from_repeats(name, latency_repeat_tags)
            profile.update({
                **{f"latency_ms_{k}": v for k, v in latency_stats(rep["per_image"]).items()},
                "latency_ms_mean": rep["median_of_repeat_means"],
                "latency_ms_samples": rep["per_image"],
                "latency_ms_repeat_means": rep["repeat_means"],
                "latency_passes_agree": rep["all_repeats_agree"],
                "latency_settings": rep["settings"],
                "latency_source": (f"median of {len(latency_repeat_tags)} repeats (scenario S16); per-image "
                                   "samples are the per-image median across repeats of the two-pass mean"),
                "latency_superseded_measurement": {
                    "pass1": {k: v for k, v in latency["pass1"].items() if k != "samples"},
                    "pass2_reversed": {k: v for k, v in latency["pass2_reversed"].items() if k != "samples"},
                    "passes_agree": latency["passes_agree"],
                },
            })

        cpu_path = os.path.join(base, "cpu_profile", f"{name}.json")
        if os.path.isfile(cpu_path):
            cpu = read_json(cpu_path)
            profile.update({
                "flops": cpu["flops"],
                "macs": cpu["macs"],
                **{f"cpu_latency_ms_{k}": v for k, v in latency_stats(cpu["pass1"]["samples"]).items()},
                "cpu_latency_ms_samples": cpu["pass1"]["samples"],
                "cpu_latency_ms_repeat_reversed": {k: v for k, v in cpu["pass2_reversed"].items() if k != "samples"},
                "cpu_latency_passes_agree": cpu["passes_agree"],
                "cpu_latency_settings": cpu["settings"],
            })

        models[name] = {
            "test_metrics": holdout["test_metrics"],
            "per_class": holdout["per_class"],
            "confusion_matrix": holdout["confusion_matrix"],
            "confusion_matrix_normalized": holdout["confusion_matrix_normalized"],
            "confusion_matrix_plot": holdout["confusion_matrix_plot"],
            "accuracy_wilson_ci": holdout["accuracy_wilson_ci"],
            "per_subgroup": holdout["per_subgroup"],
            "test_items": holdout["test_items"],
            "gates": holdout["gates"],
            "checkpoint": holdout["checkpoint"],
            "profile": profile,
            "cross_validation": cv,
            "seed_replicates": collect_seed_replicates(tag, name, seed_tags) if seed_tags else None,
            "predictions": holdout["predictions"],
        }

    if missing_cv:
        print(f"Note: cross-validation incomplete ({', '.join(missing_cv)}); cv_* arrays left out.")

    any_cv = next((m["cross_validation"] for m in models.values() if m["cross_validation"]), None)
    latency_settings = next(iter(models.values()))["profile"]["latency_settings"]
    payload = {
        "config": {
            "device": str(device),
            "class_names": list(full_dataset.classes),
            "seed": SPLIT_SEED,
            "test_fingerprint": test_fingerprint,
            "cv_folds": n_folds if any_cv else None,
            "cv_recipe": any_cv["recipe"] if any_cv else None,
            "cv_val_fraction": CV_VAL_FRACTION if any_cv else None,
            "std_ddof": 1,
            "latency": latency_settings,
            "metric_definitions": {
                "accuracy": "overall correct / total",
                "macro_accuracy": "mean of one-vs-rest accuracies across classes",
                "precision_recall_f1_specificity": "macro-averaged across classes",
                "accuracy_wilson_ci": "95% Wilson score interval for holdout accuracy",
            },
            "provenance": prov,
        },
        "models": models,
        "correlations": complexity_correlations(models),
        "arrays": build_module3_arrays(models),
    }
    path = write_json(os.path.join(base, "performance_metrics.json"), payload)
    print(f"\nMetrics saved to: {path}")
    return payload


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(tag, checkpoint_tag=None, config_name="A", seed=DEFAULT_SEED, model_names=None, stages=None,
         n_folds=N_FOLDS, fold_ids=None, cv_epochs=EPOCHS, latency_warmup=LATENCY_WARMUP,
         latency_runs=LATENCY_RUNS, latency_repeat_tags=None, seed_tags=None, cpu_threads=CPU_THREADS,
         lr=LEARNING_RATE):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_tag = checkpoint_tag or tag
    model_names = model_names or list(MODEL_BUILDERS)
    stages = stages or ["holdout", "latency", "cv", "aggregate"]
    fold_ids = fold_ids or list(range(1, n_folds + 1))
    print(f"Evaluating run '{tag}' on {device} | stages: {', '.join(stages)} | models: {', '.join(model_names)}")

    keep_awake()
    prov = provenance()
    warn_if_dirty(prov)

    if "holdout" in stages:
        stage_holdout(tag, checkpoint_tag, model_names, device, prov)
    if "latency" in stages:
        stage_latency(tag, checkpoint_tag, model_names, device, latency_warmup, latency_runs, prov)
    if "cpu_profile" in stages:
        stage_cpu_profile(tag, checkpoint_tag, model_names, latency_warmup, latency_runs, cpu_threads, prov)
    if "cv" in stages:
        stage_cv(tag, config_name, seed, model_names, n_folds, fold_ids, cv_epochs, device, prov, lr)
    if "aggregate" in stages:
        stage_aggregate(tag, list(MODEL_BUILDERS), n_folds, device, latency_repeat_tags, seed_tags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved models: holdout, latency, k-fold CV, aggregate.")
    parser.add_argument("--tag", required=True, help="Run name; outputs go to outputs/runs/<tag>/.")
    parser.add_argument("--checkpoint-tag", help="Read checkpoints from saved_models/<checkpoint-tag>/ (default: --tag).")
    parser.add_argument("--config", choices=sorted(CONFIGS), default="A", help="Training recipe for CV folds.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Training seed for CV (fold k uses seed + k).")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate for CV folds (default 1e-4).")
    parser.add_argument("--models", help="Comma-separated subset (default: all three).")
    parser.add_argument("--holdout", action="store_true", help="Run the holdout test-set stage.")
    parser.add_argument("--latency", action="store_true", help="Run the latency stage.")
    parser.add_argument("--cv", action="store_true", help="Run the cross-validation stage.")
    parser.add_argument("--aggregate", action="store_true", help="Combine stage outputs into performance_metrics.json.")
    parser.add_argument("--cpu-profile", action="store_true",
                        help="Supplementary stage: FLOPs per image and batch-size-1 CPU latency (not run by default).")
    parser.add_argument("--cpu-threads", type=int, default=CPU_THREADS, help="Threads for --cpu-profile (default 4).")
    parser.add_argument("--skip-cv", action="store_true", help="With no stage flags: run everything except CV.")
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of CV folds (default: 5).")
    parser.add_argument("--fold-ids", help="Comma-separated subset of folds to run, e.g. 1,2 (1-based).")
    parser.add_argument("--cv-epochs", type=int, default=EPOCHS, help="Max epochs per CV fold (early stopping still applies).")
    parser.add_argument("--latency-warmup", type=int, default=LATENCY_WARMUP)
    parser.add_argument("--latency-runs", type=int, default=LATENCY_RUNS)
    parser.add_argument("--latency-repeat-tags",
                        help="Aggregate only: comma-separated tags of latency re-measurements (scenario S16); "
                             "latency is then the median of these repeats.")
    parser.add_argument("--seed-tags", help="Aggregate only: comma-separated tags of extra-seed holdout runs, "
                                            "reported as mean +/- std alongside --tag.")
    args = parser.parse_args()

    chosen = [s for s in ("holdout", "latency", "cpu_profile", "cv", "aggregate") if getattr(args, s)]
    if not chosen:
        chosen = ["holdout", "latency", "aggregate"] if args.skip_cv else ["holdout", "latency", "cv", "aggregate"]
    selected = args.models.split(",") if args.models else None
    if selected and any(m not in MODEL_BUILDERS for m in selected):
        parser.error(f"--models must be from {list(MODEL_BUILDERS)}")
    folds = [int(f) for f in args.fold_ids.split(",")] if args.fold_ids else None
    if folds and any(not 1 <= f <= args.folds for f in folds):
        parser.error(f"--fold-ids must be between 1 and {args.folds}")

    main(tag=args.tag, checkpoint_tag=args.checkpoint_tag, config_name=args.config, seed=args.seed,
         model_names=selected, stages=chosen, n_folds=args.folds, fold_ids=folds, cv_epochs=args.cv_epochs,
         latency_warmup=args.latency_warmup, latency_runs=args.latency_runs,
         latency_repeat_tags=args.latency_repeat_tags.split(",") if args.latency_repeat_tags else None,
         seed_tags=args.seed_tags.split(",") if args.seed_tags else None,
         cpu_threads=args.cpu_threads, lr=args.lr)
