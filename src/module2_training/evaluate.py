import argparse
import json
import math
import os
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")  # Headless backend: plots are written to disk, never shown.
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Subset

# Ensures the repo root is on sys.path so `src.*` absolute imports resolve
# regardless of the working directory this script is launched from.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module1_preprocessing.preprocessing import compute_class_weights, full_dataset, test_loader
from src.module2_training.train_all import (
    EPOCHS,
    LEARNING_RATE,
    MODEL_BUILDERS,
    NUM_CLASSES,
    SAVE_DIR,
    TARGET_VAL_ACCURACY,
)
from src.module2_training.trainer import ModelTrainer

# Anchored to the repo root (like dataset_path in preprocessing.py) so output
# locations don't depend on the working directory the script is launched from.
CONFUSION_DIR = os.path.join(REPO_ROOT, "outputs", "confusion_matrices")
METRICS_PATH = os.path.join(REPO_ROOT, "outputs", "logs", "performance_metrics.json")

SEED = 42
N_FOLDS = 5
CV_VAL_FRACTION = 0.1   # Share of each CV training fold held out for early stopping / best-weight selection.
CV_BATCH_SIZE = 32
LATENCY_WARMUP = 10
LATENCY_RUNS = 100


# ---------------------------------------------------------------------------
# Prediction and metrics
# ---------------------------------------------------------------------------

def predict(model, loader, device):
    """Runs `model` over `loader`; returns (y_true, y_pred) as integer numpy arrays."""
    model.eval()
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device, non_blocking=True))
            y_pred.append(outputs.argmax(dim=1).cpu())
            y_true.append(labels)
    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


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


def normalize_confusion_matrix(cm):
    """Row-normalizes a confusion matrix so each true-class row sums to 1 (empty rows stay 0)."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)


def save_confusion_matrix_plot(cm, class_names, model_name, out_dir=CONFUSION_DIR):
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
# Model loading and profiling
# ---------------------------------------------------------------------------

def load_saved_model(name, device, save_dir=SAVE_DIR):
    """Rebuilds the architecture (no pretrained download) and loads <name>_best.pth into it."""
    path = os.path.join(save_dir, f"{name}_best.pth")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing checkpoint '{path}'. Run train_all.py first.")

    model = MODEL_BUILDERS[name](pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval(), path


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def profile_model(model, checkpoint_path, dataset, device):
    """Profiles parameter count, checkpoint size on disk (MB) and batch-size-1 inference latency."""
    params = sum(p.numel() for p in model.parameters())
    size_mb = os.path.getsize(checkpoint_path) / (1024 ** 2)

    model.eval()
    n_images = min(LATENCY_RUNS, len(dataset))
    samples = [dataset[i][0].unsqueeze(0).to(device) for i in range(n_images)]

    latencies_ms = []
    with torch.inference_mode():
        # Warm-up runs absorb cuDNN autotuning / lazy CUDA initialization costs.
        for _ in range(LATENCY_WARMUP):
            model(samples[0])
        _sync(device)

        for image in samples:
            _sync(device)  # Ensures earlier queued GPU work is not billed to this image.
            start = time.perf_counter()
            model(image)
            _sync(device)  # Kernel launches are asynchronous; wait for completion before stopping the clock.
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    return {
        "params": int(params),
        "size_mb": float(size_mb),
        "latency_ms_mean": float(np.mean(latencies_ms)),
        "latency_ms_std": float(np.std(latencies_ms, ddof=1)) if len(latencies_ms) > 1 else 0.0,
        "latency_ms_samples": latencies_ms,
    }


# ---------------------------------------------------------------------------
# 5-fold cross-validation
# ---------------------------------------------------------------------------

def cross_validate(name, device, n_folds=N_FOLDS, epochs=EPOCHS):
    """Stratified k-fold CV on `full_dataset`, retraining `name` from pretrained weights per fold.

    Each fold's training portion is split again (stratified) into train/validation
    so early stopping and best-weight selection never touch the held-out fold.
    """
    targets = np.array(full_dataset.targets)
    indices = np.arange(len(targets))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    fold_accuracy, fold_f1 = [], []

    for fold, (train_val_idx, held_out_idx) in enumerate(skf.split(indices, targets), start=1):
        print(f"\n--- {name}: CV fold {fold}/{n_folds} ---")
        torch.manual_seed(SEED + fold)

        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=CV_VAL_FRACTION,
            stratify=targets[train_val_idx],
            random_state=SEED,
        )

        train_loader = DataLoader(Subset(full_dataset, train_idx.tolist()), batch_size=CV_BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(Subset(full_dataset, val_idx.tolist()), batch_size=CV_BATCH_SIZE, shuffle=False)
        held_out_loader = DataLoader(Subset(full_dataset, held_out_idx.tolist()), batch_size=CV_BATCH_SIZE, shuffle=False)

        model = MODEL_BUILDERS[name](pretrained=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        # Class weights computed from this fold's own training split (not the
        # full dataset), same imbalance-correction approach as train_all.py.
        fold_weights = compute_class_weights(targets[train_idx].tolist()).to(device)

        # Fold checkpoints are throwaway, so they go to a temp dir and never overwrite saved_models/.
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = ModelTrainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=nn.CrossEntropyLoss(weight=fold_weights),
                optimizer=optimizer,
                epochs=epochs,
                save_dir=tmp_dir,
                model_name=f"{name}_fold{fold}",
                target_val_accuracy=TARGET_VAL_ACCURACY,
            )
            trainer.train()

        y_true, y_pred = predict(trainer.model, held_out_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        fold_accuracy.append(metrics["accuracy"])
        fold_f1.append(metrics["f1"])
        print(f"{name} fold {fold} held-out accuracy: {metrics['accuracy']:.4f}")

        del trainer, model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "fold_accuracy": fold_accuracy,
        "fold_f1": fold_f1,
        "accuracy_mean": float(np.mean(fold_accuracy)),
        "accuracy_std": float(np.std(fold_accuracy, ddof=1)),
    }


# ---------------------------------------------------------------------------
# Complexity vs. performance correlation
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


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _json_safe(obj):
    """Recursively converts numpy types and NaN/inf to JSON-valid Python values (NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def build_module3_arrays(models):
    """Groups raw per-observation arrays by metric, then model, for direct use in Module 3 tests."""
    arrays = {"latency_ms": {}, "cv_accuracy": {}, "cv_f1": {}, "y_true": {}, "y_pred": {}}
    for name, entry in models.items():
        arrays["latency_ms"][name] = entry["profile"]["latency_ms_samples"]
        arrays["y_true"][name] = entry["predictions"]["y_true"]
        arrays["y_pred"][name] = entry["predictions"]["y_pred"]
        if entry["cross_validation"] is not None:
            arrays["cv_accuracy"][name] = entry["cross_validation"]["fold_accuracy"]
            arrays["cv_f1"][name] = entry["cross_validation"]["fold_f1"]
    return arrays


def save_metrics_json(payload, path=METRICS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2)
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(run_cv=True, n_folds=N_FOLDS, cv_epochs=EPOCHS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = list(full_dataset.classes)
    print(f"Evaluating on device: {device} | classes: {class_names}")

    models = {}
    for name in MODEL_BUILDERS:
        print(f"\n{'=' * 60}\nEvaluating {name}\n{'=' * 60}")

        model, checkpoint_path = load_saved_model(name, device)

        # Holdout test-set metrics (the 10% split from Module 1).
        y_true, y_pred = predict(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        metrics["confusion_matrix_normalized"] = normalize_confusion_matrix(metrics["confusion_matrix"]).tolist()
        plot_path = save_confusion_matrix_plot(metrics["confusion_matrix"], class_names, name)

        profile = profile_model(model, checkpoint_path, test_loader.dataset, device)

        print(
            f"Test  Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | Spec: {metrics['specificity']:.4f}"
        )
        print(
            f"Params: {profile['params']:,} | Size: {profile['size_mb']:.2f} MB | "
            f"Latency: {profile['latency_ms_mean']:.2f} ms/image"
        )

        # Free the evaluation copy before cross-validation builds fresh models.
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cross_validation = cross_validate(name, device, n_folds, cv_epochs) if run_cv else None
        if cross_validation is not None:
            print(
                f"{n_folds}-fold CV accuracy: {cross_validation['accuracy_mean']:.4f} "
                f"+/- {cross_validation['accuracy_std']:.4f}"
            )

        models[name] = {
            "test_metrics": {k: v for k, v in metrics.items() if k not in ("per_class", "confusion_matrix", "confusion_matrix_normalized")},
            "per_class": metrics["per_class"],
            "confusion_matrix": metrics["confusion_matrix"],
            "confusion_matrix_normalized": metrics["confusion_matrix_normalized"],
            "confusion_matrix_plot": plot_path,
            "profile": profile,
            "cross_validation": cross_validation,
            "predictions": {"y_true": y_true.tolist(), "y_pred": y_pred.tolist()},
        }

    payload = {
        "config": {
            "device": str(device),
            "class_names": class_names,
            "seed": SEED,
            "cv_folds": n_folds if run_cv else None,
            "cv_epochs": cv_epochs if run_cv else None,
            "cv_val_fraction": CV_VAL_FRACTION if run_cv else None,
            "std_ddof": 1,
            "latency": {"batch_size": 1, "warmup": LATENCY_WARMUP, "runs": LATENCY_RUNS},
            "metric_definitions": {
                "accuracy": "overall correct / total",
                "macro_accuracy": "mean of one-vs-rest accuracies across classes",
                "precision_recall_f1_specificity": "macro-averaged across classes",
            },
        },
        "models": models,
        "correlations": complexity_correlations(models),
        "arrays": build_module3_arrays(models),
    }

    path = save_metrics_json(payload)
    print(f"\nMetrics saved to: {path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved models on the test split and run k-fold CV.")
    parser.add_argument("--skip-cv", action="store_true", help="Skip cross-validation (it retrains every model per fold).")
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of CV folds (default: 5).")
    parser.add_argument("--cv-epochs", type=int, default=EPOCHS, help="Max epochs per CV fold (early stopping still applies).")
    args = parser.parse_args()

    main(run_cv=not args.skip_cv, n_folds=args.folds, cv_epochs=args.cv_epochs)
