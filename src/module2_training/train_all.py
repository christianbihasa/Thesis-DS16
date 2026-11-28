import argparse
import os
import sys
import time

import torch
import torch.nn as nn

# Ensures the repo root is on sys.path so `src.*` absolute imports resolve
# regardless of the working directory this script is launched from.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module1_preprocessing.preprocessing import build_loaders, class_weights, full_dataset, val_indices
from src.module2_training import gates
from src.module2_training.run_utils import (
    checkpoint_dir, keep_awake, provenance, read_json, run_dir, set_seed, warn_if_dirty, write_json)
from src.module2_training.models import MODEL_BUILDERS, NUM_CLASSES  # noqa: F401 (re-exported)
from src.module2_training.trainer import ModelTrainer

EPOCHS = 25
# Default learning rate. The corn-only revision re-runs the 1e-3 .. 1e-6 sweep (config A, --lr) and
# select_lr.py picks the rate on validation loss only; every later run passes that rate with --lr.
LEARNING_RATE = 1e-4
SWEEP_LEARNING_RATES = (1e-3, 1e-4, 1e-5, 1e-6)
EARLY_STOPPING_PATIENCE = 5
TARGET_VAL_ACCURACY = 0.95
DEFAULT_SEED = 42

# ReduceLROnPlateau (configs B, C). patience=1: PyTorch cuts when num_bad_epochs > patience, so the
# cut lands 2 epochs after the best epoch, leaving 3 epochs at the lower LR before early stopping
# (patience 5) ends the run. threshold=0.0 matches the trainer's min_delta=0.0, so the scheduler
# and early stopping agree on what counts as an improvement.
SCHEDULER_SETTINGS = dict(mode="min", factor=0.1, patience=1, threshold=0.0, min_lr=1e-6)

# The three setups compared on validation data only (final_benchmark_plan.md §5).
# A = the LR sweep's recipe at 1e-4; B = A + scheduler; C = B + train-only augmentation + AdamW.
# AdamW decay is lr * wd per step, so 1e-2 (PyTorch's default) is still mild at lr 1e-4.
CONFIGS = {
    "A": dict(optimizer="adam", weight_decay=0.0, scheduler=False, augment=False),
    "B": dict(optimizer="adam", weight_decay=0.0, scheduler=True, augment=False),
    "C": dict(optimizer="adamw", weight_decay=1e-2, scheduler=True, augment=True),
}




def build_training_components(model, weights, cfg, lr=LEARNING_RATE):
    """The one place the training recipe is defined. train_all.py and evaluate.py's cross-validation
    both call this, so a fold can never be trained differently from the holdout run."""
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer_class = torch.optim.AdamW if cfg["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_SETTINGS)
                 if cfg["scheduler"] else None)
    return criterion, optimizer, scheduler


def recipe(config_name, max_epochs=EPOCHS, lr=LEARNING_RATE):
    """Human-readable record of everything that defines a training run, stored with every result."""
    return {
        "config": config_name,
        **CONFIGS[config_name],
        "learning_rate": lr,
        "scheduler_settings": SCHEDULER_SETTINGS if CONFIGS[config_name]["scheduler"] else None,
        "max_epochs": max_epochs,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "batch_size": 32,
        "loss": "CrossEntropyLoss, inverse-frequency class weights from the training split",
    }


def save_convergence_plot(name, history, out_dir):
    """Saves a loss / accuracy (/ learning rate) vs. epoch plot for one model's training run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    show_lr = len(set(history.get("lr", []))) > 1
    fig, axes = plt.subplots(1, 3 if show_lr else 2, figsize=(16 if show_lr else 11, 4))
    ax_loss, ax_acc = axes[0], axes[1]

    ax_loss.plot(epochs, history["train_loss"], label="Train")
    ax_loss.plot(epochs, history["val_loss"], label="Validation")
    if history.get("best_epoch"):
        ax_loss.axvline(history["best_epoch"], color="gray", linestyle=":", label="Best (saved)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title(f"{name} - Loss")
    ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], label="Train")
    ax_acc.plot(epochs, history["val_acc"], label="Validation")
    ax_acc.axhline(TARGET_VAL_ACCURACY, color="gray", linestyle="--", label=f"Target ({TARGET_VAL_ACCURACY:.0%})")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title(f"{name} - Accuracy")
    ax_acc.legend()

    if show_lr:
        axes[2].step(epochs, history["lr"], where="mid")
        axes[2].set_yscale("log")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Learning rate")
        axes[2].set_title(f"{name} - Learning rate")

    fig.tight_layout()
    path = os.path.join(out_dir, f"{name}_convergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def load_histories(tag):
    """Per-model training histories of a run (written one file per model, so parallel jobs
    training different models under the same tag never overwrite each other)."""
    train_dir = os.path.join(REPO_ROOT, "outputs", "runs", tag, "train")
    histories = {}
    for name in MODEL_BUILDERS:
        path = os.path.join(train_dir, f"{name}_history.json")
        if os.path.isfile(path):
            histories[name] = read_json(path)
    return histories


def main(config_name="A", seed=DEFAULT_SEED, tag=None, model_names=None, max_epochs=EPOCHS, lr=LEARNING_RATE):
    if len(full_dataset.classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes (healthy, diseased) but found "
            f"{len(full_dataset.classes)}: {full_dataset.classes}"
        )

    cfg = CONFIGS[config_name]
    tag = tag or f"{config_name}-s{seed}"
    model_names = model_names or list(MODEL_BUILDERS)
    train_dir = run_dir(tag, "train")
    save_dir = checkpoint_dir(tag)

    keep_awake()
    prov = provenance()
    warn_if_dirty(prov)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_on_device = class_weights.to(device)
    print(f"Run '{tag}': config {config_name} {cfg}, lr {lr:g}, seed {seed}, max epochs {max_epochs}")
    print(f"Images from: {prov['image_source']} | Class weights (healthy, diseased): {class_weights.tolist()}")

    train_loader, val_loader, _ = build_loaders(augment=cfg["augment"])
    val_targets = [full_dataset.targets[i] for i in val_indices]

    # Trains each model sequentially so only one model occupies GPU memory at a time.
    for name in model_names:
        print(f"\n{'=' * 60}\nTraining {name}\n{'=' * 60}")
        started = time.strftime("%Y-%m-%d %H:%M:%S")

        # Same seed before every model, so each starts from equivalent randomness.
        set_seed(seed)
        model = MODEL_BUILDERS[name]()
        criterion, optimizer, scheduler = build_training_components(model, weights_on_device, cfg, lr)

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            epochs=max_epochs,
            patience=EARLY_STOPPING_PATIENCE,
            save_dir=save_dir,
            model_name=name,
            target_val_accuracy=TARGET_VAL_ACCURACY,
        )
        history = trainer.train()
        history["gates"] = gates.training_gates(history, val_targets, max_epochs)
        write_json(os.path.join(train_dir, f"{name}_history.json"), history)
        write_json(os.path.join(train_dir, f"{name}_run.json"), {
            "tag": tag, "model": name, "seed": seed, "recipe": recipe(config_name, max_epochs, lr),
            "started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "train_seconds": history["train_seconds"], "checkpoint": trainer.best_model_path,
            "provenance": prov,
        })
        save_convergence_plot(name, history, train_dir)
        gates.print_gates(name, history["gates"])

        # Frees GPU memory before the next model is loaded.
        del trainer, model, optimizer, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Convenience copy of all finished models' histories (the per-model files are authoritative).
    write_json(os.path.join(REPO_ROOT, "outputs", "runs", tag, "training_history.json"), load_histories(tag))
    print(f"\nTraining outputs saved to: {train_dir}\nCheckpoints saved to: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune MobileNetV2, ResNet18 and VGG16.")
    parser.add_argument("--config", choices=sorted(CONFIGS), default="A",
                        help="A: Adam 1e-4 | B: A + ReduceLROnPlateau | C: B + train-only augmentation + AdamW.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Training seed (not the data split).")
    parser.add_argument("--tag", help="Run name; outputs go to outputs/runs/<tag>/ and saved_models/<tag>/. "
                                      "Default: <config>-s<seed>.")
    parser.add_argument("--models", help="Comma-separated subset, e.g. vgg16 (default: all three).")
    parser.add_argument("--max-epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                        help="Learning rate (default 1e-4; after the sweep, pass the rate select_lr.py chose).")
    args = parser.parse_args()

    selected = args.models.split(",") if args.models else None
    if selected and any(m not in MODEL_BUILDERS for m in selected):
        parser.error(f"--models must be from {list(MODEL_BUILDERS)}")
    main(config_name=args.config, seed=args.seed, tag=args.tag, model_names=selected, max_epochs=args.max_epochs,
         lr=args.lr)
