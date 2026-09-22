import json
import os
import sys

import torch
import torch.nn as nn
from torchvision import models

# Ensures the repo root is on sys.path so `src.*` absolute imports resolve
# regardless of the working directory this script is launched from.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module1_preprocessing.preprocessing import train_loader, val_loader, full_dataset, class_weights
from src.module2_training.trainer import ModelTrainer

# Binary classification target: healthy (0) vs. diseased (1). See
# src/module1_preprocessing/preprocessing.py (ManifestDataset) and the Phase 3
# audit finding D1 for why this replaced the original 3-crop target.
NUM_CLASSES = 2
EPOCHS = 25
LEARNING_RATE = 0.001
TARGET_VAL_ACCURACY = 0.95

# Anchored to the repo root (like dataset_path in preprocessing.py) so output
# locations don't depend on the working directory the script is launched from.
SAVE_DIR = os.path.join(REPO_ROOT, "saved_models")
HISTORY_PATH = os.path.join(REPO_ROOT, "outputs", "logs", "training_history.json")
CONVERGENCE_DIR = os.path.join(REPO_ROOT, "outputs", "logs")


def build_mobilenetv2(pretrained=True):
    # Replaces the final Linear layer of the classifier head (1280 -> 1000) with a binary head.
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    return model


def build_resnet18(pretrained=True):
    # Replaces the fully connected layer (512 -> 1000) with a binary head.
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def build_vgg16(pretrained=True):
    # Replaces the last Linear layer of the classifier (4096 -> 1000) with a binary head.
    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vgg16(weights=weights)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, NUM_CLASSES)
    return model


# Maps the checkpoint name (saved as saved_models/<name>_best.pth) to its model builder.
MODEL_BUILDERS = {
    "mobilenetv2": build_mobilenetv2,
    "resnet18": build_resnet18,
    "vgg16": build_vgg16,
}


def save_history_json(histories, path=HISTORY_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)
    return path


def save_convergence_plot(name, history, out_dir=CONVERGENCE_DIR):
    """Saves a 2-panel loss/accuracy-vs-epoch plot for one model's training run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, history["train_loss"], label="Train")
    ax_loss.plot(epochs, history["val_loss"], label="Validation")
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

    fig.tight_layout()
    path = os.path.join(out_dir, f"{name}_convergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    if len(full_dataset.classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes (healthy, diseased) but found "
            f"{len(full_dataset.classes)}: {full_dataset.classes}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_on_device = class_weights.to(device)
    print(f"Class weights (healthy, diseased): {class_weights.tolist()}")

    histories = {}

    # Trains each model sequentially so only one model occupies GPU memory at a time.
    for name, build_model in MODEL_BUILDERS.items():
        print(f"\n{'=' * 60}\nTraining {name}\n{'=' * 60}")

        model = build_model()
        criterion = nn.CrossEntropyLoss(weight=weights_on_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            epochs=EPOCHS,
            save_dir=SAVE_DIR,
            model_name=name,
            target_val_accuracy=TARGET_VAL_ACCURACY,
        )
        histories[name] = trainer.train()
        save_convergence_plot(name, histories[name])

        # Frees GPU memory before the next model is loaded.
        del trainer, model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    history_path = save_history_json(histories)
    print(f"\nTraining history saved to: {history_path}")
    print(f"Convergence plots saved to: {CONVERGENCE_DIR}")

    return histories


if __name__ == "__main__":
    main()
