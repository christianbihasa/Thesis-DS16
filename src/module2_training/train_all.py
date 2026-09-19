import torch
import torch.nn as nn
from torchvision import models

from src.module1_preprocessing.preprocessing import train_loader, val_loader, full_dataset
from src.module2_training.trainer import ModelTrainer

# Target classes detected by ImageFolder (alphabetical): coconut, corn, rice.
NUM_CLASSES = 3
EPOCHS = 25
LEARNING_RATE = 0.001
SAVE_DIR = "saved_models"


def build_mobilenetv2(pretrained=True):
    # Replaces the final Linear layer of the classifier head (1280 -> 1000) with a 3-class layer.
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    return model


def build_resnet18(pretrained=True):
    # Replaces the fully connected layer (512 -> 1000) with a 3-class layer.
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def build_vgg16(pretrained=True):
    # Replaces the last Linear layer of the classifier (4096 -> 1000) with a 3-class layer.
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


def main():
    if len(full_dataset.classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes (coconut, corn, rice) but found "
            f"{len(full_dataset.classes)}: {full_dataset.classes}"
        )

    histories = {}

    # Trains each model sequentially so only one model occupies GPU memory at a time.
    for name, build_model in MODEL_BUILDERS.items():
        print(f"\n{'=' * 60}\nTraining {name}\n{'=' * 60}")

        model = build_model()
        criterion = nn.CrossEntropyLoss()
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
        )
        histories[name] = trainer.train()

        # Frees GPU memory before the next model is loaded.
        del trainer, model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return histories


if __name__ == "__main__":
    main()
