"""The three architectures, each with its ImageNet head replaced by a binary (healthy / diseased) layer.

Kept free of the dataset so the demo and the ONNX export can rebuild a model for a saved checkpoint
without loading the manifest. train_all.py re-exports these names.
"""

import torch.nn as nn
from torchvision import models

# Binary classification target: healthy (0) vs. diseased (1). See
# src/module1_preprocessing/preprocessing.py (ManifestDataset) and the Phase 3
# audit finding D1 for why this replaced the original 3-crop target.
NUM_CLASSES = 2
CLASS_NAMES = ["healthy", "diseased"]  # index -> label, matches ManifestDataset.classes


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


# Maps the checkpoint name (saved as saved_models/<tag>/<name>_best.pth) to its model builder.
MODEL_BUILDERS = {
    "mobilenetv2": build_mobilenetv2,
    "resnet18": build_resnet18,
    "vgg16": build_vgg16,
}
