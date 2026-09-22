import csv
import os

import torch
import torchvision.transforms as transforms
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, random_split, DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")
MANIFEST_PATH = os.path.join(DATASETS_ROOT, "manifest.csv")

# 1. Custom Gaussian Blur
# Defines a callable transformation class to perform noise reduction on PIL Image objects.
class GaussianBlur:
    def __init__(self, radius=1.5):
        # Sets the standard deviation radius for spatial Gaussian smoothing.
        self.radius = radius

    def __call__(self, img):
        # Applies PIL's GaussianBlur filter to suppress high-frequency image noise before feature extraction.
        return img.filter(ImageFilter.GaussianBlur(self.radius))

# 2. Pre-processing Pipeline
# Chaining Module 1 operations: Resizing -> Noise Reduction -> Tensor Conversion -> Normalization.
preprocessing_pipeline = transforms.Compose([
    # Resizes all input crop images to 224x224 pixels required by MobileNetV2, ResNet, and VGG16.
    transforms.Resize((224, 224)),

    # Executes the custom noise reduction filter to smooth out environmental artifacts.
    GaussianBlur(radius=1.5),

    # Converts PIL Image objects into PyTorch tensors with pixel values scaled to [0, 1].
    transforms.ToTensor(),

    # Normalizes standard RGB channels using ImageNet mean and standard deviation vectors.
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 3. Manifest-driven dataset (binary: healthy vs. diseased)
# datasets/manifest.csv is built by build_manifest.py: it excludes pre-baked
# augmented-derivative images (see Phase 3 audit finding D4) and maps every
# remaining image to a crop + disease_status + binary_label (0 = healthy,
# 1 = diseased). Classification target is healthy vs. diseased, matching the
# thesis's confusion-matrix definition of TP as "diseased correctly identified".
class ManifestDataset(Dataset):
    """Reads datasets/manifest.csv and exposes the same `.classes` / `.targets`
    interface as torchvision.datasets.ImageFolder, so downstream code
    (StratifiedKFold, class-name lookups) needs no changes."""

    classes = ["healthy", "diseased"]  # index -> label name, matches binary_label

    def __init__(self, manifest_path=MANIFEST_PATH, datasets_root=DATASETS_ROOT, transform=None):
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"Missing '{manifest_path}'. Run "
                "`python -m src.module1_preprocessing.build_manifest` first."
            )

        self.datasets_root = datasets_root
        self.transform = transform
        self.samples = []  # list of (abs_path, binary_label)

        with open(manifest_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                abs_path = os.path.join(datasets_root, row["file_path"])
                self.samples.append((abs_path, int(row["binary_label"])))

        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def compute_class_weights(targets, num_classes=len(ManifestDataset.classes)):
    """Inverse-frequency class weights (sklearn's 'balanced' formula):
    weight_c = n_samples / (n_classes * count_c). Pass the TRAINING split's
    targets only (not the full dataset) to avoid weighting on val/test
    composition. Used with nn.CrossEntropyLoss(weight=...) to counteract
    class imbalance (e.g. coconut is ~99% diseased / ~1% healthy) without
    duplicating or dropping any images.
    """
    counts = torch.zeros(num_classes, dtype=torch.float)
    for t in targets:
        counts[t] += 1
    n_samples = counts.sum()
    weights = n_samples / (num_classes * counts.clamp(min=1))
    return weights


full_dataset = ManifestDataset(transform=preprocessing_pipeline)

# 5. Split Dataset
# Calculates absolute image counts for the required 80% Training, 10% Validation, and 10% Testing splits.
total_size = len(full_dataset)

train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size

# Randomly partitions the full dataset according to calculated split sizes with a seed for exact reproducibility.
train_dataset, val_dataset, test_dataset = random_split(
    full_dataset,
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

# Class weights computed from the training split only (see compute_class_weights docstring).
train_targets = [full_dataset.targets[i] for i in train_dataset.indices]
class_weights = compute_class_weights(train_targets)

# 6. Create DataLoaders
# Wraps data splits into batched iterators for execution during Module 2 model training and testing.
batch_size = 32

# num_workers>0 parallelizes image decoding/transforms across CPU cores so the
# GPU isn't starved waiting on data; persistent_workers avoids re-spawning
# worker processes every epoch; pin_memory speeds up the host->GPU copy.
_loader_kwargs = dict(num_workers=8, pin_memory=True, persistent_workers=True)

# Shuffles training samples every epoch to prevent sequence bias during gradient descent.
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    **_loader_kwargs,
)

# Keeps validation samples in fixed order for consistent evaluation criteria across iterations.
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    **_loader_kwargs,
)

# Keeps testing samples in fixed order for final benchmark data gathering.
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    **_loader_kwargs,
)


if __name__ == "__main__":
    # 7. Verify the Pipeline
    # Pulls a single training batch to verify output shapes and label assignments before feeding Module 2.
    # Guarded behind __main__: DataLoader workers (num_workers>0) use the
    # "spawn" start method on Windows, which re-imports this module in every
    # worker process. Running this probe at true module level would make each
    # worker try to spawn its own workers recursively.
    print("Classes:", full_dataset.classes)
    print("Number of images:", len(full_dataset))
    print("Class weights (train split):", class_weights.tolist())

    images, labels = next(iter(train_loader))
    print("Batch image shape:", images.shape)
    print("Batch labels:", labels)
