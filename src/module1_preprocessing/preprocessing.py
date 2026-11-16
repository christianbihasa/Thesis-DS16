import csv
import hashlib
import json
import os

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader, Subset, random_split

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")
MANIFEST_PATH = os.path.join(DATASETS_ROOT, "manifest.csv")

# Pre-computed Resize + GaussianBlur output for every manifest row (built by build_cache.py).
CACHE_PATH = os.path.join(DATASETS_ROOT, "cache", "images_224_blur1.5.npy")
CACHE_META_PATH = os.path.join(DATASETS_ROOT, "cache", "images_224_blur1.5.json")

IMAGE_SIZE = (224, 224)
BLUR_RADIUS = 1.5
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SPLIT_SEED = 42
BATCH_SIZE = 32

# The seed-42 test split every result is compared on (2,471 images: 503 healthy / 1,968 diseased).
# SHA-256 of the comma-joined test indices; gates.py G6 checks every evaluation against it.
EXPECTED_TEST_FINGERPRINT = "ad6aa0ecfb81ba3a6544fed5dd1bf6b0e0c79dbb46ff9a125f5ee74f4c3ca316"


# 1. Custom Gaussian Blur
# Defines a callable transformation class to perform noise reduction on PIL Image objects.
class GaussianBlur:
    def __init__(self, radius=BLUR_RADIUS):
        # Sets the standard deviation radius for spatial Gaussian smoothing.
        self.radius = radius

    def __call__(self, img):
        # Applies PIL's GaussianBlur filter to suppress high-frequency image noise before feature extraction.
        return img.filter(ImageFilter.GaussianBlur(self.radius))

    def __repr__(self):
        return f"GaussianBlur(radius={self.radius})"


# 2. Pre-processing Pipeline
# Module 1 steps shared by every split: Resizing -> Noise Reduction. These are deterministic, so
# build_cache.py can store their output once; ManifestDataset then applies only the rest.
base_pipeline = transforms.Compose([
    # Resizes all input crop images to 224x224 pixels required by MobileNetV2, ResNet, and VGG16.
    transforms.Resize(IMAGE_SIZE),

    # Executes the custom noise reduction filter to smooth out environmental artifacts.
    GaussianBlur(radius=BLUR_RADIUS),
])

# Validation / test: Tensor Conversion -> Normalization only (no randomness).
eval_transform = transforms.Compose([
    # Converts PIL Image objects into PyTorch tensors with pixel values scaled to [0, 1].
    transforms.ToTensor(),

    # Normalizes standard RGB channels using ImageNet mean and standard deviation vectors.
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Training only (config C): flips, small rotations and mild colour jitter before the same
# tensor conversion and normalization. No hue jitter: leaf colour (yellowing, browning) is the
# disease signal itself. Never applied to validation, test or CV held-out folds.
train_augment_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# The complete raw-image pipeline (base + eval), kept for reference and for build_cache.py --verify.
preprocessing_pipeline = transforms.Compose(base_pipeline.transforms + eval_transform.transforms)


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_status(n_rows, manifest_path=MANIFEST_PATH):
    """Returns (usable, reason). The cache is used only if it was built from this exact manifest.

    Set THESIS_NO_CACHE=1 to force reading the original images.
    """
    if os.environ.get("THESIS_NO_CACHE") == "1":
        return False, "disabled by THESIS_NO_CACHE=1"
    if not (os.path.isfile(CACHE_PATH) and os.path.isfile(CACHE_META_PATH)):
        return False, f"no cache at {CACHE_PATH} (run build_cache to create it)"
    with open(CACHE_META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("manifest_sha256") != sha256_file(manifest_path):
        return False, "cache was built from a different manifest.csv; rebuild it"
    if meta.get("n_images") != n_rows or tuple(meta.get("shape", ()))[1:] != (*IMAGE_SIZE, 3):
        return False, "cache shape does not match the manifest; rebuild it"
    return True, "ok"


# 3. Manifest-driven dataset (binary: healthy vs. diseased)
# datasets/manifest.csv is built by build_manifest.py: it excludes pre-baked
# augmented-derivative images (see Phase 3 audit finding D4) and maps every
# remaining image to a crop + disease_status + binary_label (0 = healthy,
# 1 = diseased). Classification target is healthy vs. diseased, matching the
# thesis's confusion-matrix definition of TP as "diseased correctly identified".
class ManifestDataset(Dataset):
    """Reads datasets/manifest.csv and exposes the same `.classes` / `.targets`
    interface as torchvision.datasets.ImageFolder, so downstream code
    (StratifiedKFold, class-name lookups) needs no changes.

    Every image goes through `base_pipeline` (Resize + GaussianBlur) first -- read from the
    pre-built cache when it is valid, otherwise computed from the original file (identical
    pixels; see build_cache.py --verify) -- and then through `transform`
    (eval_transform or train_augment_transform).
    """

    classes = ["healthy", "diseased"]  # index -> label name, matches binary_label

    def __init__(self, manifest_path=MANIFEST_PATH, datasets_root=DATASETS_ROOT, transform=eval_transform,
                 use_cache=True):
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"Missing '{manifest_path}'. Run "
                "`python -m src.module1_preprocessing.build_manifest` first."
            )

        self.datasets_root = datasets_root
        self.transform = transform
        self.samples = []  # list of (abs_path, binary_label)
        self.crops = []

        with open(manifest_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                abs_path = os.path.join(datasets_root, row["file_path"])
                self.samples.append((abs_path, int(row["binary_label"])))
                self.crops.append(row["crop"])

        self.targets = [label for _, label in self.samples]

        self.uses_cache, self.cache_reason = cache_status(len(self.samples), manifest_path) if use_cache \
            else (False, "use_cache=False")
        self._cache = None  # Opened lazily, once per DataLoader worker process.

    def __getstate__(self):
        # Memory-maps don't pickle; each worker re-opens its own read-only view.
        state = self.__dict__.copy()
        state["_cache"] = None
        return state

    def __len__(self):
        return len(self.samples)

    def load_base_image(self, index):
        """Returns the Resize + GaussianBlur output for one row as an RGB PIL image."""
        if self.uses_cache:
            if self._cache is None:
                self._cache = np.load(CACHE_PATH, mmap_mode="r")
            return Image.fromarray(np.array(self._cache[index]))
        path, _ = self.samples[index]
        return base_pipeline(Image.open(path).convert("RGB"))

    def __getitem__(self, index):
        image = self.load_base_image(index)
        if self.transform is not None:
            image = self.transform(image)
        return image, self.samples[index][1]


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


def split_indices(n, seed=SPLIT_SEED):
    """80/10/10 random split. Depends only on n and the seed, so it reproduces the exact
    split the LR sweep used (random_split over the dataset with the same generator)."""
    train_size = int(0.8 * n)
    val_size = int(0.1 * n)
    test_size = n - train_size - val_size
    train, val, test = random_split(
        range(n), [train_size, val_size, test_size], generator=torch.Generator().manual_seed(seed)
    )
    return list(train.indices), list(val.indices), list(test.indices)


def fingerprint(indices):
    return hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()


def default_num_workers(training=True):
    """DataLoader workers: THESIS_NUM_WORKERS if set (e.g. by a multi-GPU job runner), else min(8, CPUs).

    On Windows workers are spawned, and each re-imports torch and its CUDA libraries (~1.8 GB of
    committed memory per worker), so the default is capped at 4 there. Validation/test loaders only
    convert and normalize when the cache is in use, so they get at most 2 workers.
    """
    if "THESIS_NUM_WORKERS" in os.environ:
        n = int(os.environ["THESIS_NUM_WORKERS"])
    else:
        n = min(8, os.cpu_count() or 1)
        if os.name == "nt":
            n = min(n, 4)
    if not training and full_dataset.uses_cache:
        n = min(n, 2)
    return n


def make_loader(dataset, shuffle, num_workers=None, batch_size=BATCH_SIZE):
    # num_workers>0 parallelizes image loading/transforms across CPU cores so the GPU isn't starved;
    # persistent_workers avoids re-spawning workers every epoch; pin_memory speeds up host->GPU copies.
    # Shuffled loaders are training loaders; the others (val/test/held-out folds) need fewer workers.
    num_workers = default_num_workers(training=shuffle) if num_workers is None else num_workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


# 4. Datasets: one eval-transform view (val, test, CV held-out folds) and one augmented view of
# the same rows (training only). Both share manifest order, so indices mean the same thing in each.
full_dataset = ManifestDataset(transform=eval_transform)
train_augmented_dataset = ManifestDataset(transform=train_augment_transform)

# 5. Split Dataset (80% train / 10% validation / 10% test, seed 42 -- unchanged from the LR sweep).
train_indices, val_indices, test_indices = split_indices(len(full_dataset))
test_fingerprint = fingerprint(test_indices)

val_dataset = Subset(full_dataset, val_indices)
test_dataset = Subset(full_dataset, test_indices)

# Class weights computed from the training split only (see compute_class_weights docstring).
class_weights = compute_class_weights([full_dataset.targets[i] for i in train_indices])


def train_dataset(augment):
    """Training split, with train-only augmentation when `augment` is True."""
    return Subset(train_augmented_dataset if augment else full_dataset, train_indices)


# 6. Create DataLoaders
def build_loaders(augment=False, num_workers=None, batch_size=BATCH_SIZE):
    """Returns (train_loader, val_loader, test_loader). Only the training loader shuffles
    (and, when `augment`, augments); validation and test keep a fixed order."""
    return (
        make_loader(train_dataset(augment), shuffle=True, num_workers=num_workers, batch_size=batch_size),
        make_loader(val_dataset, shuffle=False, num_workers=num_workers, batch_size=batch_size),
        make_loader(test_dataset, shuffle=False, num_workers=num_workers, batch_size=batch_size),
    )


if __name__ == "__main__":
    # 7. Verify the Pipeline
    # Guarded behind __main__: DataLoader workers use the "spawn" start method on Windows, which
    # re-imports this module in every worker process.
    print("Classes:", full_dataset.classes)
    print("Number of images:", len(full_dataset))
    print(f"Image source: {'cache' if full_dataset.uses_cache else 'original files'} ({full_dataset.cache_reason})")
    print(f"Split sizes (train/val/test): {len(train_indices)}/{len(val_indices)}/{len(test_indices)}")
    test_targets = [full_dataset.targets[i] for i in test_indices]
    print(f"Test set: {test_targets.count(0)} healthy / {test_targets.count(1)} diseased")
    print("Test fingerprint matches the LR sweep:", test_fingerprint == EXPECTED_TEST_FINGERPRINT)
    print("Class weights (train split):", class_weights.tolist())

    train_loader, _, _ = build_loaders(augment=True)
    images, labels = next(iter(train_loader))
    print("Batch image shape:", images.shape)
    print("Batch labels:", labels)
