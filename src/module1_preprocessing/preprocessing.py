import csv
import hashlib
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset, random_split

# Transforms live in transforms.py (no dataset dependency); re-exported here for existing imports.
from src.module1_preprocessing.transforms import (  # noqa: F401
    BLUR_RADIUS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    GaussianBlur,
    base_pipeline,
    eval_transform,
    preprocessing_pipeline,
    train_augment_transform,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")
MANIFEST_PATH = os.path.join(DATASETS_ROOT, "manifest.csv")

# Pre-computed Resize + GaussianBlur output for every manifest row (built by build_cache.py).
CACHE_PATH = os.path.join(DATASETS_ROOT, "cache", "images_224_blur1.5.npy")
CACHE_META_PATH = os.path.join(DATASETS_ROOT, "cache", "images_224_blur1.5.json")

SPLIT_SEED = 42
BATCH_SIZE = 32

# The seed-42 test split every result is compared on. It is frozen once, right after the corn-only
# manifest is built and before any training, by `python -m src.module1_preprocessing.preprocessing
# --lock-split`, which writes the manifest hash, split sizes and the SHA-256 of the comma-joined
# test indices to SPLIT_LOCK_PATH. gates.py G6 checks every holdout evaluation against it.
SPLIT_LOCK_PATH = os.path.join(REPO_ROOT, "outputs", "reports", "corn", "split_lock.json")


def read_split_lock(path=SPLIT_LOCK_PATH):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_lock = read_split_lock()
EXPECTED_TEST_FINGERPRINT = _lock["test_fingerprint"] if _lock else None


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
        self.file_paths = []  # manifest-relative paths (datasets/<file_path>)
        self.crops = []
        self.sources = []  # source dataset of each image (build_manifest.SOURCE_BY_FOLDER)
        self.disease_statuses = []  # raw source label (e.g. "Healthy", "Infected", "ZEAMX ...")

        with open(manifest_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                abs_path = os.path.join(datasets_root, row["file_path"])
                self.samples.append((abs_path, int(row["binary_label"])))
                self.file_paths.append(row["file_path"])
                self.crops.append(row["crop"])
                self.sources.append(row.get("source") or row["crop"])
                self.disease_statuses.append(row["disease_status"])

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
    class imbalance (corn is ~45% healthy / ~55% diseased; the minority healthy class gets the
    larger weight) without duplicating or dropping any images.
    """
    counts = torch.zeros(num_classes, dtype=torch.float)
    for t in targets:
        counts[t] += 1
    n_samples = counts.sum()
    weights = n_samples / (num_classes * counts.clamp(min=1))
    return weights


def split_indices(n, seed=SPLIT_SEED):
    """80/10/10 random split. Depends only on n and the seed, so every run (LR sweep, ablation,
    final benchmark) gets exactly the same split (random_split with the same generator)."""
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

# 5. Split Dataset (80% train / 10% validation / 10% test, seed 42 -- frozen in split_lock.json).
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


def lock_split(path=SPLIT_LOCK_PATH, force=False):
    """Freezes the split once, before any training (G6 then checks every evaluation against it)."""
    test_targets = [full_dataset.targets[i] for i in test_indices]
    lock = {
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "n_images": len(full_dataset),
        "split_seed": SPLIT_SEED,
        "sizes": {"train": len(train_indices), "val": len(val_indices), "test": len(test_indices)},
        "test_healthy": test_targets.count(0),
        "test_diseased": test_targets.count(1),
        "test_fingerprint": test_fingerprint,
        "test_y_true": test_targets,
        # Manifest row indices of each split (used by the error analysis' near-duplicate check).
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
    }
    existing = read_split_lock(path)
    if existing and not force:
        same = all(existing.get(k) == lock[k] for k in ("manifest_sha256", "test_fingerprint"))
        print(f"Split already locked at {path}: {'matches' if same else 'DIFFERS from'} the current manifest/split.")
        if not same:
            raise SystemExit("Refusing to overwrite a different split lock (use --force only if no run used it).")
        return existing
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=2)
    print(f"Split locked: {path}")
    return lock


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check the Module 1 pipeline, or freeze the split.")
    parser.add_argument("--lock-split", action="store_true", help="Write the split lock used by gate G6.")
    parser.add_argument("--force", action="store_true", help="With --lock-split: overwrite a different lock.")
    cli = parser.parse_args()
    if cli.lock_split:
        lock_split(force=cli.force)
        raise SystemExit(0)

    # 7. Verify the Pipeline
    # Guarded behind __main__: DataLoader workers use the "spawn" start method on Windows, which
    # re-imports this module in every worker process.
    print("Classes:", full_dataset.classes)
    print("Number of images:", len(full_dataset))
    print(f"Image source: {'cache' if full_dataset.uses_cache else 'original files'} ({full_dataset.cache_reason})")
    print(f"Split sizes (train/val/test): {len(train_indices)}/{len(val_indices)}/{len(test_indices)}")
    test_targets = [full_dataset.targets[i] for i in test_indices]
    print(f"Test set: {test_targets.count(0)} healthy / {test_targets.count(1)} diseased")
    print("Test fingerprint matches the split lock:",
          "no lock yet (run --lock-split)" if EXPECTED_TEST_FINGERPRINT is None
          else test_fingerprint == EXPECTED_TEST_FINGERPRINT)
    for source in sorted(set(full_dataset.sources)):
        t = [full_dataset.targets[i] for i in test_indices if full_dataset.sources[i] == source]
        print(f"  test {source:<18} {len(t):>4} images ({t.count(0)} healthy / {t.count(1)} diseased)")
    print("Class weights (train split):", class_weights.tolist())

    train_loader, _, _ = build_loaders(augment=True)
    images, labels = next(iter(train_loader))
    print("Batch image shape:", images.shape)
    print("Batch labels:", labels)
