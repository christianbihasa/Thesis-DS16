"""Builds datasets/cache/images_224_blur1.5.npy: the Module 1 Resize(224x224) + GaussianBlur(1.5)
output for every manifest row, stored once as uint8 [N, 224, 224, 3] (~3.7 GB instead of the
~20 GB of original images).

Both steps are deterministic and come before any augmentation, so reading this cache gives the
model exactly the same pixels as decoding the original files every epoch -- it only removes the
repeated JPEG decoding/resizing that made training wait on the CPU. `--verify` proves it:

    python -m src.module1_preprocessing.build_cache            # build (then verifies 500 images)
    python -m src.module1_preprocessing.build_cache --verify-only --verify 2000

ManifestDataset uses the cache automatically whenever its recorded manifest hash matches
datasets/manifest.csv (set THESIS_NO_CACHE=1 to bypass it).
"""

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module1_preprocessing.preprocessing import (  # noqa: E402
    CACHE_META_PATH,
    CACHE_PATH,
    DATASETS_ROOT,
    IMAGE_SIZE,
    MANIFEST_PATH,
    ManifestDataset,
    base_pipeline,
    eval_transform,
    sha256_file,
    train_augment_transform,
)


def _process(args):
    index, path = args
    return index, np.asarray(base_pipeline(Image.open(path).convert("RGB")), dtype=np.uint8)


def build(workers):
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        paths = [os.path.join(DATASETS_ROOT, row["file_path"]) for row in csv.DictReader(f)]
    n = len(paths)
    shape = (n, *IMAGE_SIZE, 3)
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    # Written under a temporary name and renamed at the end, so an interrupted build never
    # leaves a half-filled file that looks valid.
    tmp_path = CACHE_PATH + ".partial.npy"
    out = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=shape)

    # Threads, not processes: Pillow releases the GIL while decoding/resizing/blurring, and on
    # Windows every extra process would re-load torch's CUDA DLLs (exhausting the page file).
    print(f"Caching {n} images ({np.prod(shape) / 1e9:.2f} GB) with {workers} threads...")
    start = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for done, (index, array) in enumerate(pool.map(_process, enumerate(paths)), 1):
            out[index] = array
            if done % 2000 == 0 or done == n:
                print(f"  {done}/{n} ({time.time() - start:.0f}s)", flush=True)
    out.flush()
    del out

    print("Hashing cache file...")
    meta = {
        "description": "Resize(224x224) + GaussianBlur(radius=1.5) output per manifest row, uint8 HWC RGB",
        "pipeline": repr(base_pipeline),
        "n_images": n,
        "shape": list(shape),
        "dtype": "uint8",
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "cache_sha256": sha256_file(tmp_path),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "build_seconds": round(time.time() - start, 1),
        "versions": {"python": platform.python_version(), "pillow": PIL.__version__,
                     "torch": torch.__version__, "torchvision": torchvision.__version__},
    }
    os.replace(tmp_path, CACHE_PATH)
    with open(CACHE_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Cache saved to {CACHE_PATH}\nsha256 {meta['cache_sha256']}")


def verify(n_samples, seed=0):
    """Checks that cached and original-file inputs give identical tensors, for the eval transform
    and for the training augmentation under the same random seed."""
    cached = ManifestDataset(transform=None)
    if not cached.uses_cache:
        raise SystemExit(f"Cache not usable: {cached.cache_reason}")
    original = ManifestDataset(transform=None, use_cache=False)

    rng = random.Random(seed)
    indices = rng.sample(range(len(cached)), min(n_samples, len(cached)))
    mismatches = []
    for k, i in enumerate(indices):
        a, b = cached.load_base_image(i), original.load_base_image(i)
        same_eval = torch.equal(eval_transform(a), eval_transform(b))
        torch.manual_seed(k)
        aug_a = train_augment_transform(a)
        torch.manual_seed(k)
        aug_b = train_augment_transform(b)
        if not (same_eval and torch.equal(aug_a, aug_b)):
            mismatches.append(i)
    print(f"Verified {len(indices)} images: {len(indices) - len(mismatches)} identical, {len(mismatches)} different")
    if mismatches:
        raise SystemExit(f"Cache does NOT match the original pipeline, e.g. rows {mismatches[:10]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build / verify the preprocessed image cache.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="Threads (default: CPU count).")
    parser.add_argument("--verify", type=int, default=500, help="Images to check against the original files.")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if not args.verify_only:
        build(args.workers)
    if args.verify > 0:
        verify(args.verify)
