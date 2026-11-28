"""Builds datasets/manifest.csv from the raw dataset trees.

Corn-only revision (Nov 2026): the study now uses Zea mays (corn) leaf images only, so only
datasets/corn/ is scanned. Two public sources were merged there, each with its own folder
conventions:

  * "Corn Disease detection"   -- Acharya (2020), Kaggle "Corn Leaf Infection Dataset"
                                   (folders Healthy corn / Infected)
  * "ZEAMX ..." folders        -- Tanzania Agricultural Research Institution (TARI, 2025), Zenodo
                                   (healthy leaves, maize lethal necrosis, maize streak virus,
                                   Exserohilum turcicum / northern leaf blight)

This script:

1. Walks the corn tree, skipping any augmented-derivative subtree (any path component containing
   "aug", case-insensitive), so near-copies of the same photo cannot leak across splits.
2. Assigns a disease_status label per image using the nearest non-generic ancestor folder name,
   and records which source dataset the image came from (`source` column) -- used for the
   per-source / per-disease results and the error analysis (a model can learn a source's
   photographic style instead of the disease).
3. Deduplicates by content hash (SHA-256), so an exact-duplicate image is kept exactly once.
   Size-bucketing first avoids hashing files that can't possibly collide.

Label taxonomy is recorded as the source folder says; it is not unified across sources.
"""

import csv
import hashlib
import os
from collections import defaultdict

DATASETS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets")
MANIFEST_PATH = os.path.join(DATASETS_ROOT, "manifest.csv")

CROPS = ("corn",)

# Top-level folder under datasets/corn/ -> short source name used in tables and the error analysis.
# Any folder not listed falls back to its own name, so a new source is never silently merged.
SOURCE_BY_FOLDER = {
    "Corn Disease detection": "Acharya (Kaggle)",
}
SOURCE_PREFIXES = (("ZEAMX", "TARI (Zenodo)"),)


def source_of(rel_parts):
    """Short name of the source dataset an image came from, from its top-level folder."""
    top = rel_parts[0] if rel_parts else ""
    if top in SOURCE_BY_FOLDER:
        return SOURCE_BY_FOLDER[top]
    for prefix, name in SOURCE_PREFIXES:
        if top.startswith(prefix):
            return name
    return top or "unknown"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

# Wrapper folder names that are never themselves a disease label -- the walk
# skips past these (going up toward the file) looking for a real label.
GENERIC_TOKENS = {
    "orginal", "original", "originals", "original dataset", "originaldataset",
    "augmented dataset", "after augmentation", "augmented", "aug",
    "zip", "archive", "dataset", "leaf", "part-1", "part-2",
}

# Top-level subtrees to skip entirely per crop (not disease-folder-labeled).
EXCLUDED_SUBTREES = {}


def is_augmented_path(rel_parts):
    return any("aug" in part.lower() for part in rel_parts)


def pick_label(rel_parts):
    """Returns the nearest ancestor folder name (closest to the file) that
    isn't a generic wrapper token, or None if every ancestor was generic."""
    for part in reversed(rel_parts):  # rel_parts excludes the filename itself
        if part.lower() not in GENERIC_TOKENS:
            return part
    return None


def hash_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_candidates(crop):
    """Walks one crop's tree; returns (candidates, skip_stats)."""
    crop_root = os.path.join(DATASETS_ROOT, crop)
    excluded = EXCLUDED_SUBTREES.get(crop, set())
    candidates = []
    skipped_augmented = 0
    skipped_no_label = 0

    for dirpath, dirnames, filenames in sorted_walk(crop_root):
        rel_dir = os.path.relpath(dirpath, crop_root)
        rel_parts = [] if rel_dir == "." else rel_dir.split(os.sep)

        if rel_parts and rel_parts[0] in excluded:
            dirnames[:] = []  # prune: don't descend further into this subtree
            continue

        if is_augmented_path(rel_parts):
            continue

        for fname in sorted(filenames):
            if not fname.lower().endswith(IMAGE_EXTENSIONS):
                continue

            label = pick_label(rel_parts)
            if label is None:
                skipped_no_label += 1
                continue

            abs_path = os.path.join(dirpath, fname)
            rel_path = os.path.relpath(abs_path, DATASETS_ROOT).replace(os.sep, "/")
            is_healthy = "healthy" in label.lower()

            candidates.append({
                "file_path": rel_path,
                "abs_path": abs_path,
                "crop": crop,
                "source": source_of(rel_parts),
                "disease_status": "Healthy" if is_healthy else label,
                "binary_label": 0 if is_healthy else 1,
                "size": os.path.getsize(abs_path),
            })

    return candidates, {"skipped_augmented": skipped_augmented, "skipped_no_label": skipped_no_label}


def sorted_walk(root):
    """os.walk with deterministic (sorted) directory/file ordering."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        yield dirpath, dirnames, filenames


def dedupe_global(candidates):
    """Content-hash dedup across the whole candidate set (all crops together).

    Size-bucketing first: a file with a size no other candidate shares can't
    have a duplicate, so it's kept without hashing. Only same-size groups are
    hashed. Returns (kept_rows, duplicates_removed_per_crop, cross_crop_collisions).
    """
    by_size = defaultdict(list)
    for c in candidates:
        by_size[c["size"]].append(c)

    kept = []
    dupes_removed_per_crop = defaultdict(int)
    cross_crop_collisions = []

    for size, group in by_size.items():
        if len(group) == 1:
            kept.append(group[0])
            continue

        by_hash = defaultdict(list)
        for c in group:
            by_hash[hash_file(c["abs_path"])].append(c)

        for digest, members in by_hash.items():
            # Deterministic order (sorted_walk + CROPS order upstream) means
            # "first" is stable across runs.
            kept.append(members[0])
            for extra in members[1:]:
                dupes_removed_per_crop[extra["crop"]] += 1
            crops_involved = {m["crop"] for m in members}
            if len(crops_involved) > 1:
                cross_crop_collisions.append({
                    "hash": digest,
                    "files": [m["file_path"] for m in members],
                    "crops": sorted(crops_involved),
                })

    return kept, dupes_removed_per_crop, cross_crop_collisions


def main():
    all_candidates = []
    skip_stats_by_crop = {}

    for crop in CROPS:
        print(f"\nScanning {crop}...")
        candidates, skip_stats = collect_candidates(crop)
        print(f"  candidates found: {len(candidates)} "
              f"(skipped {skip_stats['skipped_augmented']} augmented, "
              f"{skip_stats['skipped_no_label']} unlabeled)")
        all_candidates.extend(candidates)
        skip_stats_by_crop[crop] = skip_stats

    print(f"\nHashing and deduplicating {len(all_candidates)} candidates...")
    kept, dupes_removed_per_crop, cross_crop_collisions = dedupe_global(all_candidates)

    if cross_crop_collisions:
        print(f"\nWARNING: {len(cross_crop_collisions)} byte-identical image(s) found "
              f"across different crop labels (kept once, likely a labeling issue upstream):")
        for collision in cross_crop_collisions:
            print(f"  crops={collision['crops']} files={collision['files']}")

    os.makedirs(DATASETS_ROOT, exist_ok=True)
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_path", "crop", "source", "disease_status", "binary_label"])
        for row in kept:
            writer.writerow([row["file_path"], row["crop"], row["source"], row["disease_status"],
                             row["binary_label"]])

    # --- Summary ---
    print(f"\n{'=' * 60}\nMANIFEST SUMMARY\n{'=' * 60}")
    print(f"Saved to: {MANIFEST_PATH}")
    print(f"Total deduplicated images: {len(kept)}")

    kept_by_crop = defaultdict(list)
    for row in kept:
        kept_by_crop[row["crop"]].append(row)

    print("\nPer-crop counts:")
    for crop in CROPS:
        rows = kept_by_crop[crop]
        healthy = sum(1 for r in rows if r["binary_label"] == 0)
        diseased = len(rows) - healthy
        print(f"  {crop}: {len(rows)} total | {healthy} healthy | {diseased} diseased "
              f"(exact duplicates removed: {dupes_removed_per_crop.get(crop, 0)})")

    total_healthy = sum(1 for r in kept if r["binary_label"] == 0)
    total_diseased = len(kept) - total_healthy
    if kept:
        print(f"\nOverall: {total_healthy} healthy | {total_diseased} diseased "
              f"({total_healthy / len(kept):.1%} healthy / {total_diseased / len(kept):.1%} diseased)")

    print("\nPer source and label (review before training -- taxonomy is not unified across sources):")
    by_source_label = defaultdict(int)
    for r in kept:
        by_source_label[(r["source"], r["disease_status"], r["binary_label"])] += 1
    for (source, status, label), n in sorted(by_source_label.items()):
        print(f"  {source:<18} {status:<42} {'healthy' if label == 0 else 'diseased':<9} {n:>5}")


if __name__ == "__main__":
    main()
