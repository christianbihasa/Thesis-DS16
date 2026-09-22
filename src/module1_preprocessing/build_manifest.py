"""Builds datasets/manifest.csv from the raw, messily-organized dataset trees.

Multiple source datasets were merged under datasets/{coconut,corn,rice}/, each
with its own folder conventions. Several of them ship pre-augmented copies of
their own source images alongside the originals (e.g. "Original Dataset" next
to "Augmented Dataset/.../After Augmentation"), which would leak near-duplicate
images across train/val/test splits if fed to ImageFolder directly. This
script:

1. Walks each crop's raw tree, skipping any augmented-derivative subtree
   (any path component containing "aug", case-insensitive) and the
   `rice/archive/` YOLO-format subtree (bounding-box labels, not disease
   folders -- not usable here).
2. Assigns a disease_status label per image using the nearest non-generic
   ancestor folder name (skipping wrapper folders like "orginal",
   "Original Dataset", "zip", duplicate-nested crop dataset names, etc.).
3. Deduplicates by content hash (SHA-256) across the whole candidate set
   (not just within one crop), so an exact-duplicate image is kept exactly
   once no matter which sub-dataset(s) it came from. Size-bucketing first
   avoids hashing files that can't possibly collide (unique file size implies
   unique content). If a duplicate spans two different crop labels, that is
   printed as a warning (likely a labeling error upstream) rather than
   silently resolved.

Label taxonomy across the merged datasets is not fully consistent (e.g. one
rice sub-dataset has a class literally named "Rice" alongside "Tungro" /
"Rice Blast" / etc.). This script does NOT attempt to normalize disease
names into a unified taxonomy -- it records what the source folder said.
Review the printed "unique disease_status labels per crop" section and the
manifest before using it to train, since a semantically unified label set is
a judgment call about the underlying biology/taxonomy, not something a path
heuristic can be trusted to get right on its own.
"""

import csv
import hashlib
import os
from collections import defaultdict

DATASETS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets")
MANIFEST_PATH = os.path.join(DATASETS_ROOT, "manifest.csv")

CROPS = ("coconut", "corn", "rice")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

# Wrapper folder names that are never themselves a disease label -- the walk
# skips past these (going up toward the file) looking for a real label.
GENERIC_TOKENS = {
    "orginal", "original", "originals", "original dataset", "originaldataset",
    "augmented dataset", "after augmentation", "augmented", "aug",
    "zip", "archive", "dataset", "leaf", "part-1", "part-2",
}

# Top-level subtrees to skip entirely per crop (not disease-folder-labeled).
EXCLUDED_SUBTREES = {
    "rice": {"archive"},  # YOLO detection format (images/train|valid|test), no disease folders.
}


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
        writer.writerow(["file_path", "crop", "disease_status", "binary_label"])
        for row in kept:
            writer.writerow([row["file_path"], row["crop"], row["disease_status"], row["binary_label"]])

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

    print("\nUnique disease_status labels per crop (review before training -- "
          "taxonomy is not unified across merged sub-datasets):")
    for crop in CROPS:
        labels = sorted({r["disease_status"] for r in kept_by_crop[crop]})
        print(f"  {crop} ({len(labels)} labels): {labels}")


if __name__ == "__main__":
    main()
