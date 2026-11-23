"""Chapter IV.C walkthrough: follows a small sample of test images through Modules 1-3 and saves a
numbered figure and a console screenshot for every step, using the project's own code.

    python -m src.walkthrough.trace_pipeline            # about 2-3 minutes on the RTX 4070 laptop

Nothing in the pipeline is re-implemented here: every step calls the function the benchmark used
(build_manifest, transforms, preprocessing, trainer, train_all, gates, evaluate, run_all). The script only
reads datasets/, saved_models/ and outputs/runs/; it writes to outputs/walkthrough/ and nowhere else.

What is run live and what is read from the saved benchmark:

  LIVE   M1  deduplication of all 24,838 candidate images (reproduces manifest.csv), binary labeling,
             resize, Gaussian blur, normalization, 80/10/10 split and stratified 5-fold split
  LIVE   M2  training augmentation; a short fine-tuning run (config C recipe, small subset, a few
             epochs) to show the training loop working; gates G1-G4 recomputed from the saved training
             histories; parameters, file size and FLOPs of the seed-42 checkpoints; the holdout test
             re-run with those checkpoints (predictions compared with the saved ones), gates G5-G6
  SAVED  M2  the full 25-epoch training runs (seeds 42/43/44), the 15 cross-validation fold runs and
             the full latency measurement -- these took hours and are shown from their logs
  LIVE   M3  the whole statistics module re-run on outputs/runs/final/performance_metrics.json; the
             result is compared with the saved Module 3 results

Every "[CHECK]" line compares a live result with the saved one. The last step lists them all.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import random
import shutil
import sys
import tempfile
import textwrap
import time
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

RUNS_DIR = os.path.join(REPO_ROOT, "outputs", "runs")
FINAL_DIR = os.path.join(RUNS_DIR, "final")
CHECKPOINT_TAG = "abl-C-s42"           # seed-42 configuration-C checkpoints behind every holdout number
SEED_RUNS = {42: "abl-C-s42", 43: "abl-C-s43", 44: "final-s44"}
CROP_ORDER = ("rice", "corn", "coconut")
CLASS_COLORS = {0: "#2e7d32", 1: "#c62828"}
MODELS = ("mobilenetv2", "resnet18", "vgg16")
PRETTY = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}


# ---------------------------------------------------------------------------
# Recording: console capture, console screenshots, numbered figures, checks
# ---------------------------------------------------------------------------

class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for stream in self.streams:
            stream.write(s)
        return len(s)

    def flush(self):
        for stream in self.streams:
            stream.flush()


class Recorder:
    CONSOLE_WIDTH = 116
    LINES_PER_IMAGE = 58

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.n = 0
        self.code = None
        self.transcript = []
        self.checks = []
        self.files = []
        os.makedirs(out_dir, exist_ok=True)

    @contextlib.contextmanager
    def step(self, code, title, thesis):
        self.n += 1
        self.code = code
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = _Tee(old_stdout, buf)
        print("=" * 100)
        print(f"[{code}] {title}")
        for line in textwrap.wrap(f'Chapter IV.C: "{thesis}"', 98):
            print(line)
        print("=" * 100)
        started = time.time()
        try:
            yield
        finally:
            print(f"({code} took {time.time() - started:.1f} s)")
            sys.stdout = old_stdout
            text = buf.getvalue()
            self.transcript.append(text)
            self._console_png(text)

    def _slug(self):
        return f"{self.n:02d}_{self.code.replace('.', '-')}"

    def _console_png(self, text):
        lines = []
        for raw in text.splitlines():
            lines.extend(textwrap.wrap(raw, self.CONSOLE_WIDTH, subsequent_indent="    ",
                                       replace_whitespace=False, drop_whitespace=False) or [""])
        chunks = [lines[i:i + self.LINES_PER_IMAGE] for i in range(0, len(lines), self.LINES_PER_IMAGE)]
        for part, chunk in enumerate(chunks, 1):
            suffix = f"_part{part}" if len(chunks) > 1 else ""
            path = os.path.join(self.out_dir, f"{self._slug()}_console{suffix}.png")
            width = max(80, max(len(line) for line in chunk)) * 0.074 + 0.6
            height = len(chunk) * 0.165 + 0.5
            fig = plt.figure(figsize=(width, height), facecolor="#1e1e1e")
            header = "trace_pipeline.py" + (f"  (part {part}/{len(chunks)})" if len(chunks) > 1 else "")
            fig.text(0.3 / width, 1 - 0.18 / height, header, color="#8a8a8a", family="DejaVu Sans Mono",
                     fontsize=8, va="top")
            for i, line in enumerate(chunk):
                fig.text(0.3 / width, 1 - (0.42 + i * 0.165) / height, line, color=self._color(line),
                         family="DejaVu Sans Mono", fontsize=8.6, va="top")
            fig.savefig(path, dpi=170, facecolor=fig.get_facecolor())
            plt.close(fig)
            self.files.append(path)

    @staticmethod
    def _color(line):
        s = line.strip()
        if s.startswith("====") or s.startswith("[M") or s.startswith("[OUT") or s.startswith("[SUMMARY"):
            return "#4fc1ff"
        if "[CHECK FAIL]" in s or "[FAIL]" in s or "GATE FAILURE" in s:
            return "#f14c4c"
        if "[CHECK PASS]" in s or "[PASS]" in s:
            return "#23d18b"
        if "[NOTE]" in s or s.startswith("Note"):
            return "#e5e510"
        if s.startswith("Chapter IV.C"):
            return "#c586c0"
        return "#d4d4d4"

    def figure(self, fig, name, layout=True):
        if layout:  # keeps the suptitle clear of the panel titles
            fig.tight_layout(rect=(0, 0, 1, 0.93))
        path = os.path.join(self.out_dir, f"{self._slug()}_fig_{name}.png")
        fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.files.append(path)
        print(f"  figure saved: {os.path.relpath(path, REPO_ROOT)}")
        return path

    def adopt(self, src, name, made_by=None):
        """Copies a figure under this walkthrough's numbering: one the benchmark saved (made_by=None) or one
        the project's own plotting function (`made_by`) has just drawn from a live result."""
        kind = "fig" if made_by else "saved"
        path = os.path.join(self.out_dir, f"{self._slug()}_{kind}_{name}.png")
        shutil.copyfile(src, path)
        self.files.append(path)
        if made_by:
            print(f"  figure saved ({made_by}): {os.path.relpath(path, REPO_ROOT)}")
        else:
            print(f"  saved benchmark figure copied: {os.path.relpath(src, REPO_ROOT)}")
        return path

    def check(self, description, ok, detail=""):
        self.checks.append((self.code, description, bool(ok), detail))
        print(f"  [CHECK {'PASS' if ok else 'FAIL'}] {description}" + (f" ({detail})" if detail else ""))

    def write_transcript(self):
        path = os.path.join(self.out_dir, "console_walkthrough.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(self.transcript))
        return path


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def denormalize(tensor):
    from src.module1_preprocessing.transforms import IMAGENET_MEAN, IMAGENET_STD
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def short_path(rel_path, keep=3):
    parts = rel_path.replace("\\", "/").split("/")
    return ("…/" if len(parts) > keep else "") + "/".join(parts[-keep:])


def sample_title(s):
    return f"#{s['id']} {s['crop']}"


# ---------------------------------------------------------------------------
# Module 1
# ---------------------------------------------------------------------------

def m1_input(rec, ctx):
    from src.module1_preprocessing import build_manifest as bm
    from src.module1_preprocessing.transforms import load_rgb

    with rec.step("M1.0", "Input: raw RGB leaf images from the public datasets",
                  "Sample test input data is in the form of a dataset consisting of RGB images of healthy and "
                  "diseased leaves of O. sativa, Z. mays, and C. nucifera."):
        candidates, by_crop = [], {}
        for crop in bm.CROPS:
            found, _ = bm.collect_candidates(crop)
            by_crop[crop] = found
            candidates.extend(found)
        ctx["candidates"] = candidates
        print("Raw image files found under datasets/<crop>/ (pre-augmented copies and the YOLO subtree excluded):")
        for crop in CROP_ORDER:
            print(f"  {crop:<8} {len(by_crop[crop]):>6,} images")
        print(f"  {'total':<8} {len(candidates):>6,} images\n")

        print("Sample followed through every step (one healthy and one diseased leaf per crop, picked at random")
        print("with seed 42 from the test split, so the models never saw them during training):")
        print(f"  {'#':<2} {'crop':<8} {'source folder (raw label)':<34} {'size (px)':<11} {'mode':<5} file")
        for s in ctx["samples"]:
            img = load_rgb(s["path"])
            from PIL import Image
            with Image.open(s["path"]) as original:
                s["raw_mode"], s["raw_size"] = original.mode, original.size
            s["raw"] = img
            print(f"  {s['id']:<2} {s['crop']:<8} {s['folder_label'][:33]:<34} "
                  f"{s['raw_size'][0]}x{s['raw_size'][1]:<6} {s['raw_mode']:<5} {short_path(s['rel'], 2)}")

        fig, axes = plt.subplots(1, len(ctx["samples"]), figsize=(3.0 * len(ctx["samples"]), 3.6))
        for ax, s in zip(axes, ctx["samples"]):
            ax.imshow(s["raw"])
            ax.set_title(f"{sample_title(s)}\nfolder: {s['folder_label'][:24]}\n"
                         f"{s['raw_size'][0]}x{s['raw_size'][1]} px", fontsize=9)
            ax.axis("off")
        fig.suptitle("M1 input: raw RGB images as downloaded (original size, before any processing)", fontsize=11)
        rec.figure(fig, "raw_input_samples")


def m1_dedup(rec, ctx):
    from src.module1_preprocessing import build_manifest as bm

    with rec.step("M1.1", "Deduplication (SHA-256 content hash)",
                  "the images first undergo a deduplication procedure, removing any duplicate images"):
        hashes = {}
        original_hash_file = bm.hash_file

        def recording_hash_file(path, chunk_size=1024 * 1024):
            digest = original_hash_file(path, chunk_size)
            hashes[path] = digest
            return digest

        bm.hash_file = recording_hash_file  # dedupe_global looks hash_file up at call time
        try:
            kept, removed_per_crop, collisions = bm.dedupe_global(ctx["candidates"])
        finally:
            bm.hash_file = original_hash_file

        groups = defaultdict(list)
        for c in ctx["candidates"]:
            if c["abs_path"] in hashes:
                groups[hashes[c["abs_path"]]].append(c)
        dup_groups = [g for g in groups.values() if len(g) > 1]

        print(f"Candidates: {len(ctx['candidates']):,} images")
        print(f"Files sharing a byte size with another file (only these can be duplicates, so only these are "
              f"hashed): {len(hashes):,}")
        print(f"Groups of byte-identical files (same SHA-256): {len(dup_groups)}")
        print("Exact duplicates removed (first copy kept):")
        for crop in CROP_ORDER:
            print(f"  {crop:<8} {removed_per_crop.get(crop, 0):>4}")
        removed = sum(removed_per_crop.values())
        print(f"  {'total':<8} {removed:>4}")
        print(f"Images remaining: {len(kept):,}   cross-crop collisions: {len(collisions)}")
        mixed = [g for g in dup_groups if len({m["disease_status"] for m in g}) > 1]
        mixed_binary = [g for g in mixed if len({m["binary_label"] for m in g}) > 1]
        print(f"[NOTE] {len(mixed)} of the {len(dup_groups)} groups had copies filed under different source labels; "
              f"in {len(mixed_binary)} of them")
        print("       one copy was in a healthy folder and one in a disease folder. The first copy (and its label) is "
              "kept;")
        print("       the dataset's own labels are not corrected.\n")

        print("Example duplicate groups:")
        examples = []
        for crop in CROP_ORDER:
            group = next((g for g in dup_groups if g[0]["crop"] == crop and g not in mixed), None)
            if group:
                examples.append(group)
        for g in examples:
            print(f"  sha256 {hashes[g[0]['abs_path']][:16]}…  ({g[0]['size']:,} bytes)")
            print(f"     KEPT    {g[0]['file_path']}")
            for extra in g[1:]:
                print(f"     REMOVED {extra['file_path']}")

        with open(os.path.join(REPO_ROOT, "datasets", "manifest.csv"), newline="", encoding="utf-8") as f:
            manifest = list(csv.DictReader(f))
        ctx["manifest"] = manifest
        ctx["kept"] = kept
        print()
        rec.check("135 duplicates removed, 24,703 images remain (thesis IV.B)",
                  removed == 135 and len(kept) == 24703, f"{removed} removed, {len(kept):,} remain")
        rec.check("deduplicated list is identical, in order, to datasets/manifest.csv used for training",
                  [k["file_path"] for k in kept] == [m["file_path"] for m in manifest])

        if examples:
            from src.module1_preprocessing.transforms import load_rgb
            fig, axes = plt.subplots(len(examples), 2, figsize=(7.2, 3.4 * len(examples)), squeeze=False)
            for row, g in enumerate(examples):
                digest = hashes[g[0]["abs_path"]]
                for col, (member, verdict) in enumerate(((g[0], "KEPT"), (g[1], "REMOVED (duplicate)"))):
                    ax = axes[row][col]
                    ax.imshow(load_rgb(member["abs_path"]))
                    ax.set_title(f"{verdict}\n{short_path(member['file_path'], 2)[:48]}\nSHA-256 {digest[:20]}…",
                                 fontsize=8, color=("#2e7d32" if col == 0 else "#c62828"))
                    ax.axis("off")
            fig.suptitle("M1.1 deduplication: byte-identical files share a SHA-256 hash; one copy is kept",
                         fontsize=10)
            rec.figure(fig, "duplicate_examples")


def m1_labeling(rec, ctx):
    from src.module1_preprocessing import build_manifest as bm

    with rec.step("M1.2", "Binary labeling: every non-healthy label -> 'diseased'",
                  "binary labeling the images as either 'healthy' or 'diseased'; this process drops any "
                  "categorization of the severity of a diseased plant and its disease name"):
        print("Sample images: source folder -> label -> binary class")
        print(f"  {'#':<2} {'crop':<8} {'folder path inside the crop':<52} {'label':<26} binary")
        for s in ctx["samples"]:
            parts = s["rel"].split("/")[1:-1]
            label = bm.pick_label(parts)
            binary = 0 if "healthy" in label.lower() else 1
            s["binary"] = binary
            print(f"  {s['id']:<2} {s['crop']:<8} {'/'.join(parts)[:51]:<52} {label[:25]:<26} "
                  f"{binary} = {'healthy' if binary == 0 else 'diseased'}")

        counts = Counter((k["crop"], k["disease_status"], k["binary_label"]) for k in ctx["kept"])
        print("\nAll 24,703 images: original label -> binary class")
        ctx["label_counts"] = counts
        for crop in CROP_ORDER:
            rows = sorted(((st, b, n) for (c, st, b), n in counts.items() if c == crop), key=lambda r: (r[1], -r[2]))
            healthy = sum(n for st, b, n in rows if b == 0)
            print(f"  {crop}: {len(rows)} original labels -> {healthy:,} healthy / "
                  f"{sum(n for _, _, n in rows) - healthy:,} diseased")
            for st, b, n in rows:
                print(f"      {st[:44]:<45} {n:>6,}  -> {'healthy (0)' if b == 0 else 'diseased (1)'}")
        print()
        rec.check("binary label of every image equals binary_label in manifest.csv",
                  all(str(k["binary_label"]) == m["binary_label"] for k, m in zip(ctx["kept"], ctx["manifest"])))
        rec.check("sample labels equal the dataset targets the models were trained/evaluated on",
                  all(s["binary"] == ctx["dataset"].targets[s["idx"]] for s in ctx["samples"]))

        fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))
        for ax, crop in zip(axes, CROP_ORDER):
            rows = sorted(((st, b, n) for (c, st, b), n in counts.items() if c == crop), key=lambda r: (r[1], r[2]))
            ax.barh([r[0][:30] for r in rows], [r[2] for r in rows], color=[CLASS_COLORS[r[1]] for r in rows])
            for i, (st, b, n) in enumerate(rows):
                ax.text(n, i, f" {n:,}", va="center", fontsize=7)
            ax.set_title(crop, fontsize=11)
            ax.set_xlabel("images")
            ax.tick_params(axis="y", labelsize=7)
            ax.margins(x=0.18)
        handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[b]) for b in (0, 1)]
        fig.legend(handles, ["-> healthy (0)", "-> diseased (1)"], loc="lower center", ncol=2)
        fig.suptitle("M1.2 binary labeling: each original dataset label and the binary class it is mapped to",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 0.95))
        rec.figure(fig, "label_mapping", layout=False)


def m1_resize(rec, ctx):
    from src.module1_preprocessing.transforms import IMAGE_SIZE, base_pipeline

    resize = base_pipeline.transforms[0]
    with rec.step("M1.3", "Resize to 224x224 pixels",
                  "the images are resized to 224x224 pixels"):
        print(f"Transform used (src/module1_preprocessing/transforms.py): {resize}")
        for s in ctx["samples"]:
            s["resized"] = resize(s["raw"])
            print(f"  #{s['id']} {s['crop']:<8} {s['raw_size'][0]:>5}x{s['raw_size'][1]:<5} -> "
                  f"{s['resized'].size[0]}x{s['resized'].size[1]}")
        rec.check("every sample is 224x224 after resizing",
                  all(s["resized"].size == IMAGE_SIZE[::-1] for s in ctx["samples"]))

        n = len(ctx["samples"])
        fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 6.4))
        for col, s in enumerate(ctx["samples"]):
            axes[0][col].imshow(s["raw"])
            axes[0][col].set_title(f"{sample_title(s)}\nraw {s['raw_size'][0]}x{s['raw_size'][1]}", fontsize=9)
            axes[1][col].imshow(s["resized"])
            axes[1][col].set_title("resized 224x224", fontsize=9)
            for r in (0, 1):
                axes[r][col].axis("off")
        fig.suptitle("M1.3 resize: original image (top) and 224x224 model input size (bottom)", fontsize=11)
        rec.figure(fig, "resize")


def m1_blur(rec, ctx):
    from src.module1_preprocessing.transforms import BLUR_RADIUS, base_pipeline

    blur = base_pipeline.transforms[1]
    dataset = ctx["dataset"]
    with rec.step("M1.4", f"Gaussian blur (r = {BLUR_RADIUS})",
                  "processed with a Gaussian blur (r=1.5) to further refine the patterns that the model aims "
                  "to learn"):
        print(f"Transform used: {blur}")
        print(f"Image source the models read during training/evaluation: "
              f"{'pre-built cache' if dataset.uses_cache else 'original files'} ({dataset.cache_reason})")
        same_pipeline, same_cache = True, True
        for s in ctx["samples"]:
            s["blurred"] = blur(s["resized"])
            before = np.asarray(s["resized"], dtype=np.int16)
            after = np.asarray(s["blurred"], dtype=np.int16)
            changed = (before != after).any(axis=2).mean()
            same_pipeline &= np.array_equal(np.asarray(base_pipeline(s["raw"])), np.asarray(s["blurred"]))
            same_cache &= np.array_equal(np.asarray(dataset.load_base_image(s["idx"])), np.asarray(s["blurred"]))
            print(f"  #{s['id']} {s['crop']:<8} pixels changed: {changed:6.1%}   mean |change|: "
                  f"{np.abs(before - after).mean():5.2f} / 255   pixel std {before.std():5.1f} -> {after.std():5.1f}")
        rec.check("resize + blur here equals base_pipeline() (the Module 1 pipeline object)", same_pipeline)
        rec.check("result is pixel-identical to the image the models actually received (dataset row)", same_cache)

        n = len(ctx["samples"])
        fig, axes = plt.subplots(3, n, figsize=(3.0 * n, 9.4))
        box = (80, 80, 144, 144)
        for col, s in enumerate(ctx["samples"]):
            axes[0][col].imshow(s["resized"])
            axes[0][col].set_title(f"{sample_title(s)}\nbefore blur", fontsize=9)
            axes[1][col].imshow(s["blurred"])
            axes[1][col].set_title(f"after blur (r={BLUR_RADIUS})", fontsize=9)
            gap = np.full((64, 3, 3), 255, dtype=np.uint8)
            zoom = np.hstack([np.asarray(s["resized"].crop(box)), gap, np.asarray(s["blurred"].crop(box))])
            axes[2][col].imshow(zoom, interpolation="nearest")
            axes[2][col].set_title("centre 64x64 zoom:\nbefore | after", fontsize=9)
            for r in range(3):
                axes[r][col].axis("off")
        fig.suptitle("M1.4 Gaussian blur: 224x224 image before and after (bottom row enlarged to show the "
                     "smoothing)", fontsize=11)
        rec.figure(fig, "gaussian_blur")


def m1_normalize(rec, ctx):
    from src.module1_preprocessing.transforms import IMAGENET_MEAN, IMAGENET_STD, eval_transform

    to_tensor = eval_transform.transforms[0]
    dataset = ctx["dataset"]
    with rec.step("M1.5", "ImageNet normalization",
                  "an ImageNet normalization rescales each color channel using the ImageNet mean and standard "
                  "deviation"):
        print(f"Transform used: {eval_transform.transforms[0]} -> {eval_transform.transforms[1]}")
        print(f"ImageNet mean (R,G,B) = {IMAGENET_MEAN}   std = {IMAGENET_STD}\n")
        same = True
        for s in ctx["samples"]:
            t01 = to_tensor(s["blurred"])
            tn = eval_transform(s["blurred"])
            s["t01"], s["tensor"] = t01, tn
            same &= torch.equal(tn, dataset[s["idx"]][0])
            m0, m1 = t01.mean(dim=(1, 2)).tolist(), tn.mean(dim=(1, 2)).tolist()
            print(f"  #{s['id']} {s['crop']:<8} tensor {tuple(tn.shape)} {str(tn.dtype)[6:]}  "
                  f"range [{t01.min():.2f},{t01.max():.2f}] -> [{tn.min():+.2f},{tn.max():+.2f}]  "
                  f"channel means ({m0[0]:.2f},{m0[1]:.2f},{m0[2]:.2f}) -> ({m1[0]:+.2f},{m1[1]:+.2f},{m1[2]:+.2f})")
        print()
        rec.check("normalized tensor is identical to what the dataset hands to the models", same)

        n = len(ctx["samples"])
        fig = plt.figure(figsize=(3.0 * n, 7.2))
        grid = fig.add_gridspec(2, n, height_ratios=[1, 0.9])
        for col, s in enumerate(ctx["samples"]):
            ax = fig.add_subplot(grid[0, col])
            t = s["tensor"]
            shown = ((t - t.amin(dim=(1, 2), keepdim=True)) /
                     (t.amax(dim=(1, 2), keepdim=True) - t.amin(dim=(1, 2), keepdim=True))).permute(1, 2, 0)
            ax.imshow(shown.numpy())
            ax.set_title(f"{sample_title(s)}\nnormalized tensor\n(rescaled for display)", fontsize=9)
            ax.axis("off")
        s = ctx["samples"][3]  # field photo: no plain background, so the histogram shows the leaf colours
        for k, (key, label) in enumerate((("t01", "before: pixel values / 255 (0 to 1)"),
                                          ("tensor", "after ImageNet normalization"))):
            ax = fig.add_subplot(grid[1, k * (n // 2):(k + 1) * (n // 2)])
            for c, color in enumerate(("#d62728", "#2ca02c", "#1f77b4")):
                ax.hist(s[key][c].flatten().numpy(), bins=60, color=color, alpha=0.5, label="RGB"[c])
            ax.set_title(f"sample #{s['id']}, {label}", fontsize=9)
            ax.set_xlabel("channel value")
            ax.legend(fontsize=8)
        fig.suptitle("M1.5 ImageNet normalization: (value - mean) / std per colour channel", fontsize=11)
        rec.figure(fig, "normalization")


def m1_split(rec, ctx):
    from src.module1_preprocessing import preprocessing as pre
    from src.module2_training.evaluate import CV_SEED, CV_VAL_FRACTION, N_FOLDS, cv_splits
    from sklearn.model_selection import train_test_split

    dataset = ctx["dataset"]
    with rec.step("M1.6", "80/10/10 split and stratified 5-fold split",
                  "The processed images are then simultaneously partitioned into an 80/10/10 dataset split and "
                  "a stratified 5-fold split. This marks the end of Module 1."):
        train, val, test = pre.split_indices(len(dataset))
        print(f"80/10/10 split of {len(dataset):,} images, seed {pre.SPLIT_SEED}:")
        print(f"  train {len(train):,} | validation {len(val):,} | test {len(test):,}")
        rec.check("split is identical to the one used for training and the holdout test",
                  (train, val, test) == (pre.train_indices, pre.val_indices, pre.test_indices))
        rec.check("test-set fingerprint matches the one recorded for every thesis result",
                  pre.fingerprint(test) == pre.EXPECTED_TEST_FINGERPRINT, pre.fingerprint(test)[:16] + "…")

        table = {}
        print(f"\n  {'crop':<8} {'train (H/D)':<20} {'validation (H/D)':<18} {'test (H/D)':<18}")
        for crop in CROP_ORDER:
            row = []
            for name, idx in (("train", train), ("val", val), ("test", test)):
                t = [dataset.targets[i] for i in idx if dataset.crops[i] == crop]
                table[(crop, name)] = (t.count(0), t.count(1))
                row.append(f"{len(t):>5,} ({t.count(0)}/{t.count(1)})")
            print(f"  {crop:<8} {row[0]:<20} {row[1]:<18} {row[2]:<18}")
        test_t = [dataset.targets[i] for i in test]
        print(f"  test total: {len(test):,} ({test_t.count(0)} healthy / {test_t.count(1)} diseased)")
        rec.check("test set per crop matches Table IV.2 (rice 958, corn 438, coconut 1,075; 503 H / 1,968 D)",
                  [sum(table[(c, "test")]) for c in CROP_ORDER] == [958, 438, 1075]
                  and (test_t.count(0), test_t.count(1)) == (503, 1968))

        targets, splits = cv_splits(N_FOLDS)
        print(f"\nStratified {N_FOLDS}-fold split (seed {CV_SEED}), each fold's training part split again "
              f"{1 - CV_VAL_FRACTION:.0%}/{CV_VAL_FRACTION:.0%} for early stopping:")
        print(f"  {'fold':<5} {'train':>7} {'validation':>11} {'held out':>9}  held-out diseased share")
        fold_rows = []
        for k, (train_val_idx, held_idx) in enumerate(splits, 1):
            tr, va = train_test_split(train_val_idx, test_size=CV_VAL_FRACTION,
                                      stratify=targets[train_val_idx], random_state=CV_SEED)
            share = targets[held_idx].mean()
            fold_rows.append((k, (targets[held_idx] == 0).sum(), (targets[held_idx] == 1).sum()))
            print(f"  {k:<5} {len(tr):>7,} {len(va):>11,} {len(held_idx):>9,}  {share:.4f}")
        saved_fold = read_json(os.path.join(FINAL_DIR, "cv_folds", "mobilenetv2_fold1.json"))
        tr, va = train_test_split(splits[0][0], test_size=CV_VAL_FRACTION, stratify=targets[splits[0][0]],
                                  random_state=CV_SEED)
        rec.check("fold sizes match the saved cross-validation runs",
                  (len(tr), len(va), len(splits[0][1])) ==
                  (saved_fold["n_train"], saved_fold["n_val"], saved_fold["n_held_out"]),
                  f"{saved_fold['n_train']:,}/{saved_fold['n_val']:,}/{saved_fold['n_held_out']:,}")

        print("\nWhere the sample images went:")
        held_out_fold = {i: k for k, (_, held) in enumerate(splits, 1) for i in held}
        for s in ctx["samples"]:
            where = "test" if s["idx"] in set(test) else ("validation" if s["idx"] in set(val) else "train")
            print(f"  #{s['id']} {s['crop']:<8} 80/10/10: {where:<10}  5-fold: held out in fold {held_out_fold[s['idx']]}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
        x = np.arange(len(CROP_ORDER))
        bottom = np.zeros(len(CROP_ORDER))
        for name, color in (("train", "#4c72b0"), ("val", "#dd8452"), ("test", "#55a868")):
            vals = np.array([sum(table[(c, name)]) for c in CROP_ORDER])
            ax1.bar(x, vals, bottom=bottom, color=color, label={"val": "validation"}.get(name, name))
            for xi, v, b in zip(x, vals, bottom):
                ax1.text(xi, b + v / 2, f"{v:,}", ha="center", va="center", fontsize=8, color="white")
            bottom += vals
        ax1.set_xticks(x, CROP_ORDER)
        ax1.set_ylabel("images")
        ax1.set_title("80/10/10 split per crop (seed 42)", fontsize=10)
        ax1.legend()
        ks = [r[0] for r in fold_rows]
        ax2.bar(ks, [r[1] for r in fold_rows], color=CLASS_COLORS[0], label="healthy")
        ax2.bar(ks, [r[2] for r in fold_rows], bottom=[r[1] for r in fold_rows], color=CLASS_COLORS[1],
                label="diseased")
        for k, h, d in fold_rows:
            ax2.text(k, h + d + 40, f"{h + d:,}\n({h}/{d})", ha="center", fontsize=8)
        ax2.set_ylim(0, max(h + d for _, h, d in fold_rows) * 1.18)
        ax2.set_xlabel("fold")
        ax2.set_ylabel("held-out images")
        ax2.set_title("Stratified 5-fold split: held-out part of each fold (healthy/diseased)", fontsize=10)
        ax2.legend(loc="lower right")
        fig.suptitle("M1.6 data partitions (end of Module 1)", fontsize=11)
        rec.figure(fig, "splits")


# ---------------------------------------------------------------------------
# Module 2
# ---------------------------------------------------------------------------

def m2_augmentation(rec, ctx):
    from src.module1_preprocessing import preprocessing as pre
    from src.module1_preprocessing.transforms import eval_transform, train_augment_transform

    with rec.step("M2.1", "Training-only augmentation",
                  "For the 80% training dataset, training-only augmentation is applied (flips, rotation up to "
                  "±15°, and color jitter)"):
        print("Augmentation transform (training split only):")
        for t in train_augment_transform.transforms:
            print(f"  {t}")
        rec.check("training split uses the augmentation transform",
                  pre.train_dataset(augment=True).dataset.transform is train_augment_transform)
        rec.check("validation and test splits use the plain transform (no augmentation)",
                  pre.val_dataset.dataset.transform is eval_transform
                  and pre.test_dataset.dataset.transform is eval_transform)
        s = ctx["samples"][1]
        base = ctx["dataset"].load_base_image(s["idx"])
        rec.check("plain transform is deterministic (same input -> same tensor)",
                  torch.equal(eval_transform(base), eval_transform(base)))
        torch.manual_seed(0)
        augmented = [train_augment_transform(base) for _ in range(8)]
        print(f"\nSample #{s['id']} ({s['crop']}) drawn 8 times through the augmentation: "
              f"each epoch the model sees a different random variant.")

        fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.8))
        axes = axes.flatten()
        axes[0].imshow(denormalize(eval_transform(base)))
        axes[0].set_title("input (no augmentation)", fontsize=9, color="#4c72b0")
        for k, t in enumerate(augmented, 1):
            axes[k].imshow(denormalize(t))
            axes[k].set_title(f"random augmentation {k}", fontsize=9)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"M2.1 training-only augmentation of sample #{s['id']} ({s['crop']}):\n"
                     "flips, rotation up to ±15°, brightness/contrast/saturation jitter", fontsize=10)
        rec.figure(fig, "augmentation")


def m2_training_live(rec, ctx, args):
    from torch.utils.data import Subset
    from src.module1_preprocessing import preprocessing as pre
    from src.module2_training.run_utils import set_seed
    from src.module2_training.train_all import (
        CONFIGS, EARLY_STOPPING_PATIENCE, MODEL_BUILDERS, TARGET_VAL_ACCURACY, build_training_components, recipe,
        save_convergence_plot)
    from src.module2_training.trainer import ModelTrainer

    with rec.step("M2.2", "Fine-tuning loop (live, short demonstration run)",
                  "each model is fine-tuned with the configuration chosen beforehand on validation data (AdamW, "
                  "learning-rate scheduler, early stopping). For the 10% validation dataset, the validation loss "
                  "is computed after every epoch."):
        print("[NOTE] Demonstration run: the real recipe (configuration C) on a random subset of the training and")
        print(f"       validation splits for {args.mini_epochs} epochs, so the loop can be watched in about a "
              "minute. The full runs")
        print("       (all 19,762 training images, up to 25 epochs) are shown from their logs in M2.3.\n")
        print("Recipe (src/module2_training/train_all.py, configuration C):")
        for k, v in recipe("C").items():
            print(f"  {k}: {v}")
        rng = np.random.default_rng(42)
        train_sub = sorted(rng.choice(pre.train_indices, args.mini_train, replace=False).tolist())
        val_sub = sorted(rng.choice(pre.val_indices, args.mini_val, replace=False).tolist())
        print(f"\nSubset: {len(train_sub)} training images (augmented) | {len(val_sub)} validation images")
        print(f"Class weights from the full training split (healthy, diseased): "
              f"{[round(w, 4) for w in pre.class_weights.tolist()]}\n")

        device = ctx["device"]
        train_loader = pre.make_loader(Subset(pre.train_augmented_dataset, train_sub), shuffle=True, num_workers=0)
        val_loader = pre.make_loader(Subset(pre.full_dataset, val_sub), shuffle=False, num_workers=0)
        set_seed(42)
        model = MODEL_BUILDERS[args.mini_model]()
        criterion, optimizer, scheduler = build_training_components(model, pre.class_weights.to(device), CONFIGS["C"])
        print(f"Model: {PRETTY[args.mini_model]} (ImageNet-pretrained, binary head) | optimizer: "
              f"{type(optimizer).__name__} | scheduler: {type(scheduler).__name__}")
        with tempfile.TemporaryDirectory() as tmp:
            trainer = ModelTrainer(model=model, train_loader=train_loader, val_loader=val_loader,
                                   criterion=criterion, optimizer=optimizer, scheduler=scheduler,
                                   epochs=args.mini_epochs, patience=EARLY_STOPPING_PATIENCE, save_dir=tmp,
                                   model_name=f"{args.mini_model}_walkthrough",
                                   target_val_accuracy=TARGET_VAL_ACCURACY)
            history = trainer.train()
            size = os.path.getsize(trainer.best_model_path) / 1024 ** 2
        print(f"Lowest-validation-loss checkpoint was written ({size:.2f} MB; discarded after this demo, the "
              f"thesis checkpoints are untouched).")
        tmp_plot_dir = tempfile.mkdtemp()
        try:
            plot = save_convergence_plot(f"{PRETTY[args.mini_model]} (demonstration run)", history, tmp_plot_dir)
            rec.adopt(plot, "demo_run_convergence", made_by="train_all.save_convergence_plot")
        finally:
            shutil.rmtree(tmp_plot_dir, ignore_errors=True)
        del trainer, model, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()


def lr_cuts(history):
    lrs = history["lr"]
    return [(e + 1, lrs[e]) for e in range(1, len(lrs)) if lrs[e] != lrs[e - 1]]


def m2_training_saved(rec, ctx):
    from src.module1_preprocessing.preprocessing import sha256_file
    from src.module2_training.train_all import load_histories

    with rec.step("M2.3", "Full fine-tuning runs, seed 42 (saved logs)",
                  "each model is fine-tuned ... It drives the learning-rate cuts and early stopping, and the "
                  "checkpoint with the lowest validation loss is kept."):
        histories = load_histories(CHECKPOINT_TAG)
        ctx["histories"] = histories
        manifest_sha = sha256_file(os.path.join(REPO_ROOT, "datasets", "manifest.csv"))
        for name in MODELS:
            h = histories[name]
            run = read_json(os.path.join(RUNS_DIR, CHECKPOINT_TAG, "train", f"{name}_run.json"))
            best = h["best_epoch"]
            print(f"{PRETTY[name]}: trained {run['started']} -> {run['finished']} "
                  f"({h['train_seconds'] / 60:.1f} min), git commit {run['provenance']['git_commit'][:7]}")
            print(f"  epochs run {len(h['val_loss'])}/{run['recipe']['max_epochs']} ({h['stopped_by']}) | best epoch "
                  f"{best}: val loss {h['best_val_loss']:.4f}, val acc {h['val_acc'][best - 1]:.4f} | first epoch "
                  f">= 95% val acc: {h['target_pass_epoch']}")
            cuts = ", ".join(f"epoch {e}: {lr:.0e}" for e, lr in lr_cuts(h))
            print(f"  learning-rate cuts (ReduceLROnPlateau): {cuts or 'none'}")
            print(f"  checkpoint kept: saved_models/{CHECKPOINT_TAG}/{name}_best.pth")
            rec.check(f"{PRETTY[name]} run used today's manifest.csv",
                      run["provenance"]["manifest_sha256"] == manifest_sha)
        for name in MODELS:
            rec.adopt(os.path.join(RUNS_DIR, CHECKPOINT_TAG, "train", f"{name}_convergence.png"),
                      f"{name}_convergence_seed42")


def m2_cv(rec, ctx):
    with rec.step("M2.4", "5-fold cross-validation, model retrained per fold (saved logs)",
                  "For the previous stratified 5-fold split, a 5-fold cross validation procedure occurs, where the "
                  "model is retrained per fold."):
        payload = ctx["payload"]
        results = {}
        print(f"  {'model':<12} " + " ".join(f"{'F' + str(k):>7}" for k in range(1, 6)) + "   mean ± SD     macro-F1")
        for name in MODELS:
            folds = [read_json(os.path.join(FINAL_DIR, "cv_folds", f"{name}_fold{k}.json")) for k in range(1, 6)]
            acc = [f["accuracy"] for f in folds]
            f1 = [f["f1"] for f in folds]
            results[name] = acc
            print(f"  {PRETTY[name]:<12} " + " ".join(f"{a:7.2%}" for a in acc) +
                  f"   {np.mean(acc):.2%} ± {np.std(acc, ddof=1):.2%}   {np.mean(f1):.3f} ± {np.std(f1, ddof=1):.3f}")
            print(f"  {'':<12} " + " ".join(f"{len(f['history']['val_loss']):>4} ep" for f in folds) +
                  "   (epochs each fold trained before early stopping / cap)")
            rec.check(f"{PRETTY[name]} fold accuracies equal the Module 3 input",
                      np.allclose(acc, payload["arrays"]["cv_accuracy"][name]))

        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for name, marker in zip(MODELS, ("o", "s", "^")):
            ax.plot(range(1, 6), np.array(results[name]) * 100, marker=marker, label=PRETTY[name])
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("fold")
        ax.set_ylabel("held-out accuracy (%)")
        ax.set_title("M2.4 5-fold cross-validation: held-out accuracy per fold (configuration C)", fontsize=10)
        ax.legend()
        ax.grid(alpha=0.3)
        rec.figure(fig, "cv_folds")


def m2_gates_training(rec, ctx):
    from src.module1_preprocessing import preprocessing as pre
    from src.module2_training import gates

    with rec.step("M2.5", "Sanity gates G1-G4 (recomputed now from the training histories)",
                  "The fine-tuned models then pass through the sanity gates G1-G4."):
        val_targets = [pre.full_dataset.targets[i] for i in pre.val_indices]
        all_same = True
        for name in MODELS:
            h = ctx["histories"][name]
            result = gates.training_gates(h, val_targets, max_epochs=25)
            gates.print_gates(PRETTY[name], result)
            all_same &= result == h["gates"]
            print()
        rec.check("recomputed gates equal the ones recorded when the models were trained", all_same)
        rec.check("no blocking gate failed", not any(
            gates.failed_blocking(gates.training_gates(ctx["histories"][n], val_targets, 25)) for n in MODELS))


def m2_seeds(rec, ctx):
    from src.module1_preprocessing import preprocessing as pre
    from src.module2_training import gates
    from src.module2_training.train_all import load_histories

    with rec.step("M2.6", "Retraining with two extra seeds (43, 44) (saved logs)",
                  "Models that pass are retrained with two extra seeds"):
        val_targets = [pre.full_dataset.targets[i] for i in pre.val_indices]
        print(f"  {'model':<12} {'seed':<5} {'run':<10} {'epochs':>6} {'best val loss':>14} {'gates G1-G4':>12} "
              f"{'holdout acc':>12}")
        for name in MODELS:
            reps = ctx["payload"]["models"][name]["seed_replicates"]
            for (seed, tag), acc in zip(SEED_RUNS.items(), reps["accuracy"]):
                h = load_histories(tag)[name]
                failed = gates.failed_blocking(gates.training_gates(h, val_targets, 25))
                print(f"  {PRETTY[name]:<12} {seed:<5} {tag:<10} {len(h['val_loss']):>6} {h['best_val_loss']:>14.4f} "
                      f"{'pass' if not failed else 'FAIL ' + ','.join(failed):>12} {acc:>12.2%}")
            print(f"  {'':<12} mean ± SD holdout accuracy over seeds: "
                  f"{reps['accuracy_mean']:.2%} ± {reps['accuracy_std']:.2%}\n")
        print("Note: Table IV.7. Seeds change only the training randomness; the data split stays seed 42.")


def m2_profile(rec, ctx):
    from src.module2_training.evaluate import (
        CPU_THREADS, LATENCY_RUNS, LATENCY_WARMUP, count_flops, load_saved_model, measure_latency)

    with rec.step("M2.7", "Model profile: parameters, file size, FLOPs, CPU/GPU latency",
                  "profiled (parameters, file size, FLOPs, GPU and CPU latency)"):
        payload = ctx["payload"]
        # Same images and settings as the thesis measurement (evaluate.py), but one pass instead of two
        # passes x three repeats.
        samples_cpu = [ctx["dataset"][i][0].unsqueeze(0) for i in ctx["test_indices"][:LATENCY_RUNS]]
        print(f"Latency settings (evaluate.py): batch size 1, {LATENCY_WARMUP}-image warm-up, the first "
              f"{LATENCY_RUNS} test images, CPU with {CPU_THREADS} threads\n")
        threads = torch.get_num_threads()
        torch.set_num_threads(CPU_THREADS)
        rows = {}
        try:
            for name in MODELS:
                model, path = load_saved_model(name, torch.device("cpu"), CHECKPOINT_TAG)
                params = int(sum(p.numel() for p in model.parameters()))
                size_mb = os.path.getsize(path) / 1024 ** 2
                flops = count_flops(model, samples_cpu[0])
                cpu = float(np.mean(measure_latency(model, samples_cpu, torch.device("cpu"), LATENCY_WARMUP)))
                gpu = None
                if ctx["device"].type == "cuda":
                    model = model.to(ctx["device"])
                    samples_gpu = [x.to(ctx["device"]) for x in samples_cpu]
                    gpu = float(np.mean(measure_latency(model, samples_gpu, ctx["device"], LATENCY_WARMUP)))
                rows[name] = (params, size_mb, flops, cpu, gpu)
                del model
                if ctx["device"].type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            torch.set_num_threads(threads)

        print("Measured now (seed-42 checkpoints):")
        print(f"  {'model':<12} {'parameters':>12} {'file size':>10} {'GFLOPs':>8} {'CPU ms*':>8} {'GPU ms*':>8}")
        for name, (params, size_mb, flops, cpu, gpu) in rows.items():
            print(f"  {PRETTY[name]:<12} {params:>12,} {size_mb:>8.2f}MB {flops / 1e9:>8.3f} {cpu:>8.2f} "
                  f"{(f'{gpu:.3f}' if gpu else 'n/a'):>8}")
        print("Thesis values (Table IV.1, full measurement):")
        for name in MODELS:
            p = payload["models"][name]["profile"]
            print(f"  {PRETTY[name]:<12} {p['params']:>12,} {p['size_mb']:>8.2f}MB {p['flops'] / 1e9:>8.3f} "
                  f"{p['cpu_latency_ms_mean']:>8.2f} {p['latency_ms_mean']:>8.3f}")
        print("* One pass, measured now. The thesis values are the mean of two passes (and the median of three")
        print("  repeats on the GPU) on an idle laptop, so live latency varies with whatever else is running;")
        print("  parameters, file size and FLOPs do not vary and must match exactly.")
        for name, (params, size_mb, flops, _, _) in rows.items():
            p = payload["models"][name]["profile"]
            rec.check(f"{PRETTY[name]} parameters, file size and FLOPs equal the thesis values",
                      (params, round(size_mb, 6), flops) == (p["params"], round(p["size_mb"], 6), p["flops"]))

        def order(values):
            return [PRETTY[n] for n in sorted(values, key=values.get)]

        live_cpu, thesis_cpu = order({n: r[3] for n, r in rows.items()}), order(
            {n: payload["models"][n]["profile"]["cpu_latency_ms_mean"] for n in MODELS})
        rec.check("CPU latency ranking matches the thesis", live_cpu == thesis_cpu, " < ".join(live_cpu))
        if all(r[4] for r in rows.values()):
            live_gpu, thesis_gpu = order({n: r[4] for n, r in rows.items()}), order(
                {n: payload["models"][n]["profile"]["latency_ms_mean"] for n in MODELS})
            rec.check("GPU latency ranking matches the thesis", live_gpu == thesis_gpu, " < ".join(live_gpu))


def m2_holdout(rec, ctx, args):
    from torch.utils.data import Subset  # noqa: F401
    from src.module1_preprocessing import preprocessing as pre
    from src.module2_training import gates
    from src.module2_training.evaluate import (
        compute_metrics, load_saved_model, per_crop_breakdown, predict, save_confusion_matrix_plot, wilson_ci)

    mode = args.holdout
    if mode == "auto":
        mode = "live" if ctx["device"].type == "cuda" else "saved"
    with rec.step("M2.8", "Holdout test on the 10% test set, gates G5-G6",
                  "evaluated once on the holdout test set (metrics and Wilson CI, overall and per crop), where "
                  "gates G5 and G6 are checked. This marks the end of Module 2."):
        print(f"Test set: {len(pre.test_indices):,} images. Mode: "
              + ("re-running the seed-42 checkpoints on every test image now" if mode == "live"
                 else "predictions read from the saved holdout run (use --holdout live to re-run)") + "\n")
        crops = np.array([pre.full_dataset.crops[i] for i in pre.test_indices])
        loader = pre.make_loader(pre.test_dataset, shuffle=False, num_workers=0)
        ctx["holdout"] = {}
        cm_dir = tempfile.mkdtemp()
        try:
            for name in MODELS:
                saved = read_json(os.path.join(FINAL_DIR, "holdout", f"{name}.json"))
                if mode == "live":
                    model, _ = load_saved_model(name, ctx["device"], CHECKPOINT_TAG)
                    y_true, y_pred = predict(model, loader, ctx["device"])
                    del model
                    if ctx["device"].type == "cuda":
                        torch.cuda.empty_cache()
                else:
                    y_true = np.array(saved["predictions"]["y_true"])
                    y_pred = np.array(saved["predictions"]["y_pred"])
                ctx["holdout"][name] = (y_true, y_pred)
                m = compute_metrics(y_true, y_pred)
                ci = wilson_ci(int((y_true == y_pred).sum()), len(y_true))
                pc = m["per_class"]
                print(f"{PRETTY[name]}")
                print(f"  accuracy {m['accuracy']:.2%} [95% Wilson CI {ci['low']:.2%}, {ci['high']:.2%}] | "
                      f"sensitivity {pc['recall'][1]:.2%} | specificity {pc['recall'][0]:.2%} | "
                      f"precision {pc['precision'][1]:.2%} | F1 {pc['f1'][1]:.2%} | macro-F1 {m['f1']:.3f}")
                (tn, fp), (fn, tp) = m["confusion_matrix"]
                print(f"  confusion matrix: healthy->healthy {tn}, healthy->diseased {fp}, "
                      f"diseased->healthy {fn}, diseased->diseased {tp}")
                for crop, row in sorted(per_crop_breakdown(y_true, y_pred, crops).items(),
                                        key=lambda kv: CROP_ORDER.index(kv[0])):
                    print(f"  {crop:<8} n={row['n']:>5,}  accuracy {row['accuracy']:.2%}  (healthy recall "
                          f"{row['healthy_recall']:.2%} of {row['n_healthy']}, diseased recall "
                          f"{row['diseased_recall']:.2%})")
                gates.print_gates(PRETTY[name], gates.holdout_gates(
                    y_true.tolist(), y_pred.tolist(), pre.test_fingerprint, pre.EXPECTED_TEST_FINGERPRINT))
                if mode == "live":
                    rec.check(f"{PRETTY[name]} predictions identical to the saved holdout run (all 2,471 images)",
                              y_pred.tolist() == saved["predictions"]["y_pred"],
                              f"{int((y_pred != np.array(saved['predictions']['y_pred'])).sum())} differ")
                save_confusion_matrix_plot(m["confusion_matrix"], pre.full_dataset.classes, name, cm_dir)
                print()
            for name in MODELS:
                rec.adopt(os.path.join(cm_dir, f"{name}_confusion_matrix.png"), f"{name}_confusion_matrix",
                          made_by="evaluate.save_confusion_matrix_plot")
        finally:
            shutil.rmtree(cm_dir, ignore_errors=True)

        print("\nSample images through the three models:")
        probs = {}
        for name in MODELS:
            model, _ = load_saved_model(name, ctx["device"], CHECKPOINT_TAG)
            with torch.inference_mode():
                batch = torch.stack([s["tensor"] for s in ctx["samples"]]).to(ctx["device"])
                probs[name] = torch.softmax(model(batch), dim=1)[:, 1].cpu().numpy()
            del model
        for k, s in enumerate(ctx["samples"]):
            preds = "  ".join(f"{PRETTY[n]}: {'diseased' if probs[n][k] >= 0.5 else 'healthy'} "
                              f"({max(probs[n][k], 1 - probs[n][k]):.1%})" for n in MODELS)
            print(f"  #{s['id']} {s['crop']:<8} true {'diseased' if s['binary'] else 'healthy':<9} {preds}")

        n = len(ctx["samples"])
        fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 4.6))
        for k, (ax, s) in enumerate(zip(axes, ctx["samples"])):
            ax.imshow(s["blurred"])
            ax.axis("off")
            truth = "diseased" if s["binary"] else "healthy"
            ax.set_title(f"{sample_title(s)}\ntrue: {truth}", fontsize=9, color=CLASS_COLORS[s["binary"]])
            lines = []
            for name in MODELS:
                p = probs[name][k]
                pred = int(p >= 0.5)
                lines.append(f"{PRETTY[name]}: {'diseased' if pred else 'healthy'} {max(p, 1 - p):.1%}"
                             + ("" if pred == s["binary"] else "  ✗"))
            ax.text(0.5, -0.04, "\n".join(lines), transform=ax.transAxes, ha="center", va="top", fontsize=8,
                    family="DejaVu Sans Mono")
        fig.suptitle("M2.8 holdout: sample test images classified by the three fine-tuned models "
                     "(prediction and confidence)", fontsize=11)
        rec.figure(fig, "sample_predictions")


# ---------------------------------------------------------------------------
# Module 3
# ---------------------------------------------------------------------------

def m3_input(rec, ctx):
    with rec.step("M3.0", "Module 3 input: Module 2's results (performance_metrics.json)",
                  "The calculated metrics data from Module 2 are used as input for Module 3"):
        arrays = ctx["payload"]["arrays"]
        print("outputs/runs/final/performance_metrics.json")
        for key, label in (("cv_accuracy", "5-fold CV accuracy"), ("cv_f1", "5-fold CV macro-F1"),
                           ("latency_ms", "per-image GPU latency (ms)"), ("cpu_latency_ms", "per-image CPU latency (ms)"),
                           ("y_pred", "holdout predictions")):
            sizes = ", ".join(f"{PRETTY[m]} {len(v)}" for m, v in arrays[key].items())
            print(f"  {label:<30} values per model: {sizes}")
        for name in MODELS:
            p = ctx["payload"]["models"][name]["profile"]
            print(f"  profile {PRETTY[name]:<12} params {p['params']:,} | size {p['size_mb']:.2f} MB | "
                  f"FLOPs {p['flops']:,}")
        if ctx.get("holdout"):
            rec.check("holdout predictions in Module 3's input equal the predictions from M2.8",
                      all(arrays["y_pred"][m] == ctx["holdout"][m][1].tolist()
                          and arrays["y_true"][m] == ctx["holdout"][m][0].tolist() for m in MODELS))


def _flow_figure(results):
    row_h = 1.25
    fig, ax = plt.subplots(figsize=(16, row_h * len(results) + 0.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, row_h * len(results))
    ax.axis("off")
    xs = (0.9, 3.6, 7.6, 11.6, 14.9)       # box centres (inches)
    half = (0.75, 1.5, 1.75, 1.25, 0.7)    # box half-widths, so arrows run between box edges
    for row, (metric, res) in enumerate(results.items()):
        y = row_h * (len(results) - row) - row_h / 2
        normal = res["normality"]["overall_normal"]
        ps = "/".join(f"{v['p_value']:.2f}" if v["p_value"] >= 0.01 else f"{v['p_value']:.1e}"
                      for v in res["normality"]["per_model"].values())
        test = res["test"]
        if res["branch"] == "parametric":
            t = f"RM-ANOVA (Greenhouse-Geisser)\nF = {test['f_statistic']:.2f}, p = {test['p_value']:.2f}\nGG p = {test['p_value_gg']:.2f}"
            sig = test["significant_gg"]
            post = "Tukey HSD + paired t (Holm)" if sig else "post-hoc not run\n(not significant)"
        else:
            t = f"Friedman\nχ² = {test['statistic']:.1f}, p = {test['p_value']:.2g}"
            sig = test["significant"]
            post = ("Nemenyi: all pairs differ" if sig and all(p < 0.05 for p in test["nemenyi"].values())
                    else ("Nemenyi post-hoc" if sig else "post-hoc not run\n(not significant)"))
        boxes = (
            (metric.replace("_", " "), "#e8eaf6"),
            (f"Shapiro-Wilk\np = {ps}\n→ {'normal' if normal else 'not normal'}", "#fff3e0"),
            (t + f"\n→ {'significant' if sig else 'not significant'}", "#e3f2fd" if normal else "#fce4ec"),
            (post, "#e8f5e9" if sig else "#f5f5f5"),
            ("Model\ncomparison", "#ede7f6"),
        )
        for k, ((text, color), x) in enumerate(zip(boxes, xs)):
            ax.text(x, y, text, ha="center", va="center", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.45", fc=color, ec="#555"))
            if k:
                ax.annotate("", xy=(x - half[k] - 0.1, y), xytext=(xs[k - 1] + half[k - 1] + 0.1, y),
                            arrowprops=dict(arrowstyle="->", color="#555"))
    fig.suptitle("M3.1 path each repeated measure took through Module 3 (computed now; Shapiro-Wilk p for "
                 "MobileNetV2/ResNet18/VGG16)", fontsize=11)
    return fig


def m3_branches(rec, ctx):
    from src.module3_statistics import run_all

    with rec.step("M3.1", "Normality test -> ANOVA or Friedman -> post-hoc",
                  "the 5-fold cross-validation results (accuracy and macro-F1) and the per-image GPU and CPU "
                  "latencies are each tested with the Shapiro-Wilk test ..."):
        arrays = ctx["payload"]["arrays"]
        metrics = run_all.METRICS + ("cpu_latency_ms",)
        results = {}
        for metric in metrics:
            res = run_all.run_metric_pipeline(arrays, metric)
            results[metric] = res
            print(f"{metric}")
            for model, v in res["normality"]["per_model"].items():
                print(f"  Shapiro-Wilk {PRETTY[model]:<12} W = {v['statistic']:.3f}  p = {v['p_value']:.3g}  "
                      f"{'normal' if v['is_normal'] else 'NOT normal'}")
            test = res["test"]
            if res["branch"] == "parametric":
                print(f"  -> all normal: repeated-measures ANOVA  F = {test['f_statistic']:.3f}, p = {test['p_value']:.3f}; "
                      f"Greenhouse-Geisser ε = {test['gg_epsilon']:.3f}, corrected p = {test['p_value_gg']:.3f}")
                print("  -> " + ("significant: Tukey HSD and paired t-tests (Holm)" if test["significant_gg"]
                                 else "not significant: Tukey HSD and paired t-tests are not run; output to model comparison"))
            else:
                print(f"  -> not normal: Friedman  χ² = {test['statistic']:.2f}, p = {test['p_value']:.3g}")
                if test["significant"]:
                    for pair, p in test["nemenyi"].items():
                        a, b = pair.split("|")
                        shown = f"{p:.3g}" if p > 0 else "< 1e-16 (below floating-point precision)"
                        print(f"     Nemenyi {PRETTY[a]} vs {PRETTY[b]}: p = {shown}")
                else:
                    print("  -> not significant: Nemenyi not run")
            print()
        saved = read_json(os.path.join(FINAL_DIR, "statistical_reports", "results.json"))["metric_results"]
        rec.check("normality, branch and test results equal the saved Module 3 results",
                  json.dumps(results, sort_keys=True, default=str) ==
                  json.dumps({m: saved[m] for m in metrics}, sort_keys=True, default=str))
        rec.figure(_flow_figure(results), "decision_paths")


def m3_pearson(rec, ctx):
    from src.module3_statistics.correlation_tests import format_correlations

    with rec.step("M3.2", "Pearson correlation (n = 3, descriptive)",
                  "the model profile is also used to perform a Pearson Correlation Coefficient test (n=3)"):
        rows = format_correlations(ctx["payload"]["correlations"])
        for r in rows:
            print(f"  {r['x']:<8} vs {r['y']:<11} r = {r['r']:+.3f}   p = {r['p_value']:.3f}   n = {r['n']}")
        print("Note: three models only, so r is reported as descriptive and carries no inferential weight.")


def m3_hypotheses(rec, ctx):
    from src.module3_statistics import run_all

    with rec.step("M3.3", "Hypothesis decisions H01 and H02",
                  "the model profile, along with the holdout test results, is used to determine the null "
                  "hypothesis decisions"):
        h01 = run_all.evaluate_h01(ctx["payload"])
        print("H01: MobileNetV2 does not reach acceptable performance (threshold 95% accuracy)")
        print(f"  holdout accuracy {h01['test_accuracy']:.2%}, 95% Wilson CI [{h01['wilson_ci'][0]:.2%}, "
              f"{h01['wilson_ci'][1]:.2%}] (whole interval above 95%: {h01['wilson_ci'][0] > 0.95})")
        print(f"  5-fold CV {h01['cv_accuracy_mean']:.2%} ± {h01['cv_accuracy_std']:.2%}")
        print(f"  -> decision: {'reject H01' if h01['reject_null'] else 'fail to reject H01'}: {h01['verdict']}\n")
        h02 = run_all.evaluate_h02(ctx["payload"])
        print("H02: MobileNetV2 is not lighter than ResNet18 and VGG16 (parameters, file size, FLOPs)")
        for other, comp in h02["comparisons"].items():
            for measure, v in comp.items():
                a, b = v["mobilenetv2"], v[other]
                fmt = (lambda x: f"{x:,.2f}") if measure == "size_mb" else (lambda x: f"{x:,}")
                print(f"  {measure:<8} MobileNetV2 {fmt(a):>15} vs {PRETTY[other]:<9} {fmt(b):>15}  "
                      f"({b / a:.1f}x)  lighter: {v['lighter']}")
        print(f"  -> decision: {'reject H02' if h02['reject_null'] else 'fail to reject H02'}: {h02['verdict']}")
        rec.check("H01 rejected in favour of H11 and H02 rejected in favour of H12 (Section D)",
                  h01["reject_null"] and h02["reject_null"])


def m3_mcnemar(rec, ctx):
    from src.module3_statistics.holdout_tests import run_mcnemar

    with rec.step("M3.4", "Exact McNemar test on the paired holdout predictions (Holm-corrected)",
                  "the holdout test results are utilized to perform a McNemar test to analyze paired, "
                  "categorical data with a binary outcome"):
        res = run_mcnemar(ctx["payload"]["arrays"])
        print(f"  n = {res['n_images']:,} paired test images")
        print(f"  {'pair':<26} {'only first correct':>19} {'only second correct':>20} {'p':>7} {'Holm p':>7}")
        for p in res["pairs"]:
            print(f"  {PRETTY[p['model_a']] + ' vs ' + PRETTY[p['model_b']]:<26} {p['only_a_correct']:>19} "
                  f"{p['only_b_correct']:>20} {p['p_value']:>7.2f} {p['p_holm']:>7.2f}"
                  f"  {'significant' if p['reject'] else 'not significant'}")
        rec.check("McNemar counts match Table IV.9 (18/18, 29/16, 27/14)",
                  [(p["only_a_correct"], p["only_b_correct"]) for p in res["pairs"]] == [(18, 18), (29, 16), (27, 14)])


def m3_output(rec, ctx):
    from src.module3_statistics import run_all

    report_dir = os.path.join(rec.out_dir, "module3_report")
    with rec.step("OUT", "System output: Model Comparison report",
                  "Model comparison is the final output of the system, which determines the final decisions for "
                  "both the null and alternative hypotheses"):
        results = run_all.main(os.path.join(FINAL_DIR, "performance_metrics.json"), report_dir)
        saved = read_json(os.path.join(FINAL_DIR, "statistical_reports", "results.json"))
        rec.check("Module 3 re-run gives exactly the saved results.json behind Chapter IV",
                  json.dumps(results, sort_keys=True, default=str) == json.dumps(saved, sort_keys=True, default=str))
        print("\nModel comparison (ranked by holdout accuracy, ties by F1):")
        print(f"  {'rank':<5}{'model':<13}{'accuracy':>9}{'macro-F1':>10}{'params':>13}{'size MB':>9}{'GFLOPs':>8}"
              f"{'CPU ms':>8}{'GPU ms':>8}")
        for k, r in enumerate(results["ranking"], 1):
            print(f"  {k:<5}{PRETTY[r['model']]:<13}{r['accuracy']:>9.2%}{r['f1']:>10.3f}{r['params']:>13,}"
                  f"{r['size_mb']:>9.2f}{r['gflops']:>8.3f}{r['cpu_latency_ms_mean']:>8.2f}{r['latency_ms_mean']:>8.3f}")
        print(f"\n  H01: {results['h01']['verdict']}    H02: {results['h02']['verdict']}")
        print("  Accuracy: no significant difference (CV ANOVA, McNemar). Latency: all pairs differ (Friedman, Nemenyi).")
        print(f"\nFull report written to {os.path.relpath(os.path.join(report_dir, 'report.md'), REPO_ROOT)}")


def summary(rec):
    with rec.step("SUMMARY", "Checks: live results vs. the saved benchmark",
                  "(every claim above was re-computed by the project's code and compared)"):
        for code, desc, ok, detail in rec.checks:
            print(f"  [CHECK {'PASS' if ok else 'FAIL'}] {code:<5} {desc}")
        passed = sum(ok for _, _, ok, _ in rec.checks)
        print(f"\n{passed}/{len(rec.checks)} checks passed.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def pick_samples(dataset, manifest_rows, test_indices):
    rng = random.Random(42)
    samples = []
    test_set = sorted(test_indices)
    for crop in CROP_ORDER:
        for label in (0, 1):
            pool = [i for i in test_set if dataset.crops[i] == crop and dataset.targets[i] == label]
            idx = rng.choice(pool)
            rel = manifest_rows[idx]["file_path"]
            samples.append({"id": len(samples) + 1, "idx": idx, "crop": crop, "rel": rel,
                            "path": dataset.samples[idx][0], "folder_label": rel.split("/")[-2]})
    return samples


def main():
    parser = argparse.ArgumentParser(description="Chapter IV.C walkthrough: figures and console screenshots per step.")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "outputs", "walkthrough"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--holdout", choices=("auto", "live", "saved"), default="auto",
                        help="live: re-run the checkpoints on all test images (default on a GPU)")
    parser.add_argument("--mini-model", choices=MODELS, default="mobilenetv2")
    parser.add_argument("--mini-epochs", type=int, default=3)
    parser.add_argument("--mini-train", type=int, default=640)
    parser.add_argument("--mini-val", type=int, default=320)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if os.path.isdir(args.out_dir):
        shutil.rmtree(args.out_dir)
    rec = Recorder(args.out_dir)

    from src.module1_preprocessing import preprocessing as pre

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
                          else "cpu")
    with open(os.path.join(REPO_ROOT, "datasets", "manifest.csv"), newline="", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))
    ctx = {
        "dataset": pre.full_dataset,
        "device": device,
        "test_indices": pre.test_indices,
        "payload": read_json(os.path.join(FINAL_DIR, "performance_metrics.json")),
        "samples": pick_samples(pre.full_dataset, manifest_rows, pre.test_indices),
    }
    started = time.time()
    print(f"Chapter IV.C walkthrough | device {device} | output {os.path.relpath(args.out_dir, REPO_ROOT)}\n")
    try:
        m1_input(rec, ctx)
        m1_dedup(rec, ctx)
        m1_labeling(rec, ctx)
        m1_resize(rec, ctx)
        m1_blur(rec, ctx)
        m1_normalize(rec, ctx)
        m1_split(rec, ctx)
        m2_augmentation(rec, ctx)
        m2_training_live(rec, ctx, args)
        m2_training_saved(rec, ctx)
        m2_cv(rec, ctx)
        m2_gates_training(rec, ctx)
        m2_seeds(rec, ctx)
        m2_profile(rec, ctx)
        m2_holdout(rec, ctx, args)
        m3_input(rec, ctx)
        m3_branches(rec, ctx)
        m3_pearson(rec, ctx)
        m3_hypotheses(rec, ctx)
        m3_mcnemar(rec, ctx)
        m3_output(rec, ctx)
        summary(rec)
    finally:
        transcript = rec.write_transcript()
        print(f"\n{len(rec.files)} images in {os.path.relpath(args.out_dir, REPO_ROOT)} | transcript "
              f"{os.path.relpath(transcript, REPO_ROOT)} | {time.time() - started:.0f} s")
    if not all(ok for _, _, ok, _ in rec.checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
