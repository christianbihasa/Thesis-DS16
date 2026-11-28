"""Chapter IV.C walkthrough: follows a small sample of test images through Modules 1-3 and saves a
numbered figure and a console screenshot for every step, using the project's own code.

    python -m src.walkthrough.trace_pipeline            # about 2-3 minutes on the RTX 4070 laptop

Nothing in the pipeline is re-implemented here: every step calls the function the benchmark used
(build_manifest, transforms, preprocessing, trainer, train_all, gates, evaluate, run_all). The script only
reads datasets/, saved_models/ and outputs/runs/; it writes to outputs/walkthrough/ and nowhere else.

What is run live and what is read from the saved benchmark:

  LIVE   M1  deduplication of every candidate corn image (reproduces manifest.csv), binary labeling,
             resize, Gaussian blur, normalization, 80/10/10 split and stratified 5-fold split
  LIVE   M2  training augmentation; a short fine-tuning run (the chosen recipe, small subset, a few
             epochs) to show the training loop working; gates G1-G4 recomputed from the saved training
             histories; parameters, file size and FLOPs of the seed-42 checkpoints; the holdout test
             re-run with those checkpoints (predictions compared with the saved ones), gates G5-G6
  SAVED  M2  the full training runs (seeds 42/43/44), the 15 cross-validation fold runs and
             the full latency measurement -- these took hours and are shown from their logs
  LIVE   M3  the whole statistics module re-run on outputs/runs/corn-final/performance_metrics.json; the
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
import re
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
FINAL_DIR = os.path.join(RUNS_DIR, "corn-final")
REPORTS_DIR = os.path.join(REPO_ROOT, "outputs", "reports", "corn")
# Corn-only revision: the images are grouped by source dataset (the two corn datasets) where the
# three-crop version grouped them by crop.
GROUP_ORDER = ("Acharya (Kaggle)", "TARI (Zenodo)")
GROUP_SHORT = {"Acharya (Kaggle)": "Acharya", "TARI (Zenodo)": "TARI"}
CLASS_COLORS = {0: "#2e7d32", 1: "#c62828"}
MODELS = ("mobilenetv2", "resnet18", "vgg16")
PRETTY = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}


def _decision(name, key):
    path = os.path.join(REPORTS_DIR, name, "decision.json")
    if not os.path.isfile(path):
        sys.exit(f"{os.path.relpath(path, REPO_ROOT)} not found: run scripts/run_corn_revision.ps1 first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)[key]


def _trained(tag):
    return all(os.path.isfile(os.path.join(RUNS_DIR, tag, "train", f"{m}_history.json")) for m in MODELS)


# The decisions of the LR sweep and the ablation, read from the run (scripts/run_corn_revision.ps1).
CONFIG = _decision("ablation", "winner")
LR = float(_decision("lr_sweep", "learning_rate"))
CHECKPOINT_TAG = f"corn-abl-{CONFIG}-s42"   # seed-42 checkpoints behind every holdout number
# Same rule as the run script: reuse the ablation run of a seed if it exists, otherwise its own run.
SEED_RUNS = {42: CHECKPOINT_TAG, **{s: (f"corn-abl-{CONFIG}-s{s}" if _trained(f"corn-abl-{CONFIG}-s{s}")
                                        else f"corn-final-train-s{s}") for s in (43, 44)}}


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


CONSOLE_THEMES = {
    # light prints cleanly on paper; dark looks like a terminal on screen
    "light": dict(bg="#f6f8fa", edge="#d0d7de", text="#24292f", dim="#6e7781", header="#0550ae", ok="#1a7f37",
                  bad="#cf222e", note="#9a6700", quote="#8250df"),
    "dark": dict(bg="#1e1e1e", edge="#1e1e1e", text="#d4d4d4", dim="#8a8a8a", header="#4fc1ff", ok="#23d18b",
                 bad="#f14c4c", note="#e5e510", quote="#c586c0"),
}


class Recorder:
    """Every image is drawn at its final printed size: PAPER_WIDTH inches wide (the page's text width), 300 dpi,
    so it can be inserted into the paper at 100% without resizing and every console shares one font size."""

    DPI = 300
    CONSOLE_PT = 7.2          # console font size on paper
    CONSOLE_MAX_LINES = 46    # about 6.3 in of console per image, leaving room for the caption
    BANNER = 92

    def __init__(self, out_dir, paper_width, theme):
        self.out_dir = out_dir
        self.paper_width = paper_width
        self.theme = CONSOLE_THEMES[theme]
        self.n = 0
        self.code = None
        self.title = None
        self.transcript = []
        self.checks = []
        self.files = []
        self.captions = []    # (file, width_in, height_in, caption)
        # monospaced glyphs are 0.602 em wide; 0.3 in of padding in total
        self.console_chars = int((paper_width - 0.3) / (0.602 * self.CONSOLE_PT / 72))
        os.makedirs(out_dir, exist_ok=True)

    @contextlib.contextmanager
    def step(self, code, title, thesis):
        self.n += 1
        self.code, self.title = code, title
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = _Tee(old_stdout, buf)
        print("=" * self.BANNER)
        print(f"[{code}] {title}")
        for line in textwrap.wrap(f'Chapter IV.C: "{thesis}"', self.BANNER):
            print(line)
        print("=" * self.BANNER)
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
        from matplotlib.patches import Rectangle

        t = self.theme
        lines = []
        for raw in text.splitlines():
            lines.extend(textwrap.wrap(raw, self.console_chars, subsequent_indent="    ",
                                       replace_whitespace=False, drop_whitespace=False) or [""])
        size = self.CONSOLE_MAX_LINES
        chunks = [lines[i:i + size] for i in range(0, len(lines), size)]
        line_h = self.CONSOLE_PT * 1.32 / 72
        for part, chunk in enumerate(chunks, 1):
            suffix = f"_part{part}" if len(chunks) > 1 else ""
            path = os.path.join(self.out_dir, f"{self._slug()}_console{suffix}.png")
            width, height = self.paper_width, 0.36 + (len(chunk) + 1) * line_h
            fig = plt.figure(figsize=(width, height), facecolor=t["bg"])
            fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, ec=t["edge"], lw=1.2))
            header = f"python -m src.walkthrough.trace_pipeline   step {self.code}" + (
                f"   (part {part} of {len(chunks)})" if len(chunks) > 1 else "")
            fig.text(0.15 / width, 1 - 0.14 / height, header, color=t["dim"], family="DejaVu Sans Mono",
                     fontsize=self.CONSOLE_PT - 0.6, va="top")
            in_quote = False   # the wrapped Chapter IV.C quote keeps its colour until the closing banner
            for i, line in enumerate(chunk):
                in_quote = (in_quote or line.startswith("Chapter IV.C")) and not line.startswith("====")
                color = t["quote"] if in_quote else self._color(line)
                fig.text(0.15 / width, 1 - (0.18 + (i + 1) * line_h) / height, line, color=color,
                         family="DejaVu Sans Mono", fontsize=self.CONSOLE_PT, va="top")
            fig.savefig(path, dpi=self.DPI, facecolor=fig.get_facecolor())
            plt.close(fig)
            self.files.append(path)
            caption = f"Console output of step {self.code}, {self.title}" + (
                f" (part {part} of {len(chunks)})" if len(chunks) > 1 else "")
            self.captions.append((os.path.basename(path), width, height, caption))

    def _color(self, line):
        t, s = self.theme, line.strip()
        if s.startswith("====") or s.startswith("[M") or s.startswith("[OUT") or s.startswith("[SUMMARY"):
            return t["header"]
        if "[CHECK FAIL]" in s or "[FAIL]" in s or "GATE FAILURE" in s:
            return t["bad"]
        if "[CHECK PASS]" in s or "[PASS]" in s:
            return t["ok"]
        if "[NOTE]" in s or s.startswith("Note"):
            return t["note"]
        if s.startswith("Chapter IV.C"):
            return t["quote"]
        return t["text"]

    def figure(self, fig, name, caption):
        """Saves a figure at exactly the size it was drawn (no cropping), so it prints at that size."""
        path = os.path.join(self.out_dir, f"{self._slug()}_fig_{name}.png")
        width, height = fig.get_size_inches()
        fig.savefig(path, dpi=self.DPI, facecolor="white")
        plt.close(fig)
        self.files.append(path)
        self.captions.append((os.path.basename(path), width, height, caption))
        print(f"  figure saved: {os.path.relpath(path, REPO_ROOT)} ({width:.1f} x {height:.1f} in)")
        return path

    def check(self, description, ok, detail=""):
        self.checks.append((self.code, description, bool(ok), detail))
        print(f"  [CHECK {'PASS' if ok else 'FAIL'}] {description}" + (f" ({detail})" if detail else ""))

    def write_transcript(self):
        path = os.path.join(self.out_dir, "console_walkthrough.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(self.transcript))
        return path

    def write_captions(self):
        path = os.path.join(self.out_dir, "captions.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Chapter IV.C walkthrough: images and suggested captions\n\n")
            f.write(f"Figures and console screenshots are {self.paper_width:g} in wide at {self.DPI} dpi: insert "
                    "them at 100% (Google Docs fits them to the text width automatically).\n\n")
            f.write("| File | Size (in) | Suggested caption |\n| --- | --- | --- |\n")
            for name, w, h, caption in self.captions:
                f.write(f"| `{name}` | {w:.1f} x {h:.1f} | {caption} |\n")
        return path


PAPER_WIDTH = 6.5   # set from --paper-width in main()
PAPER_RC = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.titlepad": 3,
}


def page_fig(height, rows=1, cols=1, **kwargs):
    """A figure exactly PAPER_WIDTH wide (the page's text width) with a constrained layout."""
    return plt.subplots(rows, cols, figsize=(PAPER_WIDTH, height), layout="constrained", squeeze=False, **kwargs)


def image_ax(ax, img, title=None, below=None, **imshow_kwargs):
    """Shows an image with no axis lines; `below` is a caption under it (kept clear by the layout)."""
    ax.imshow(img, **imshow_kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)
    if below:
        ax.set_xlabel(below, fontsize=7)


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


def trio(ctx):
    """The images shown in the pre-processing figures: all four samples (two per source)."""
    return ctx["samples"]


def display_tensor(t):
    """A normalized tensor rescaled per channel to 0-1, only so it can be shown as a picture."""
    low, high = t.amin(dim=(1, 2), keepdim=True), t.amax(dim=(1, 2), keepdim=True)
    return ((t - low) / (high - low)).permute(1, 2, 0).numpy()


# ---------------------------------------------------------------------------
# Module 1
# ---------------------------------------------------------------------------

def m1_input(rec, ctx):
    from src.module1_preprocessing import build_manifest as bm
    from src.module1_preprocessing.transforms import load_rgb

    with rec.step("M1.0", "Input: raw RGB leaf images from the public datasets",
                  "Sample test input data is in the form of a dataset consisting of RGB images of healthy and "
                  "diseased leaves of Z. mays from two public datasets."):
        candidates = []
        for crop in bm.CROPS:
            found, _ = bm.collect_candidates(crop)
            candidates.extend(found)
        ctx["candidates"] = candidates
        by_source = Counter(c["source"] for c in candidates)
        print("Raw image files found under datasets/corn/ (pre-augmented copies excluded), per source dataset:")
        for g in GROUP_ORDER:
            print(f"  {g:<18} {by_source[g]:>6,} images")
        print(f"  {'total':<18} {len(candidates):>6,} images\n")

        print("Sample followed through every step (one healthy and one diseased leaf per source dataset, picked")
        print("at random with seed 42 from the test split, so the models never saw them during training):")
        print(f"  {'#':<2} {'source':<8} {'source folder (raw label)':<34} {'size (px)':<11} {'mode':<5} file")
        for s in ctx["samples"]:
            img = load_rgb(s["path"])
            from PIL import Image
            with Image.open(s["path"]) as original:
                s["raw_mode"], s["raw_size"] = original.mode, original.size
            s["raw"] = img
            print(f"  {s['id']:<2} {s['group']:<8} {s['folder_label'][:33]:<34} "
                  f"{s['raw_size'][0]}x{s['raw_size'][1]:<6} {s['raw_mode']:<5} {short_path(s['rel'], 2)}")

        fig, axes = page_fig(5.6, 2, len(GROUP_ORDER))
        for s in ctx["samples"]:
            ax = axes[s["row"]][s["col"]]
            image_ax(ax, s["raw"], title=f"#{s['id']} {s['source']}",
                     below=f"folder \"{s['folder_label'][:28]}\"\n{s['raw_size'][0]} x {s['raw_size'][1]} px")
        for row, label in enumerate(("healthy", "diseased")):
            axes[row][0].set_ylabel(label, fontsize=8.5, labelpad=6)
        rec.figure(fig, "raw_input_samples",
                   "Sample test input: raw RGB corn (Z. mays) leaf images, one healthy and one diseased from each "
                   "source dataset, taken from the test split")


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
            kept, _, _ = bm.dedupe_global(ctx["candidates"])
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
        kept_paths = {k["abs_path"] for k in kept}
        removed_by_source = Counter(c["source"] for c in ctx["candidates"] if c["abs_path"] not in kept_paths)
        removed = len(ctx["candidates"]) - len(kept)
        print("Exact duplicates removed (first copy kept):")
        for g in GROUP_ORDER:
            print(f"  {g:<18} {removed_by_source[g]:>4}")
        print(f"  {'total':<18} {removed:>4}")
        print(f"Images remaining: {len(kept):,}")
        mixed = [g for g in dup_groups if len({m["disease_status"] for m in g}) > 1]
        mixed_binary = [g for g in mixed if len({m["binary_label"] for m in g}) > 1]
        print(f"[NOTE] {len(mixed)} of the {len(dup_groups)} groups had copies filed under different source labels; "
              f"in {len(mixed_binary)} of them")
        print("       one copy was in a healthy folder and one in a disease folder. The first copy (and its label) is "
              "kept;")
        print("       the dataset's own labels are not corrected.\n")

        print("Example duplicate groups:")
        examples = []
        for source in GROUP_ORDER:
            group = next((g for g in dup_groups if g[0]["source"] == source and g not in mixed), None)
            if group:
                examples.append(group)
        if not examples:   # no same-label duplicate: show the mixed-label ones instead
            examples = dup_groups[:2]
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
        ctx["n_removed"] = removed
        rec.check("number of images left equals the rows of datasets/manifest.csv (Table III.1)",
                  len(kept) == len(manifest), f"{removed} removed, {len(kept):,} remain")
        rec.check("deduplicated list is identical, in order, to datasets/manifest.csv used for training",
                  [k["file_path"] for k in kept] == [m["file_path"] for m in manifest])

        if examples:
            from src.module1_preprocessing.transforms import load_rgb
            fig, axes = page_fig(5.0, 2, len(examples))
            for col, g in enumerate(examples):
                digest = hashes[g[0]["abs_path"]]
                for row, (member, verdict) in enumerate(((g[0], "KEPT"), (g[1], "REMOVED"))):
                    name = member["file_path"].split("/")[-1]
                    image_ax(axes[row][col], load_rgb(member["abs_path"]),
                             title=f"{GROUP_SHORT.get(g[0]['source'], g[0]['source'])}: {verdict}" if row == 0 else verdict,
                             below=f"{name[:30]}\nSHA-256 {digest[:16]}…")
                    axes[row][col].title.set_color("#2e7d32" if row == 0 else "#c62828")
            rec.figure(fig, "duplicate_examples",
                       "Module 1 deduplication: in each column the two files are byte-identical (same SHA-256 "
                       f"hash), so only the first copy is kept; {removed} duplicates were removed, leaving "
                       f"{len(kept):,} images")


def m1_labeling(rec, ctx):
    from src.module1_preprocessing import build_manifest as bm

    with rec.step("M1.2", "Binary labeling: every non-healthy label -> 'diseased'",
                  "binary labeling the images as either 'healthy' or 'diseased'; this process drops any "
                  "categorization of the severity of a diseased plant and its disease name"):
        print("Sample images: source folder -> label -> binary class")
        print(f"  {'#':<2} {'source':<8} {'folder path inside datasets/corn':<52} {'label':<26} binary")
        for s in ctx["samples"]:
            parts = s["rel"].split("/")[1:-1]
            label = bm.pick_label(parts)
            binary = 0 if "healthy" in label.lower() else 1
            s["binary"] = binary
            print(f"  {s['id']:<2} {s['group']:<8} {'/'.join(parts)[:51]:<52} {label[:25]:<26} "
                  f"{binary} = {'healthy' if binary == 0 else 'diseased'}")

        counts = Counter((k["source"], k["disease_status"], k["binary_label"]) for k in ctx["kept"])
        print(f"\nAll {len(ctx['kept']):,} images: original label -> binary class")
        ctx["label_counts"] = counts
        for source in GROUP_ORDER:
            rows = sorted(((st, b, n) for (c, st, b), n in counts.items() if c == source), key=lambda r: (r[1], -r[2]))
            healthy = sum(n for st, b, n in rows if b == 0)
            print(f"  {source}: {len(rows)} original labels -> {healthy:,} healthy / "
                  f"{sum(n for _, _, n in rows) - healthy:,} diseased")
            for st, b, n in rows:
                print(f"      {st[:44]:<45} {n:>6,}  -> {'healthy (0)' if b == 0 else 'diseased (1)'}")
        print()
        rec.check("binary label of every image equals binary_label in manifest.csv",
                  all(str(k["binary_label"]) == m["binary_label"] for k, m in zip(ctx["kept"], ctx["manifest"])))
        rec.check("sample labels equal the dataset targets the models were trained/evaluated on",
                  all(s["binary"] == ctx["dataset"].targets[s["idx"]] for s in ctx["samples"]))

        per_source = {g: sorted(((st, b, n) for (c, st, b), n in counts.items() if c == g),
                                key=lambda r: (r[1], r[2])) for g in GROUP_ORDER}
        sizes = [len(per_source[g]) for g in GROUP_ORDER]
        largest = max(n for rows in per_source.values() for *_, n in rows)
        fig, axes = page_fig(0.22 * sum(sizes) + 1.5, len(GROUP_ORDER), 1, gridspec_kw={"height_ratios": sizes},
                             sharex=True)
        for ax, source in zip(axes[:, 0], GROUP_ORDER):
            rows = per_source[source]
            ax.barh([re.sub(r"_+", " ", r[0])[:40] for r in rows], [r[2] for r in rows],
                    color=[CLASS_COLORS[r[1]] for r in rows], height=0.72)
            for i, (st, b, n) in enumerate(rows):
                ax.text(n, i, f" {n:,}", va="center", fontsize=6.5)
            healthy = sum(n for _, b, n in rows if b == 0)
            ax.set_title(f"{source}: {len(rows)} source labels -> {healthy:,} healthy / "
                         f"{sum(n for *_, n in rows) - healthy:,} diseased", loc="left")
            ax.tick_params(axis="y", labelsize=6.5)
            ax.set_xlim(0, largest * 1.18)
        axes[-1][0].set_xlabel("images")
        handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[b]) for b in (0, 1)]
        axes[-1][0].legend(handles, ["mapped to healthy (0)", "mapped to diseased (1)"], loc="lower right")
        rec.figure(fig, "label_mapping",
                   "Module 1 binary labeling: every source label of each corn dataset and the binary class it is "
                   "mapped to, with the number of images")


def m1_resize(rec, ctx):
    from src.module1_preprocessing.transforms import IMAGE_SIZE, base_pipeline

    resize = base_pipeline.transforms[0]
    with rec.step("M1.3", "Resize to 224x224 pixels",
                  "the images are resized to 224x224 pixels"):
        print(f"Transform used (src/module1_preprocessing/transforms.py): {resize}")
        for s in ctx["samples"]:
            s["resized"] = resize(s["raw"])
            print(f"  #{s['id']} {s['group']:<8} {s['raw_size'][0]:>5}x{s['raw_size'][1]:<5} -> "
                  f"{s['resized'].size[0]}x{s['resized'].size[1]}")
        rec.check("every sample is 224x224 after resizing",
                  all(s["resized"].size == IMAGE_SIZE[::-1] for s in ctx["samples"]))

        fig, axes = page_fig(3.9, 2, len(trio(ctx)))
        for col, s in enumerate(trio(ctx)):
            image_ax(axes[0][col], s["raw"], title=f"#{s['id']} {s['group']}, {s['label_name']}",
                     below=f"original {s['raw_size'][0]} x {s['raw_size'][1]} px")
            image_ax(axes[1][col], s["resized"], below="resized to 224 x 224 px")
        rec.figure(fig, "resize",
                   "Module 1 resizing: original images (top) resized to the 224 x 224 pixel input size (bottom)")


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
            print(f"  #{s['id']} {s['group']:<8} pixels changed: {changed:6.1%}   mean |change|: "
                  f"{np.abs(before - after).mean():5.2f} / 255   pixel std {before.std():5.1f} -> {after.std():5.1f}")
        rec.check("resize + blur here equals base_pipeline() (the Module 1 pipeline object)", same_pipeline)
        rec.check("result is pixel-identical to the image the models actually received (dataset row)", same_cache)

        fig, axes = page_fig(3.6, 2, len(trio(ctx)), gridspec_kw={"height_ratios": [1, 0.55]})
        box = (80, 80, 144, 144)
        for col, s in enumerate(trio(ctx)):
            image_ax(axes[0][col], s["blurred"], title=f"#{s['id']} {s['group']}, {s['label_name']}",
                     below=f"224 x 224 after blur (r = {BLUR_RADIUS})")
            gap = np.full((64, 3, 3), 255, dtype=np.uint8)
            zoom = np.hstack([np.asarray(s["resized"].crop(box)), gap, np.asarray(s["blurred"].crop(box))])
            image_ax(axes[1][col], zoom, interpolation="nearest", below="centre 64 x 64, enlarged:\nbefore | after")
        rec.figure(fig, "gaussian_blur",
                   f"Module 1 Gaussian blur (r = {BLUR_RADIUS}): blurred 224 x 224 images (top) and an enlarged "
                   "64 x 64 detail before and after blurring (bottom)")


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
            print(f"  #{s['id']} {s['group']:<8} tensor {tuple(tn.shape)} {str(tn.dtype)[6:]}  "
                  f"range [{t01.min():.2f},{t01.max():.2f}] -> [{tn.min():+.2f},{tn.max():+.2f}]  "
                  f"channel means ({m0[0]:.2f},{m0[1]:.2f},{m0[2]:.2f}) -> ({m1[0]:+.2f},{m1[1]:+.2f},{m1[2]:+.2f})")
        print()
        rec.check("normalized tensor is identical to what the dataset hands to the models", same)

        shown = trio(ctx)
        n = len(shown)
        fig = plt.figure(figsize=(PAPER_WIDTH, 4.2), layout="constrained")
        grid = fig.add_gridspec(2, 2 * n, height_ratios=[1, 0.85])
        for col, s in enumerate(shown):
            image_ax(fig.add_subplot(grid[0, 2 * col:2 * col + 2]), display_tensor(s["tensor"]),
                     title=f"#{s['id']} {s['group']}, {s['label_name']}",
                     below="normalized tensor (rescaled for display)")
        s = shown[-1]   # a diseased field photo
        for k, (key, label) in enumerate((("t01", "before: pixel value / 255"),
                                          ("tensor", "after ImageNet normalization"))):
            ax = fig.add_subplot(grid[1, n * k:n * k + n])
            for c, color in enumerate(("#d62728", "#2ca02c", "#1f77b4")):
                ax.hist(s[key][c].flatten().numpy(), bins=50, color=color, alpha=0.5, label="RGB"[c])
            ax.set_title(f"#{s['id']} colour channels, {label}")
            ax.set_xlabel("channel value")
            ax.set_yticks([])
            ax.legend(loc="upper right")
        rec.figure(fig, "normalization",
                   "Module 1 ImageNet normalization: normalized tensors (top, rescaled for display) and the "
                   f"colour-channel values of sample #{s['id']} before and after, (value - mean) / std per channel")

        # One figure for the whole pre-processing paragraph of IV.C: each column is one step.
        steps = (("original", lambda s: s["raw"]), ("resized 224 x 224", lambda s: s["resized"]),
                 ("Gaussian blur (r = 1.5)", lambda s: s["blurred"]),
                 ("ImageNet normalized*", lambda s: display_tensor(s["tensor"])))
        fig, axes = page_fig(1.55 * len(trio(ctx)) + 0.6, len(trio(ctx)), 4)
        for row, s in enumerate(trio(ctx)):
            for col, (name, get) in enumerate(steps):
                image_ax(axes[row][col], get(s), title=name if row == 0 else None)
            axes[row][0].set_ylabel(f"#{s['id']} {s['group']}\n({s['label_name']})", fontsize=8, labelpad=4)
        fig.supxlabel("* normalized tensor, rescaled to 0-255 for display", fontsize=6.5)
        rec.figure(fig, "preprocessing_chain",
                   f"Module 1 pre-processing of the {len(trio(ctx))} sample images: original, resized to 224 x 224 pixels, "
                   "Gaussian blur (r = 1.5) and ImageNet normalization")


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
        print(f"\n  {'source':<18} {'train (H/D)':<20} {'validation (H/D)':<18} {'test (H/D)':<18}")
        for g in GROUP_ORDER:
            row = []
            for name, idx in (("train", train), ("val", val), ("test", test)):
                t = [dataset.targets[i] for i in idx if dataset.sources[i] == g]
                table[(g, name)] = (t.count(0), t.count(1))
                row.append(f"{len(t):>5,} ({t.count(0)}/{t.count(1)})")
            print(f"  {g:<18} {row[0]:<20} {row[1]:<18} {row[2]:<18}")
        test_t = [dataset.targets[i] for i in test]
        print(f"  test total: {len(test):,} ({test_t.count(0)} healthy / {test_t.count(1)} diseased)")
        lock = pre.read_split_lock()
        rec.check("test set equals the frozen split behind Table IV.2 (split_lock.json)",
                  lock is not None and test_t == lock["test_y_true"],
                  f"{test_t.count(0)} H / {test_t.count(1)} D")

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
            print(f"  #{s['id']} {s['group']:<8} 80/10/10: {where:<10}  5-fold: held out in fold {held_out_fold[s['idx']]}")

        fig, axes = page_fig(5.2, 2, 1)
        ax1, ax2 = axes[0][0], axes[1][0]
        x = np.arange(len(GROUP_ORDER))
        bottom = np.zeros(len(GROUP_ORDER))
        tallest = max(sum(sum(table[(g, n)]) for n in ("train", "val", "test")) for g in GROUP_ORDER)
        beside = defaultdict(list)    # segments too thin for a label inside: listed next to the bar instead
        for name, color in (("train", "#4c72b0"), ("val", "#dd8452"), ("test", "#55a868")):
            vals = np.array([sum(table[(g, name)]) for g in GROUP_ORDER])
            label = {"val": "validation"}.get(name, name)
            ax1.bar(x, vals, bottom=bottom, color=color, label=label, width=0.6)
            for xi, v, b in zip(x, vals, bottom):
                if v >= 0.08 * tallest:
                    ax1.text(xi, b + v / 2, f"{v:,}", ha="center", va="center", fontsize=7, color="white")
                else:
                    beside[xi].append((b + v, f"{label} {v:,}"))
            bottom += vals
        for xi, items in beside.items():
            top = max(t for t, _ in items)
            ax1.text(xi + 0.33, top, "\n".join(text for _, text in reversed(items)), ha="left", va="top",
                     fontsize=7)
        ax1.set_xticks(x, GROUP_ORDER)
        ax1.set_ylabel("images")
        ax1.set_title(f"80/10/10 split per source dataset (seed 42): {len(train):,} train / {len(val):,} validation / "
                      f"{len(test):,} test")
        ax1.legend(loc="upper left", ncol=3)
        ax1.set_ylim(0, tallest * 1.25)
        ks = [r[0] for r in fold_rows]
        ax2.bar(ks, [r[1] for r in fold_rows], color=CLASS_COLORS[0], label="healthy", width=0.6)
        ax2.bar(ks, [r[2] for r in fold_rows], bottom=[r[1] for r in fold_rows], color=CLASS_COLORS[1],
                label="diseased", width=0.6)
        for k, h, d in fold_rows:
            ax2.text(k, (h + d) * 1.02, f"{h + d:,} ({h:,} / {d:,})", ha="center", fontsize=7)
        ax2.set_ylim(0, max(h + d for _, h, d in fold_rows) * 1.25)
        ax2.set_xticks(ks, [f"fold {k}" for k in ks])
        ax2.set_ylabel("held-out images")
        ax2.set_title("Stratified 5-fold split: held-out images per fold (healthy / diseased)")
        ax2.legend(loc="upper right", ncol=2)
        rec.figure(fig, "splits",
                   "End of Module 1: the 80/10/10 split per source dataset (top) and the held-out part of each fold of the "
                   "stratified 5-fold split (bottom)")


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
        augmented = [train_augment_transform(base) for _ in range(9)]
        print(f"\nSample #{s['id']} ({s['group']}) drawn 9 times through the augmentation: "
              f"each epoch the model sees a different random variant.")

        fig, axes = page_fig(3.0, 2, 5)
        axes = axes.flatten()
        image_ax(axes[0], denormalize(eval_transform(base)), title="input")
        axes[0].title.set_color("#0550ae")
        for k, t in enumerate(augmented, 1):
            image_ax(axes[k], denormalize(t), title=f"augmentation {k}")
        rec.figure(fig, "augmentation",
                   f"Module 2 training-only augmentation of sample #{s['id']} ({s['group']}): the input and nine "
                   "random variants (flips, rotation up to ±15°, brightness, contrast and saturation jitter)")


def m2_training_live(rec, ctx, args):
    from torch.utils.data import Subset
    from src.module1_preprocessing import preprocessing as pre
    from src.module2_training.run_utils import set_seed
    from src.module2_training.train_all import (
        CONFIGS, EARLY_STOPPING_PATIENCE, MODEL_BUILDERS, TARGET_VAL_ACCURACY, build_training_components, recipe)
    from src.module2_training.trainer import ModelTrainer

    with rec.step("M2.2", "Fine-tuning loop (live, short demonstration run)",
                  "each model is fine-tuned with the configuration chosen beforehand on validation data. For the "
                  "10% validation dataset, the validation loss is computed after every epoch."):
        print(f"[NOTE] Demonstration run: the real recipe (configuration {CONFIG}) on a random subset of the training and")
        print(f"       validation splits for {args.mini_epochs} epochs, so the loop can be watched in about a "
              "minute. The full runs")
        print(f"       (all {len(pre.train_indices):,} training images, up to 25 epochs) are shown from their logs in M2.3.\n")
        print(f"Recipe (src/module2_training/train_all.py, configuration {CONFIG}, learning rate {LR:g}):")
        for k, v in recipe(CONFIG, lr=LR).items():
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
        criterion, optimizer, scheduler = build_training_components(model, pre.class_weights.to(device),
                                                                    CONFIGS[CONFIG], lr=LR)
        print(f"Model: {PRETTY[args.mini_model]} (ImageNet-pretrained, binary head) | optimizer: "
              f"{type(optimizer).__name__} | scheduler: {type(scheduler).__name__ if scheduler else 'none'}")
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
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, axes = page_fig(2.4, 1, 2)
        for ax, key, label in ((axes[0][0], "loss", "Loss"), (axes[0][1], "acc", "Accuracy")):
            ax.plot(epochs, history[f"train_{key}"], marker="o", label="training (augmented)")
            ax.plot(epochs, history[f"val_{key}"], marker="s", label="validation")
            ax.set_xticks(list(epochs))
            ax.set_xlabel("epoch")
            ax.set_title(f"{PRETTY[args.mini_model]}: {label.lower()} per epoch")
            ax.grid(alpha=0.3)
        axes[0][1].axhline(TARGET_VAL_ACCURACY, color="gray", ls="--", lw=0.8, label="95% target")
        axes[0][1].legend(loc="lower right")
        rec.figure(fig, "demo_run_curves",
                   f"Module 2 fine-tuning loop, demonstration run ({PRETTY[args.mini_model]}, configuration {CONFIG}, "
                   f"{len(train_sub)} training and {len(val_sub)} validation images, {args.mini_epochs} epochs): "
                   "loss and accuracy after every epoch")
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
            cuts = ", ".join(f"epoch {e}: {lr:.0e}" for e, lr in lr_cuts(h)) if h.get("lr") else ""
            print(f"  learning-rate cuts (ReduceLROnPlateau): {cuts or 'none'}")
            print(f"  checkpoint kept: saved_models/{CHECKPOINT_TAG}/{name}_best.pth")
            rec.check(f"{PRETTY[name]} run used today's manifest.csv",
                      run["provenance"]["manifest_sha256"] == manifest_sha)
        # The benchmark's own plots are 16 in wide strips; the same saved histories, drawn to fit the page.
        fig, axes = page_fig(6.2, 3, 3)
        for row, name in enumerate(MODELS):
            h = histories[name]
            epochs = range(1, len(h["val_loss"]) + 1)
            ax_loss, ax_acc, ax_lr = axes[row]
            ax_loss.plot(epochs, h["train_loss"], label="training")
            ax_loss.plot(epochs, h["val_loss"], label="validation")
            ax_loss.axvline(h["best_epoch"], color="gray", ls=":", lw=0.9, label=f"kept (epoch {h['best_epoch']})")
            ax_acc.plot(epochs, np.array(h["train_acc"]) * 100, label="training")
            ax_acc.plot(epochs, np.array(h["val_acc"]) * 100, label="validation")
            ax_acc.axhline(95, color="gray", ls="--", lw=0.8, label="95% target")
            ax_lr.step(epochs, h["lr"], where="mid", color="#6f42c1")
            ax_lr.set_yscale("log")
            ax_loss.set_ylabel(PRETTY[name], fontsize=8.5, fontweight="bold")
            for ax in axes[row]:
                ax.grid(alpha=0.3)
                ax.set_xlim(0.5, 25.5)
            low = min(min(h["train_acc"]), min(h["val_acc"])) * 100
            ax_acc.set_ylim(min(85, np.floor(low) - 1), 100.5)
            if row == 0:
                ax_loss.set_title("loss")
                ax_acc.set_title("accuracy (%)")
                ax_lr.set_title("learning rate")
            if row == len(MODELS) - 1:
                for ax in axes[row]:
                    ax.set_xlabel("epoch")
            ax_loss.legend(loc="upper center", fontsize=6)
            if row == 0:
                ax_acc.legend(loc="lower right", fontsize=6)
        rec.figure(fig, "full_runs_seed42",
                   f"Module 2 full fine-tuning runs (seed 42, configuration {CONFIG}, from the saved training logs): "
                   "loss, accuracy and learning rate per epoch; the dotted line marks the lowest-validation-loss "
                   "epoch whose weights were kept")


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

        fig, axes = page_fig(2.6)
        ax = axes[0][0]
        for name, marker in zip(MODELS, ("o", "s", "^")):
            acc = np.array(results[name]) * 100
            ax.plot(range(1, 6), acc, marker=marker,
                    label=f"{PRETTY[name]} ({acc.mean():.2f} ± {acc.std(ddof=1):.2f}%)")
        ax.set_xticks(range(1, 6), [f"fold {k}" for k in range(1, 6)])
        ax.set_ylabel("held-out accuracy (%)")
        ax.legend(loc="lower left", ncol=3)
        every = np.concatenate([np.array(v) * 100 for v in results.values()])
        ax.set_ylim(every.min() - 0.6, min(100.4, every.max() + 0.6))
        ax.grid(alpha=0.3)
        rec.figure(fig, "cv_folds",
                   "Module 2 5-fold cross-validation: held-out accuracy of each model in each fold "
                   "(model retrained per fold; mean ± SD in the legend)")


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
        print("Note: Table IV.9. Seeds change only the training randomness; the data split stays seed 42.")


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
            # Not a check: at batch size 1 GPU latency is dominated by per-layer overhead and moves with the
            # laptop GPU's clock state, which is why the thesis value needed three repeats after an idle (S16).
            live_gpu = order({n: r[4] for n, r in rows.items()})
            print(f"  GPU ranking in this single pass: {' < '.join(live_gpu)} (the thesis value is the median of "
                  "three repeats; not checked)")


def m2_holdout(rec, ctx, args):
    from torch.utils.data import Subset  # noqa: F401
    from src.module1_preprocessing import preprocessing as pre
    from src.module2_training import gates
    from src.module2_training.evaluate import (
        compute_metrics, load_saved_model, normalize_confusion_matrix, predict, subgroup_breakdown, wilson_ci)

    mode = args.holdout
    if mode == "auto":
        mode = "live" if ctx["device"].type == "cuda" else "saved"
    with rec.step("M2.8", "Holdout test on the 10% test set, gates G5-G6",
                  "evaluated once on the holdout test set (metrics and Wilson CI, overall and per source dataset), where "
                  "gates G5 and G6 are checked. This marks the end of Module 2."):
        print(f"Test set: {len(pre.test_indices):,} images. Mode: "
              + ("re-running the seed-42 checkpoints on every test image now" if mode == "live"
                 else "predictions read from the saved holdout run (use --holdout live to re-run)") + "\n")
        sources = [pre.full_dataset.sources[i] for i in pre.test_indices]
        loader = pre.make_loader(pre.test_dataset, shuffle=False, num_workers=0)
        ctx["holdout"] = {}
        matrices = {}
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
            for source, row in sorted(subgroup_breakdown(y_true, y_pred, sources).items(),
                                      key=lambda kv: GROUP_ORDER.index(kv[0])):
                print(f"  {source:<18} n={row['n']:>5,}  accuracy {row['accuracy']:.2%}  (healthy recall "
                      f"{row['healthy_recall']:.2%} of {row['n_healthy']}, diseased recall "
                      f"{row['diseased_recall']:.2%})")
            gates.print_gates(PRETTY[name], gates.holdout_gates(
                y_true.tolist(), y_pred.tolist(), pre.test_fingerprint, pre.EXPECTED_TEST_FINGERPRINT))
            if mode == "live":
                rec.check(f"{PRETTY[name]} predictions identical to the saved holdout run (all {len(y_pred):,} images)",
                          y_pred.tolist() == saved["predictions"]["y_pred"],
                          f"{int((y_pred != np.array(saved['predictions']['y_pred'])).sum())} differ")
            matrices[name] = m["confusion_matrix"]
            print()

        fig, axes = page_fig(2.5, 1, 3)
        for ax, name in zip(axes[0], MODELS):
            cm = np.array(matrices[name])
            share = normalize_confusion_matrix(cm)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}\n({share[i, j]:.1%})", ha="center", va="center", fontsize=7,
                            color="white" if share[i, j] > 0.5 else "black")
            ax.set_xticks([0, 1], ["healthy", "diseased"])
            ax.set_yticks([0, 1], ["healthy", "diseased"] if name == MODELS[0] else ["", ""])
            ax.set_xlabel("predicted")
            ax.set_title(f"{PRETTY[name]}: accuracy {np.trace(cm) / cm.sum():.2%}")
        axes[0][0].set_ylabel("true class")
        rec.figure(fig, "confusion_matrices",
                   f"End of Module 2: confusion matrices of the three models on the {len(pre.test_indices):,}-image holdout test set, "
                   "computed in this run (counts, with each true class's share in brackets)")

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
            print(f"  #{s['id']} {s['group']:<8} true {'diseased' if s['binary'] else 'healthy':<9} {preds}")

        fig, axes = page_fig(6.4, 2, len(GROUP_ORDER))
        for k, s in enumerate(ctx["samples"]):
            lines = []
            for name in MODELS:
                p = probs[name][k]
                pred = int(p >= 0.5)
                lines.append(f"{PRETTY[name]:<11} {'diseased' if pred else 'healthy':<8} {max(p, 1 - p):6.1%}"
                             + ("" if pred == s["binary"] else " ✗"))
            ax = axes[s["row"]][s["col"]]
            image_ax(ax, s["blurred"], title=f"#{s['id']} {s['group']}, true: {s['label_name']}",
                     below="\n".join(lines))
            ax.title.set_color(CLASS_COLORS[s["binary"]])
            ax.xaxis.label.set_family("DejaVu Sans Mono")
            ax.xaxis.label.set_fontsize(6.5)
        rec.figure(fig, "sample_predictions",
                   f"End of Module 2: the {len(ctx['samples'])} sample test images classified by the three fine-tuned models "
                   "(predicted class and confidence)")


# ---------------------------------------------------------------------------
# Module 3
# ---------------------------------------------------------------------------

def m3_input(rec, ctx):
    with rec.step("M3.0", "Module 3 input: Module 2's results (performance_metrics.json)",
                  "The calculated metrics data from Module 2 are used as input for Module 3"):
        arrays = ctx["payload"]["arrays"]
        print("outputs/runs/corn-final/performance_metrics.json")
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


METRIC_NAMES = {"cv_accuracy": "5-fold CV accuracy", "cv_f1": "5-fold CV macro-F1",
                "latency_ms": "GPU latency (per image)", "cpu_latency_ms": "CPU latency (per image)"}


def _p(p):
    return f"{p:.2f}" if p >= 0.01 else f"{p:.1e}"


def _flow_figure(results):
    """Top-to-bottom flowchart, one column per repeated measure, all ending in the model comparison."""
    height = 4.5
    fig = plt.figure(figsize=(PAPER_WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, PAPER_WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    n = len(results)
    xs = [PAPER_WIDTH * (k + 0.5) / n for k in range(n)]
    ys = (4.22, 3.45, 2.33, 1.35)                   # measure, normality, test, post-hoc
    style = dict(ha="center", va="center", fontsize=6.8, linespacing=1.25)
    arrow = dict(arrowstyle="->", color="#555", lw=0.8, shrinkA=5, shrinkB=5)
    out = ax.text(PAPER_WIDTH / 2, 0.33, "Model comparison\n(with the Pearson correlation, hypothesis decisions "
                  "and McNemar test)", bbox=dict(boxstyle="round,pad=0.5", fc="#ede7f6", ec="#555"),
                  **{**style, "fontsize": 7.2})
    for x, (metric, res) in zip(xs, results.items()):
        normal = res["normality"]["overall_normal"]
        pm = res["normality"]["per_model"]
        test = res["test"]
        if res["branch"] == "parametric":
            sig = test["significant_gg"]
            test_text = (f"Repeated-measures ANOVA\nF = {test['f_statistic']:.2f}, p = {_p(test['p_value'])}\n"
                         f"Greenhouse-Geisser\np = {_p(test['p_value_gg'])}")
            post = "Tukey HSD and\npaired t-tests (Holm)" if sig else "post-hoc tests\nnot run"
        else:
            sig = test["significant"]
            test_text = f"Friedman test\nχ² = {test['statistic']:.1f}\np = {_p(test['p_value'])}"
            all_differ = all(p < 0.05 for p in test["nemenyi"].values())
            post = "Nemenyi test:\nall pairs differ" if sig and all_differ else (
                "Nemenyi test" if sig else "post-hoc tests\nnot run")
        normality_text = "Shapiro-Wilk\n" + "\n".join(f"{PRETTY[m]} p = {_p(v['p_value'])}" for m, v in pm.items())
        boxes = [
            (METRIC_NAMES.get(metric, metric).replace(" (", "\n("), "#e8eaf6"),
            (normality_text + f"\n→ {'normal' if normal else 'not normal'}", "#fff3e0"),
            (test_text + f"\n→ {'significant' if sig else 'not significant'}", "#e3f2fd" if normal else "#fce4ec"),
            (post, "#e8f5e9" if sig else "#f5f5f5"),
        ]
        artists = [ax.text(x, y, text, bbox=dict(boxstyle="round,pad=0.45", fc=color, ec="#555"), **style)
                   for (text, color), y in zip(boxes, ys)]
        for upper, lower in zip(artists, artists[1:] + [out]):
            ax.annotate("", xy=(0.5, 1), xycoords=lower, xytext=(0.5, 0), textcoords=upper, arrowprops=arrow)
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
        rec.figure(_flow_figure(results), "decision_paths",
                   "Module 3: the path each repeated measure takes through the Shapiro-Wilk normality test, the "
                   "repeated-measures ANOVA or Friedman test, and the post-hoc tests, with the values computed in "
                   "this run")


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
        saved = read_json(os.path.join(FINAL_DIR, "statistical_reports", "results.json"))
        rec.check("H01 and H02 decisions equal the saved Module 3 results (Section D)",
                  (h01["reject_null"], h02["reject_null"]) == (saved["h01"]["reject_null"], saved["h02"]["reject_null"]))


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
        saved = read_json(os.path.join(FINAL_DIR, "statistical_reports", "results.json"))["mcnemar"]
        rec.check("McNemar counts match the saved results behind Table IV.11",
                  [(p["only_a_correct"], p["only_b_correct"]) for p in res["pairs"]]
                  == [(p["only_a_correct"], p["only_b_correct"]) for p in saved["pairs"]])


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
    for source in GROUP_ORDER:
        for label in (0, 1):
            pool = [i for i in test_set if dataset.sources[i] == source and dataset.targets[i] == label]
            idx = rng.choice(pool)
            rel = manifest_rows[idx]["file_path"]
            samples.append({"id": len(samples) + 1, "idx": idx, "source": source, "group": GROUP_SHORT[source],
                            "rel": rel, "path": dataset.samples[idx][0], "folder_label": rel.split("/")[-2],
                            "label_name": ("healthy", "diseased")[label],
                            # position in the 2 x 2 sample grids: rows healthy/diseased, columns sources
                            "row": label, "col": GROUP_ORDER.index(source)})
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
    parser.add_argument("--paper-width", type=float, default=6.5,
                        help="text width of the paper's page in inches (8.5 in page minus margins); every image "
                             "is drawn exactly this wide")
    parser.add_argument("--console-theme", choices=sorted(CONSOLE_THEMES), default="light",
                        help="light prints cleanly on paper; dark looks like a terminal")
    args = parser.parse_args()

    global PAPER_WIDTH
    PAPER_WIDTH = args.paper_width
    plt.rcParams.update(PAPER_RC)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if os.path.isdir(args.out_dir):
        shutil.rmtree(args.out_dir)
    rec = Recorder(args.out_dir, args.paper_width, args.console_theme)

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
        captions = rec.write_captions()
        print(f"\n{len(rec.files)} images in {os.path.relpath(args.out_dir, REPO_ROOT)} | transcript "
              f"{os.path.relpath(transcript, REPO_ROOT)} | captions {os.path.relpath(captions, REPO_ROOT)} | "
              f"{time.time() - started:.0f} s")
    if not all(ok for _, _, ok, _ in rec.checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
