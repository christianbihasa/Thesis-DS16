"""Figures of a model's misclassified test images, laid out for a printed page: the images as the
model saw them (Figure IV.19, errors_<model>.png) and their Grad-CAM heatmaps (Figure IV.20,
gradcam_errors_<model>.png).

Three panels per row at 6.5 in wide (the text width of the manuscript), 300 dpi, so each panel prints
at about 2 in with 8-9 pt labels. Panels are lettered (a), (b), ... in the same order as Figure IV.19
(most confident error first), and the last cell holds the colour key.

Reads the misclassified images from outputs/runs/<tag>/error_analysis/errors.csv and the checkpoint from
saved_models/<checkpoint-tag>/. Needs PyTorch and the datasets folder; a GPU is not required.

    python -m src.module3_statistics.plot_gradcam_errors --tag corn-final --checkpoint-tag corn-abl-A-s42 --figure both
"""

import argparse
import csv
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

LABELS = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}
CLASS_NAMES = ("healthy", "diseased")
DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")
PAGE_WIDTH_IN = 6.5
COLS = 3


def _short_source(source):
    return source.split(" (")[0]


def _leaf(row):
    label = row["disease_status"]
    return "healthy leaf" if label.lower() == "healthy" else f"{label.lower()} leaf"


def draw_grid(panels, model_name, path, kind="gradcam"):
    """panels: list of dicts with overlay (HxWx3 image), source, disease_status, y_true, y_pred, p_diseased.

    kind="gradcam": Figure IV.20, with a colour key in the free cell.
    kind="errors":  Figure IV.19, the images as the model saw them, with a short note in the free cell.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
    n = len(panels)
    rows = int(np.ceil((n + 1) / COLS))            # +1 cell for the colour key
    margin, gap, title_h = 0.03, 0.12, 0.50         # inches
    side = (PAGE_WIDTH_IN - 2 * margin - (COLS - 1) * gap) / COLS
    height = rows * (title_h + side) + (rows - 1) * 0.06 + margin
    fig = plt.figure(figsize=(PAGE_WIDTH_IN, height))
    axes = []
    for r in range(rows):
        for c in range(COLS):
            x = margin + c * (side + gap)
            y_top = height - r * (title_h + side + 0.06) - title_h
            axes.append(fig.add_axes([x / PAGE_WIDTH_IN, (y_top - side) / height,
                                      side / PAGE_WIDTH_IN, side / height]))
    for ax in axes:
        ax.axis("off")

    for k, (ax, p) in enumerate(zip(axes, panels)):
        ax.imshow(p["overlay"], interpolation="bilinear")
        letter = chr(ord("a") + k)
        ax.set_title(f"({letter}) {_short_source(p['source'])}, {_leaf(p)}\n"
                     f"predicted {CLASS_NAMES[p['y_pred']]}\n"
                     f"p(diseased) = {p['p_diseased']:.2f}",
                     fontsize=8.5, linespacing=1.2, pad=3)

    key = axes[n]
    if kind == "errors":
        key.text(0.5, 0.62, "Test images misclassified\nby the model, most\nconfident error first",
                 ha="center", va="center", fontsize=8.5, linespacing=1.3, transform=key.transAxes)
        key.text(0.5, 0.30, f"{LABELS.get(model_name, model_name)}, seed 42; shown as the\nmodel saw them: "
                 f"224 × 224 pixels\nafter Gaussian blur (r = 1.5)",
                 ha="center", va="top", fontsize=8, color="#444444", linespacing=1.3, transform=key.transAxes)
        fig.savefig(path, dpi=300)
        plt.close(fig)
        return path

    # Colour key in the next free cell.
    cax = key.inset_axes([0.12, 0.50, 0.76, 0.09])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=colormaps["turbo"]), cax=cax,
                       orientation="horizontal", ticks=[0, 1])
    bar.ax.set_xticklabels(["weak", "strong"], fontsize=8.5)
    bar.outline.set_linewidth(0.5)
    key.text(0.5, 0.68, "Grad-CAM evidence for\nthe predicted (wrong) class", ha="center", va="bottom",
             fontsize=8.5, linespacing=1.25, transform=key.transAxes)
    key.text(0.5, 0.30, f"{LABELS.get(model_name, model_name)}, seed 42;\nsame order as Figure IV.19",
             ha="center", va="top", fontsize=8, color="#444444", linespacing=1.25, transform=key.transAxes)

    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def overlay_print(source, cam, size=672, alpha=0.45):
    """Like src.demo.gradcam.overlay, but on a larger copy of the photo so it stays sharp in print.

    The photo is squeezed to a square exactly as the model's 224x224 resize does, only at `size`
    pixels; the 224x224 heatmap is scaled up to match.
    """
    from matplotlib import colormaps
    from PIL import Image
    from src.module1_preprocessing.transforms import load_rgb

    base = np.asarray(load_rgb(source).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    colored = colormaps["turbo"](np.asarray(cam_img, dtype=np.float32) / 255.0)[..., :3]
    return ((1 - alpha) * base + alpha * colored).clip(0, 1)


def read_errors(tag, model_name):
    path = os.path.join(REPO_ROOT, "outputs", "runs", tag, "error_analysis", "errors.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == model_name]
    for r in rows:
        r["y_true"] = CLASS_NAMES.index(r["true"])
        r["y_pred"] = CLASS_NAMES.index(r["predicted"])
        r["p_diseased"] = float(r["p_diseased"])
    # Same order as the error gallery (Figure IV.19): most confident error first.
    return sorted(rows, key=lambda r: -max(r["p_diseased"], 1 - r["p_diseased"]))


def main(tag, checkpoint_tag, model_name):
    import torch
    from src.demo.gradcam import heatmap
    from src.module2_training.evaluate import load_saved_model

    rows = read_errors(tag, model_name)
    if not rows:
        print(f"{LABELS[model_name]} has no misclassified test images; nothing to draw.")
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_saved_model(model_name, device, checkpoint_tag)
    panels = []
    for r in rows:
        src = os.path.join(DATASETS_ROOT, r["file_path"])
        cam, probs, cls = heatmap(model, model_name, src)
        if cls != r["y_pred"] or abs(float(probs[1]) - r["p_diseased"]) > 0.01:
            print(f"  warning: {r['file_path']}: checkpoint gives class {cls}, p = {float(probs[1]):.4f}; "
                  f"errors.csv has {r['y_pred']}, p = {r['p_diseased']:.4f}")
        cam = cam.detach().cpu().numpy() if hasattr(cam, "detach") else np.asarray(cam)
        panels.append({**r, "overlay": overlay_print(src, cam)})
        print(f"  {_short_source(r['source'])}, {_leaf(r)}: predicted {CLASS_NAMES[cls]}, p(diseased) = {float(probs[1]):.2f}")
    out = os.path.join(REPO_ROOT, "outputs", "runs", tag, "error_analysis", f"gradcam_errors_{model_name}.png")
    draw_grid(panels, model_name, out)
    print(f"Written {out}")
    return out


def errors_figure(tag, model_name):
    """Figure IV.19: the misclassified test images as the model saw them (resize to 224x224, then blur)."""
    from src.module1_preprocessing.transforms import base_pipeline, load_rgb

    rows = read_errors(tag, model_name)
    if not rows:
        print(f"{LABELS[model_name]} has no misclassified test images; nothing to draw.")
        return None
    panels = [{**r, "overlay": np.asarray(base_pipeline(load_rgb(os.path.join(DATASETS_ROOT, r["file_path"]))))}
              for r in rows]
    out = os.path.join(REPO_ROOT, "outputs", "runs", tag, "error_analysis", f"errors_{model_name}.png")
    draw_grid(panels, model_name, out, kind="errors")
    print(f"Written {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print-sized figures of the misclassified test images.")
    parser.add_argument("--tag", default="corn-final", help="Run with error_analysis/errors.csv.")
    parser.add_argument("--checkpoint-tag", default="corn-abl-A-s42", help="Checkpoints in saved_models/<tag>/.")
    parser.add_argument("--model", default="vgg16", choices=sorted(LABELS))
    parser.add_argument("--figure", default="both", choices=("gradcam", "errors", "both"),
                        help="gradcam = Figure IV.20, errors = Figure IV.19.")
    args = parser.parse_args()
    if args.figure in ("errors", "both"):
        errors_figure(args.tag, args.model)
    if args.figure in ("gradcam", "both"):
        main(args.tag, args.checkpoint_tag, args.model)
