"""Error analysis of the final models' holdout predictions (panel revision, Nov 2026).

Answers *which* test images the models get wrong and *why that might be*, so the recommendations in
Chapter V rest on evidence rather than guesses. Everything below is computed from files the final
benchmark already wrote; the optional `--model-checks` stage also loads the checkpoints.

  1. Error types per model: false negatives (diseased leaf called healthy -- the costly miss for a
     triage aid) and false positives (healthy leaf called diseased).
  2. Overlap: test images wrong in all three models (hard or mislabeled images) versus wrong in only
     one model (model-specific weakness).
  3. Stability across training seeds (42/43/44): an error that repeats in every seed is a property of
     the image, not of one training run.
  4. Errors per source dataset and per source label, with 95% Wilson intervals.
  5. Confidence and calibration: how sure the model was when wrong, confidently-wrong counts (>= 0.9),
     expected calibration error (ECE, 10 bins), ROC-AUC and PR-AUC.
  6. Near-duplicates: 64-bit difference hash (dHash) of every image; a test image whose hash is within
     NEAR_DUP_BITS bits of a training image is a near-copy, which can inflate test accuracy.
  7. Image properties of misclassified versus correct images (brightness, contrast, sharpness).
  8. Galleries of the misclassified images (and, with --model-checks, Grad-CAM heatmaps of them).
  9. With --model-checks: a decision threshold chosen on the VALIDATION split for a target diseased
     recall, then applied once to the test set (the default argmax is equivalent to threshold 0.5).

Outputs go to outputs/runs/<tag>/error_analysis/ (error_analysis.md, summary.json, errors.csv, figures).

    python -m src.module3_statistics.error_analysis --tag corn-final --seed-tags corn-final-s43,corn-final-s44
    python -m src.module3_statistics.error_analysis --tag corn-final --checkpoint-tag corn-abl-C-s42 --model-checks
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

MODELS = ("mobilenetv2", "resnet18", "vgg16")
LABELS = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}
CLASS_NAMES = ("healthy", "diseased")
CONFIDENT = 0.90          # "confidently wrong": the predicted class had probability >= 0.90
NEAR_DUP_BITS = 4         # dHash Hamming distance (of 64 bits) at or below which two images are near-copies
ECE_BINS = 10
TARGET_DISEASED_RECALL = 0.99  # triage operating point for the validation-chosen threshold
GALLERY_MAX = 24

DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")
MANIFEST_PATH = os.path.join(DATASETS_ROOT, "manifest.csv")
CACHE_PATH = os.path.join(DATASETS_ROOT, "cache", "images_224_blur1.5.npy")
SPLIT_LOCK_PATH = os.path.join(REPO_ROOT, "outputs", "reports", "corn", "split_lock.json")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(centre - half), float(centre + half))


def pct(x, digits=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{digits}f}%"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_holdout(tag):
    items = {}
    for m in MODELS:
        path = os.path.join(REPO_ROOT, "outputs", "runs", tag, "holdout", f"{m}.json")
        if not os.path.isfile(path):
            raise SystemExit(f"Missing {path}; run evaluate.py --holdout for tag {tag} first.")
        entry = read_json(path)
        if "test_items" not in entry:
            raise SystemExit(f"{path} has no per-image test_items; re-run evaluate.py --holdout with this code.")
        items[m] = entry["test_items"]
    order = [it["index"] for it in items[MODELS[0]]]
    for m in MODELS[1:]:
        if [it["index"] for it in items[m]] != order:
            raise SystemExit("Models were evaluated on different test sets; cannot compare errors.")
    return items


def read_manifest():
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# 1-5: errors, overlap, stability, subgroups, confidence
# ---------------------------------------------------------------------------

def error_types(its):
    fn = sum(1 for it in its if it["y_true"] == 1 and it["y_pred"] == 0)
    fp = sum(1 for it in its if it["y_true"] == 0 and it["y_pred"] == 1)
    n_d = sum(1 for it in its if it["y_true"] == 1)
    n_h = len(its) - n_d
    return {"n": len(its), "errors": fn + fp, "false_negatives": fn, "false_positives": fp,
            "n_diseased": n_d, "n_healthy": n_h,
            "miss_rate": fn / n_d if n_d else None, "false_alarm_rate": fp / n_h if n_h else None}


def overlap(items):
    wrong = {m: {it["index"] for it in items[m] if it["y_true"] != it["y_pred"]} for m in MODELS}
    every = set.union(*wrong.values())
    count = {i: sum(i in wrong[m] for m in MODELS) for i in every}
    only = {m: sorted(i for i in wrong[m] if count[i] == 1) for m in MODELS}
    return {"wrong_in_all_three": sorted(i for i, c in count.items() if c == 3),
            "wrong_in_two": sorted(i for i, c in count.items() if c == 2),
            "wrong_in_one_only": only, "any_model_wrong": len(every), "per_image_count": count}


def seed_stability(tag, seed_tags):
    if not seed_tags:
        return None
    result = {}
    for m in MODELS:
        sets = []
        for t in [tag, *seed_tags]:
            path = os.path.join(REPO_ROOT, "outputs", "runs", t, "holdout", f"{m}.json")
            if not os.path.isfile(path):
                return None
            pred = read_json(path)["predictions"]
            sets.append({i for i, (a, b) in enumerate(zip(pred["y_true"], pred["y_pred"])) if a != b})
        result[m] = {"errors_per_seed": [len(s) for s in sets], "wrong_in_every_seed": len(set.intersection(*sets)),
                     "wrong_in_any_seed": len(set.union(*sets))}
    return result


def by_group(its, key):
    groups = {}
    for it in its:
        groups.setdefault(key(it), []).append(it)
    rows = {}
    for g, members in sorted(groups.items()):
        e = error_types(members)
        lo, hi = wilson(e["errors"], e["n"])
        rows[g] = {**e, "error_rate": e["errors"] / e["n"], "error_rate_wilson_ci": (lo, hi)}
    return rows


def roc_pr_auc(y, p):
    if len(set(y.tolist())) < 2:
        return None, None  # undefined with one class present
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        return float(roc_auc_score(y, p)), float(average_precision_score(y, p))
    except ImportError:
        return None, None


def calibration(its):
    y = np.array([it["y_true"] for it in its])
    p = np.array([it["p_diseased"] for it in its])
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = pred == y
    edges = np.linspace(0.5, 1.0, ECE_BINS + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if mask.any():
            gap = abs(correct[mask].mean() - conf[mask].mean())
            ece += mask.mean() * gap
            bins.append({"low": float(lo), "high": float(hi), "n": int(mask.sum()),
                         "accuracy": float(correct[mask].mean()), "confidence": float(conf[mask].mean())})
    roc, ap = roc_pr_auc(y, p)
    wrong = ~correct
    return {
        "ece": float(ece), "bins": bins, "roc_auc": roc, "pr_auc_diseased": ap,
        "mean_confidence_correct": float(conf[correct].mean()) if correct.any() else None,
        "mean_confidence_wrong": float(conf[wrong].mean()) if wrong.any() else None,
        "confidently_wrong": int((wrong & (conf >= CONFIDENT)).sum()),
        "wrong_low_confidence": int((wrong & (conf < 0.6)).sum()),
        "argmax_matches_threshold_0_5": bool((pred == np.array([it["y_pred"] for it in its])).all()),
    }


def threshold_sweep(its, thresholds=np.round(np.arange(0.05, 1.0, 0.05), 2)):
    y = np.array([it["y_true"] for it in its])
    p = np.array([it["p_diseased"] for it in its])
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        rows.append({"threshold": float(t), "accuracy": float((pred == y).mean()),
                     "diseased_recall": float((pred[y == 1] == 1).mean()) if (y == 1).any() else None,
                     "healthy_recall": float((pred[y == 0] == 0).mean()) if (y == 0).any() else None,
                     "false_negatives": int(((pred == 0) & (y == 1)).sum()),
                     "false_positives": int(((pred == 1) & (y == 0)).sum())})
    return rows


# ---------------------------------------------------------------------------
# 6-7: near-duplicates and image properties (need the images; numpy + PIL only)
# ---------------------------------------------------------------------------

def load_images(manifest, indices):
    """224x224 RGB uint8 images for the given manifest rows: from the Module 1 cache when it exists
    (Resize + blur output), else the raw files resized to 224x224."""
    from PIL import Image
    if os.path.isfile(CACHE_PATH):
        cache = np.load(CACHE_PATH, mmap_mode="r")
        if cache.shape[0] == len(manifest):
            return {i: np.asarray(cache[i]) for i in indices}, "cache (resized + blurred)"
    out = {}
    for i in indices:
        with Image.open(os.path.join(DATASETS_ROOT, manifest[i]["file_path"])) as im:
            out[i] = np.asarray(im.convert("RGB").resize((224, 224)))
    return out, "original files resized to 224x224"


def dhash_bits(img):
    from PIL import Image
    gray = Image.fromarray(img).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(gray, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def near_duplicates(manifest, lock, test_order):
    train = lock["train_indices"]
    images, source = load_images(manifest, list(train) + list(test_order))
    train_bits = np.array([dhash_bits(images[i]) for i in train])
    nearest = {}
    for i in test_order:
        b = dhash_bits(images[i])
        d = (train_bits != b).sum(axis=1)
        j = int(d.argmin())
        nearest[i] = {"distance": int(d[j]), "train_index": int(train[j]),
                      "train_file": manifest[train[j]]["file_path"],
                      "same_label": manifest[train[j]]["binary_label"] == manifest[i]["binary_label"]}
    return nearest, images, source


def image_properties(img):
    g = img.astype(np.float32).mean(axis=2)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return {"brightness": float(g.mean()), "contrast": float(g.std()), "sharpness": float(lap.var())}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plt_module():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def gallery(rows, images, path, title):
    """rows: dicts with index, y_true, y_pred, p_diseased, source, models_wrong."""
    if not rows:
        return None
    plt = plt_module()
    rows = rows[:GALLERY_MAX]
    cols = min(6, len(rows))
    n_rows = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(n_rows, cols, figsize=(2.3 * cols, 2.7 * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows):
        ax.imshow(images[r["index"]])
        ax.set_title(f"true {CLASS_NAMES[r['y_true']]} -> {CLASS_NAMES[r['y_pred']]}\n"
                     f"p(diseased)={r['p_diseased']:.2f} | {r['source'].split(' ')[0]}"
                     + (f" | {r['models_wrong']}/3 wrong" if "models_wrong" in r else ""), fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def reliability_figure(cal, path):
    plt = plt_module()
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4 * len(MODELS), 3.6), squeeze=False)
    for ax, m in zip(axes[0], MODELS):
        bins = cal[m]["bins"]
        ax.plot([0.5, 1], [0.5, 1], "--", color="gray", label="Perfect calibration")
        ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", label="Model")
        ax.set_xlim(0.5, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Confidence of predicted class")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{LABELS[m]} (ECE {cal[m]['ece']:.3f})")
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def confidence_figure(items, path):
    plt = plt_module()
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4 * len(MODELS), 3.4), squeeze=False)
    bins = np.linspace(0, 1, 21)
    for ax, m in zip(axes[0], MODELS):
        p = np.array([it["p_diseased"] for it in items[m]])
        y = np.array([it["y_true"] for it in items[m]])
        ax.hist(p[y == 0], bins=bins, alpha=0.6, label="truly healthy")
        ax.hist(p[y == 1], bins=bins, alpha=0.6, label="truly diseased")
        ax.axvline(0.5, color="gray", linestyle="--")
        ax.set_yscale("log")
        ax.set_xlabel("p(diseased)")
        ax.set_ylabel("Test images (log scale)")
        ax.set_title(LABELS[m])
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 8-9: model checks (Grad-CAM, validation-chosen threshold) -- need torch and the checkpoints
# ---------------------------------------------------------------------------

def model_checks(items, checkpoint_tag, out_dir, manifest):
    import torch
    from src.demo.gradcam import heatmap, overlay
    from src.module1_preprocessing.preprocessing import make_loader, val_dataset
    from src.module2_training.evaluate import load_saved_model, predict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plt = plt_module()
    result = {"checkpoint_tag": checkpoint_tag, "target_diseased_recall": TARGET_DISEASED_RECALL, "models": {}}
    val_loader = make_loader(val_dataset, shuffle=False)
    for m in MODELS:
        model, _ = load_saved_model(m, device, checkpoint_tag)
        # Threshold chosen on validation only: the highest threshold that still reaches the target
        # diseased recall there (fewest false alarms for that recall), then applied once to the test set.
        yv, _, pv = predict(model, val_loader, device, with_probs=True)
        candidates = np.unique(np.concatenate([pv, [0.5]]))
        ok = [t for t in candidates if ((pv >= t)[yv == 1]).mean() >= TARGET_DISEASED_RECALL]
        t_star = float(max(ok)) if ok else 0.5
        y = np.array([it["y_true"] for it in items[m]])
        p = np.array([it["p_diseased"] for it in items[m]])
        res = {}
        for name, t in (("default_0.5", 0.5), ("validation_chosen", t_star)):
            pred = (p >= t).astype(int)
            res[name] = {"threshold": float(t), "accuracy": float((pred == y).mean()),
                         "diseased_recall": float((pred[y == 1] == 1).mean()),
                         "healthy_recall": float((pred[y == 0] == 0).mean()),
                         "false_negatives": int(((pred == 0) & (y == 1)).sum()),
                         "false_positives": int(((pred == 1) & (y == 0)).sum())}
        result["models"][m] = res

        # Grad-CAM of every misclassified test image (up to the gallery limit), most confident first.
        wrong = sorted((it for it in items[m] if it["y_true"] != it["y_pred"]),
                       key=lambda it: -max(it["p_diseased"], 1 - it["p_diseased"]))[:GALLERY_MAX]
        if wrong:
            cols = min(6, len(wrong))
            n_rows = int(np.ceil(len(wrong) / cols))
            fig, axes = plt.subplots(n_rows, cols, figsize=(2.3 * cols, 2.7 * n_rows), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for ax, it in zip(axes.flat, wrong):
                src = os.path.join(DATASETS_ROOT, it["file_path"])
                cam, probs, cls = heatmap(model, m, src)
                ax.imshow(overlay(src, cam))
                ax.set_title(f"true {CLASS_NAMES[it['y_true']]} -> {CLASS_NAMES[cls]}\n"
                             f"p(diseased)={float(probs[1]):.2f}", fontsize=7)
            fig.suptitle(f"{LABELS[m]}: Grad-CAM of misclassified test images (evidence for the wrong class)",
                         fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"gradcam_errors_{m}.png"), dpi=150)
            plt.close(fig)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def render(summary):
    L = ["# Error analysis (holdout test set, corn only)", "",
         f"Generated {summary['generated']} by `python -m src.module3_statistics.error_analysis`. "
         f"Run `{summary['tag']}`; diseased = positive class; n = {summary['n_test']} test images.", ""]

    L += ["## 1. Error types (Table IV.E1)", "",
          "| Model | Errors | False negatives (diseased -> healthy) | False positives (healthy -> diseased) | "
          "Miss rate | False-alarm rate |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        e = summary["error_types"][m]
        L.append(f"| {LABELS[m]} | {e['errors']} | {e['false_negatives']} of {e['n_diseased']} | "
                 f"{e['false_positives']} of {e['n_healthy']} | {pct(e['miss_rate'])} | {pct(e['false_alarm_rate'])} |")

    o = summary["overlap"]
    L += ["", "## 2. Overlap of errors between models", "",
          f"- Test images wrong in **all three** models: {len(o['wrong_in_all_three'])}",
          f"- Wrong in exactly two models: {len(o['wrong_in_two'])}",
          *[f"- Wrong in {LABELS[m]} only: {len(o['wrong_in_one_only'][m])}" for m in MODELS],
          f"- Wrong in at least one model: {o['any_model_wrong']}", ""]

    if summary.get("seed_stability"):
        L += ["## 3. Stability of errors across training seeds", "",
              "| Model | Errors per seed | Wrong in every seed | Wrong in any seed |", "|---|---|---|---|"]
        for m in MODELS:
            s = summary["seed_stability"][m]
            L.append(f"| {LABELS[m]} | {' / '.join(map(str, s['errors_per_seed']))} | {s['wrong_in_every_seed']} | "
                     f"{s['wrong_in_any_seed']} |")
        L.append("")

    for key, title, tab in (("by_source", "Errors per source dataset", "IV.E2"),
                            ("by_label", "Errors per source label (disease)", "IV.E3")):
        L += [f"## 4{'a' if key == 'by_source' else 'b'}. {title} (Table {tab})", "",
              "| Model | Group | n (H / D) | Errors (FN / FP) | Error rate [95% Wilson CI] |", "|---|---|---|---|---|"]
        for m in MODELS:
            for g, r in summary[key][m].items():
                lo, hi = r["error_rate_wilson_ci"]
                L.append(f"| {LABELS[m]} | {g} | {r['n']} ({r['n_healthy']} / {r['n_diseased']}) | "
                         f"{r['errors']} ({r['false_negatives']} / {r['false_positives']}) | "
                         f"{pct(r['error_rate'])} [{pct(lo)}, {pct(hi)}] |")
        L.append("")

    L += ["## 5. Confidence and calibration (Table IV.E4)", "",
          "| Model | ROC-AUC | PR-AUC (diseased) | ECE | Mean confidence, correct | Mean confidence, wrong | "
          f"Confidently wrong (>= {CONFIDENT:.2f}) | Wrong with confidence < 0.60 |", "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        c = summary["calibration"][m]
        f = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
        L.append(f"| {LABELS[m]} | {f(c['roc_auc'])} | {f(c['pr_auc_diseased'])} | {c['ece']:.4f} | "
                 f"{f(c['mean_confidence_correct'])} | {f(c['mean_confidence_wrong'])} | {c['confidently_wrong']} | "
                 f"{c['wrong_low_confidence']} |")
    L += ["", "Threshold sweep on the test set (descriptive only -- a threshold must be chosen on validation data; "
          "see section 9):", ""]
    for m in MODELS:
        L += [f"**{LABELS[m]}**", "", "| Threshold | Accuracy | Diseased recall | Healthy recall | FN | FP |",
              "|---|---|---|---|---|---|"]
        for r in summary["threshold_sweep"][m]:
            if r["threshold"] in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                L.append(f"| {r['threshold']:.2f} | {pct(r['accuracy'])} | {pct(r['diseased_recall'])} | "
                         f"{pct(r['healthy_recall'])} | {r['false_negatives']} | {r['false_positives']} |")
        L.append("")

    nd = summary.get("near_duplicates")
    if nd:
        L += [f"## 6. Near-duplicates between training and test (dHash, <= {NEAR_DUP_BITS} of 64 bits)", "",
              f"Images read from: {nd['image_source']}.", "",
              f"- Test images with a near-copy in the training split: **{nd['n_near_dup']} of {nd['n_test']} "
              f"({pct(nd['share'])})**; of these, {nd['n_near_dup_same_label']} have the same label as their near-copy.",
              "", "| Model | Accuracy on near-duplicate test images | Accuracy on the rest |", "|---|---|---|"]
        for m in MODELS:
            r = nd["accuracy"][m]
            L.append(f"| {LABELS[m]} | {pct(r['near_dup'])} (n={nd['n_near_dup']}) | "
                     f"{pct(r['rest'])} (n={nd['n_test'] - nd['n_near_dup']}) |")
        L.append("")

    props = summary.get("image_properties")
    if props:
        L += ["## 7. Image properties: test images misclassified by at least one model versus correct for all three", "",
              "| Group | n | Brightness (0-255) | Contrast (SD) | Sharpness (Laplacian variance) |", "|---|---|---|---|---|"]
        for g in ("wrong", "correct"):
            r = props.get(g)
            if r is None:
                L.append(f"| {g} | 0 | - | - | - |")
                continue
            L.append(f"| {g} | {r['n']} | {r['brightness']:.1f} | {r['contrast']:.1f} | {r['sharpness']:.1f} |")
        L.append("")

    L += ["## 8. Figures", ""] + [f"- `{os.path.basename(p)}`" for p in summary["figures"] if p] + [""]

    mc = summary.get("model_checks")
    if mc:
        L += [f"## 9. Decision threshold chosen on validation (target diseased recall {mc['target_diseased_recall']:.0%})",
              "", "| Model | Threshold | Test accuracy | Diseased recall | Healthy recall | FN | FP |",
              "|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for name, r in mc["models"][m].items():
                L.append(f"| {LABELS[m]} ({'default' if name.startswith('default') else 'validation-chosen'}) | "
                         f"{r['threshold']:.3f} | {pct(r['accuracy'])} | {pct(r['diseased_recall'])} | "
                         f"{pct(r['healthy_recall'])} | {r['false_negatives']} | {r['false_positives']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(tag, seed_tags, checkpoint_tag, do_model_checks, skip_images):
    out_dir = os.path.join(REPO_ROOT, "outputs", "runs", tag, "error_analysis")
    os.makedirs(out_dir, exist_ok=True)
    items = load_holdout(tag)
    test_order = [it["index"] for it in items[MODELS[0]]]
    ov = overlap(items)

    summary = {
        "tag": tag, "generated": time.strftime("%Y-%m-%d %H:%M"), "n_test": len(test_order),
        "error_types": {m: error_types(items[m]) for m in MODELS},
        "overlap": {k: v for k, v in ov.items() if k != "per_image_count"},
        "seed_stability": seed_stability(tag, seed_tags),
        "by_source": {m: by_group(items[m], lambda it: it["source"]) for m in MODELS},
        "by_label": {m: by_group(items[m], lambda it: f"{it['source']} | {it['disease_status']}") for m in MODELS},
        "calibration": {m: calibration(items[m]) for m in MODELS},
        "threshold_sweep": {m: threshold_sweep(items[m]) for m in MODELS},
        "figures": [],
    }

    # errors.csv: one row per (model, misclassified image)
    with open(os.path.join(out_dir, "errors.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "index", "file_path", "source", "disease_status", "true", "predicted", "p_diseased",
                    "confidence", "error_type", "models_wrong"])
        for m in MODELS:
            for it in items[m]:
                if it["y_true"] != it["y_pred"]:
                    w.writerow([m, it["index"], it["file_path"], it["source"], it["disease_status"],
                                CLASS_NAMES[it["y_true"]], CLASS_NAMES[it["y_pred"]], f"{it['p_diseased']:.4f}",
                                f"{max(it['p_diseased'], 1 - it['p_diseased']):.4f}",
                                "FN" if it["y_true"] == 1 else "FP", ov["per_image_count"][it["index"]]])

    summary["figures"].append(reliability_figure(summary["calibration"], os.path.join(out_dir, "reliability.png")))
    summary["figures"].append(confidence_figure(items, os.path.join(out_dir, "confidence_histogram.png")))

    if not skip_images:
        manifest = read_manifest()
        lock = read_json(SPLIT_LOCK_PATH) if os.path.isfile(SPLIT_LOCK_PATH) else None
        if lock and "train_indices" in lock:
            nearest, images, source = near_duplicates(manifest, lock, test_order)
            near = {i for i, r in nearest.items() if r["distance"] <= NEAR_DUP_BITS}
            acc = {}
            for m in MODELS:
                ok = {it["index"]: it["y_true"] == it["y_pred"] for it in items[m]}
                nd_ok = [ok[i] for i in test_order if i in near]
                rest_ok = [ok[i] for i in test_order if i not in near]
                acc[m] = {"near_dup": float(np.mean(nd_ok)) if nd_ok else None,
                          "rest": float(np.mean(rest_ok)) if rest_ok else None}
            summary["near_duplicates"] = {
                "threshold_bits": NEAR_DUP_BITS, "image_source": source, "n_test": len(test_order),
                "n_near_dup": len(near), "share": len(near) / len(test_order),
                "n_near_dup_same_label": sum(1 for i in near if nearest[i]["same_label"]),
                "accuracy": acc,
                "pairs": [{"test_index": i, "test_file": manifest[i]["file_path"], **nearest[i]} for i in sorted(near)],
            }
        else:
            images, _ = load_images(manifest, test_order)
            print("Note: no split lock with train indices; near-duplicate check skipped.")

        # Pooled over the three models: with near-perfect accuracy one model alone can have no errors.
        n_wrong = ov["per_image_count"]
        groups = {"wrong": [i for i in test_order if n_wrong.get(i, 0) > 0],
                  "correct": [i for i in test_order if n_wrong.get(i, 0) == 0]}
        summary["image_properties"] = {}
        for g, idx in groups.items():
            if idx:
                props = [image_properties(images[i]) for i in idx]
                summary["image_properties"][g] = {"n": len(idx), **{k: float(np.mean([p[k] for p in props]))
                                                                  for k in props[0]}}

        for m in MODELS:
            rows = sorted(({**it, "models_wrong": ov["per_image_count"][it["index"]]}
                           for it in items[m] if it["y_true"] != it["y_pred"]),
                          key=lambda r: -max(r["p_diseased"], 1 - r["p_diseased"]))
            summary["figures"].append(gallery(rows, images, os.path.join(out_dir, f"errors_{m}.png"),
                                              f"{LABELS[m]}: misclassified test images (most confident first)"))

    if do_model_checks:
        summary["model_checks"] = model_checks(items, checkpoint_tag, out_dir, None)
        summary["figures"] += [os.path.join(out_dir, f"gradcam_errors_{m}.png") for m in MODELS
                               if os.path.isfile(os.path.join(out_dir, f"gradcam_errors_{m}.png"))]

    write_json(os.path.join(out_dir, "summary.json"), summary)
    with open(os.path.join(out_dir, "error_analysis.md"), "w", encoding="utf-8") as f:
        f.write(render(summary))
    print(f"Error analysis written to {out_dir}")
    for m in MODELS:
        e = summary["error_types"][m]
        print(f"  {LABELS[m]:<12} errors {e['errors']:>3} (FN {e['false_negatives']}, FP {e['false_positives']})")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Error analysis of the holdout predictions.")
    parser.add_argument("--tag", required=True, help="Evaluation run with holdout/<model>.json (e.g. corn-final).")
    parser.add_argument("--seed-tags", help="Comma-separated extra-seed holdout runs (error stability across seeds).")
    parser.add_argument("--checkpoint-tag", help="Checkpoints for --model-checks (saved_models/<tag>/).")
    parser.add_argument("--model-checks", action="store_true",
                        help="Also load the models: Grad-CAM of the errors and a validation-chosen threshold.")
    parser.add_argument("--skip-images", action="store_true", help="Skip near-duplicates, image properties, galleries.")
    args = parser.parse_args()
    if args.model_checks and not args.checkpoint_tag:
        parser.error("--model-checks needs --checkpoint-tag")
    main(args.tag, args.seed_tags.split(",") if args.seed_tags else [], args.checkpoint_tag,
         args.model_checks, args.skip_images)
