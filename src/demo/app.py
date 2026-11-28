"""Defense demo GUI: healthy / diseased predictions for one photo or a batch, from the evaluated models.

    python -m src.demo.app                      # opens http://127.0.0.1:7860 in the browser

Runs fully offline on this machine (no share link, no analytics, no web fonts). Uses the seed-42
config-C checkpoints from saved_models/abl-C-s42/ -- the models behind the thesis holdout numbers;
src/demo/parity_check.py shows the demo reproduces those predictions.
"""

import argparse
import csv
import os
import sys
import tempfile
import zipfile

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import gradio as gr  # noqa: E402

from src.demo.gradcam import heatmap, overlay  # noqa: E402
from src.demo.inference import DEFAULT_CHECKPOINT_TAG, DEFAULT_THREADS, Predictor, display_image  # noqa: E402
from src.module1_preprocessing.transforms import load_rgb  # noqa: E402

MODEL_LABELS = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}
LABEL_TO_NAME = {v: k for k, v in MODEL_LABELS.items()}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
DEFAULT_THRESHOLD = 0.80
METRICS_PATH = os.path.join(REPO_ROOT, "outputs", "runs", "corn-final", "performance_metrics.json")

OUT_OF_SCOPE_NOTE = (
    "The model answers *healthy* or *diseased* for **any** photo, including ones that are not a corn "
    "leaf. It was trained and tested on public dataset photos, so photos taken "
    "differently (lighting, background, distance) may be less reliable."
)

predictor = None  # set in main()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _path(f):
    """Gradio hands uploads over as file paths (or objects with .name, in older versions)."""
    return f if isinstance(f, str) else getattr(f, "name", f)


def collect_images(files):
    """Expands uploads (images and .zip archives) into a sorted list of (display name, path)."""
    found = []
    for f in files or []:
        path = _path(f)
        if path.lower().endswith(".zip"):
            target = tempfile.mkdtemp(prefix="ds16_zip_")
            with zipfile.ZipFile(path) as z:
                for member in z.namelist():
                    if member.lower().endswith(IMAGE_EXTENSIONS) and not member.startswith("__MACOSX"):
                        z.extract(member, target)
                        found.append((member, os.path.join(target, member)))
        elif path.lower().endswith(IMAGE_EXTENSIONS):
            found.append((os.path.basename(path), path))
    return sorted(found, key=lambda item: item[0].lower())


def verdict_text(row, threshold):
    label = row["label"].capitalize()
    text = f"### {label}\nConfidence **{row['confidence']:.1%}** · {row['ms']:.1f} ms on {predictor.device.type.upper()}"
    if row["confidence"] < threshold:
        text += (f"\n\n**Uncertain** (below {threshold:.0%}). Treat this as a prompt to have the plant "
                 "checked, not as an answer.")
    return text


def write_csv(rows, header):
    path = os.path.join(tempfile.mkdtemp(prefix="ds16_"), "predictions.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# Tab handlers
# ---------------------------------------------------------------------------

def run_single(image, model_label, show_heatmap, threshold):
    if image is None:
        return None, "Upload a photo of a corn leaf.", None
    name = LABEL_TO_NAME[model_label]
    row = predictor.predict([image], name, batch_size=1)[0]
    probs = {"Diseased": row["p_diseased"], "Healthy": 1.0 - row["p_diseased"]}
    picture = display_image(image)
    if show_heatmap:
        cam, _, _ = heatmap(predictor.models[name], name, image)
        picture = overlay(image, cam)
    return probs, verdict_text(row, threshold), picture


def run_batch(files, model_label, threshold):
    images = collect_images(files)
    if not images:
        return [], "Upload one or more photos (JPG, PNG, ...) or a .zip of them.", None, None
    name = LABEL_TO_NAME[model_label]
    loaded, skipped = [], []
    for display, path in images:
        try:
            loaded.append((display, load_rgb(path)))
        except Exception:  # noqa: BLE001 -- an unreadable upload should not stop the batch
            skipped.append(display)
    rows = predictor.predict([img for _, img in loaded], name)

    gallery, table = [], []
    for (display, img), row in zip(loaded, rows):
        flag = "uncertain" if row["confidence"] < threshold else ""
        caption = f"{row['label'].capitalize()} · {row['confidence']:.1%}" + (" · uncertain" if flag else "")
        gallery.append((display_image(img), f"{display}: {caption}"))
        table.append([display, row["label"], round(row["confidence"], 4), round(row["p_diseased"], 4), flag,
                      round(row["ms"], 2)])

    n_dis = sum(r["label"] == "diseased" for r in rows)
    n_unc = sum(r["confidence"] < threshold for r in rows)
    mean_ms = sum(r["ms"] for r in rows) / len(rows)
    summary = (f"**{len(rows)} photos** with {model_label}: **{n_dis} diseased**, **{len(rows) - n_dis} healthy**"
               f" · {n_unc} uncertain (below {threshold:.0%}) · {mean_ms:.1f} ms per photo")
    if skipped:
        summary += f"\n\nCould not read: {', '.join(skipped)}"
    header = ["file", "prediction", "confidence", "p_diseased", "flag", "ms_per_image"]
    return gallery, summary, table, write_csv(table, header)


def run_compare(files):
    images = collect_images(files)
    if not images:
        return "Upload one or more photos (or a .zip) to compare the three models.", None
    loaded = [(display, load_rgb(path)) for display, path in images]
    per_model = {name: predictor.predict([img for _, img in loaded], name, batch_size=1) for name in predictor.models}

    table = []
    for k, (display, _) in enumerate(loaded):
        row = [display]
        for name in predictor.models:
            r = per_model[name][k]
            row += [f"{r['label']} ({r['confidence']:.1%})", round(r["ms"], 2)]
        table.append(row)

    lines = [f"Each photo timed on its own (batch size 1), {predictor.device.type.upper()}"
             + (f", {predictor.threads} threads" if predictor.device.type == "cpu" else "") + ".", "",
             "| Model | Mean ms per photo | Relative to MobileNetV2 | Agrees with MobileNetV2 |", "|---|---|---|---|"]
    base_ms = sum(r["ms"] for r in per_model["mobilenetv2"]) / len(loaded)
    for name in predictor.models:
        ms = sum(r["ms"] for r in per_model[name]) / len(loaded)
        agree = sum(a["label"] == b["label"] for a, b in zip(per_model[name], per_model["mobilenetv2"]))
        lines.append(f"| {MODEL_LABELS[name]} | {ms:.1f} | {ms / base_ms:.2f}x | {agree}/{len(loaded)} |")
    header = ["file"] + [h for name in predictor.models for h in (MODEL_LABELS[name], f"{MODEL_LABELS[name]} ms")]
    return "\n".join(lines), gr.update(value=table, headers=header)


# ---------------------------------------------------------------------------
# About tab
# ---------------------------------------------------------------------------

def about_markdown():
    text = ["### What this demo runs",
            f"Three ImageNet-pretrained CNNs fine-tuned to classify a leaf photo as **healthy** or **diseased** "
            f"(corn, *Zea mays*), using the final training recipe with seed 42: checkpoints "
            f"`saved_models/{predictor.checkpoint_tag}/`. Each photo goes through the same preprocessing as in "
            "the evaluation: resize to 224x224, Gaussian blur (radius 1.5), ImageNet normalization.", ""]
    if os.path.isfile(METRICS_PATH):
        import json
        with open(METRICS_PATH, encoding="utf-8") as f:
            models = json.load(f)["models"]
        n_test = sum(sum(r) for r in next(iter(models.values()))["confusion_matrix"])
        text += [f"### Results on the {n_test:,}-image test set",
                 "| Model | Accuracy [95% CI] | 5-fold CV | Parameters | File size | GFLOPs | CPU ms |",
                 "|---|---|---|---|---|---|---|"]
        for name, e in models.items():
            ci, p, cv = e["accuracy_wilson_ci"], e["profile"], e.get("cross_validation") or {}
            cv_text = f"{cv['accuracy_mean']:.2%} ± {cv['accuracy_std']:.2%}" if cv else "n/a"
            gflops = f"{p['flops'] / 1e9:.2f}" if "flops" in p else "n/a"
            cpu = f"{p['cpu_latency_ms_mean']:.1f}" if "cpu_latency_ms_mean" in p else "n/a"
            text.append(f"| {MODEL_LABELS.get(name, name)} | {e['test_metrics']['accuracy']:.2%} "
                        f"[{ci['low']:.2%}, {ci['high']:.2%}] | {cv_text} | {p['params']:,} | "
                        f"{p['size_mb']:.1f} MB | {gflops} | {cpu} |")
        text.append("")
    text += ["### Use it as a triage aid",
             "Treat a *healthy* answer with more caution than a *diseased* one: the error analysis "
             "(outputs/runs/corn-final/error_analysis/) shows how many diseased test leaves each model called "
             "healthy. Results below the confidence threshold are marked **uncertain**.", "",
             "### Limits", OUT_OF_SCOPE_NOTE]
    return "\n".join(text)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def build_ui():
    choices = [MODEL_LABELS[n] for n in predictor.models]
    with gr.Blocks(title="DS16 Leaf Health Demo") as ui:
        gr.Markdown("# Leaf health check\nCorn (*Zea mays*) leaves: **healthy** or **diseased**. "
                    "Runs offline on this computer.")
        with gr.Tab("Single photo"):
            with gr.Row():
                with gr.Column():
                    s_image = gr.Image(type="pil", label="Leaf photo", sources=["upload", "clipboard"])
                    s_model = gr.Dropdown(choices, value=choices[0], label="Model")
                    s_heat = gr.Checkbox(value=True, label="Show where the model looked (Grad-CAM)")
                    s_thresh = gr.Slider(0.5, 0.99, value=DEFAULT_THRESHOLD, step=0.01, label="Uncertain below")
                    s_go = gr.Button("Check leaf", variant="primary")
                with gr.Column():
                    s_verdict = gr.Markdown()
                    s_probs = gr.Label(label="Probabilities", num_top_classes=2)
                    s_picture = gr.Image(type="pil", label="Model input (224x224), heatmap if selected")
            gr.Markdown(f"*{OUT_OF_SCOPE_NOTE}*")
            s_go.click(run_single, [s_image, s_model, s_heat, s_thresh], [s_probs, s_verdict, s_picture])

        with gr.Tab("Batch"):
            b_files = gr.File(file_count="multiple", file_types=["image", ".zip"], label="Photos or a .zip")
            with gr.Row():
                b_model = gr.Dropdown(choices, value=choices[0], label="Model")
                b_thresh = gr.Slider(0.5, 0.99, value=DEFAULT_THRESHOLD, step=0.01, label="Uncertain below")
            b_go = gr.Button("Check all", variant="primary")
            b_summary = gr.Markdown()
            b_gallery = gr.Gallery(label="Results", columns=6, height="auto")
            b_table = gr.Dataframe(headers=["file", "prediction", "confidence", "p_diseased", "flag", "ms_per_image"],
                                   label="Table", wrap=True)
            b_csv = gr.File(label="Download CSV")
            b_go.click(run_batch, [b_files, b_model, b_thresh], [b_gallery, b_summary, b_table, b_csv])

        with gr.Tab("Compare models"):
            gr.Markdown("The same photos through MobileNetV2, ResNet18 and VGG16, timed one photo at a time.")
            c_files = gr.File(file_count="multiple", file_types=["image", ".zip"], label="Photos or a .zip")
            c_go = gr.Button("Compare", variant="primary")
            c_summary = gr.Markdown()
            c_table = gr.Dataframe(label="Per photo", wrap=True)
            c_go.click(run_compare, [c_files], [c_summary, c_table])

        with gr.Tab("About"):
            gr.Markdown(about_markdown())
    return ui


def main():
    global predictor
    parser = argparse.ArgumentParser(description="DS16 defense demo GUI.")
    parser.add_argument("--checkpoint-tag", default=DEFAULT_CHECKPOINT_TAG)
    parser.add_argument("--device", default="cpu", help="cpu (default; phone-like) or cuda.")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CPU threads (default 4).")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    args = parser.parse_args()

    print("Loading models ...", flush=True)
    predictor = Predictor(checkpoint_tag=args.checkpoint_tag, device=args.device, threads=args.threads)
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
