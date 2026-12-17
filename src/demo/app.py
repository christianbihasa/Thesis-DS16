"""Defense demo GUI: what the system does with a new corn leaf photo, step by step through the system
architecture (Module 1 -> Module 2 -> Module 3 -> output), for one photo or several.

    python -m src.demo.app                      # opens http://127.0.0.1:7860 in the browser

Runs fully offline on this machine (no share link, no analytics, no web fonts). Uses the corn-only
revision's seed-42 checkpoints, saved_models/corn-abl-<ablation winner>-s42/ (corn-abl-A-s42): the models
behind the corn-final holdout numbers; src/demo/parity_check.py shows the demo reproduces those predictions.
"""

import argparse
import json
import os
import sys

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import gradio as gr  # noqa: E402

from src.demo.inference import DEFAULT_CHECKPOINT_TAG, DEFAULT_THREADS, Predictor  # noqa: E402
from src.demo.system_trace import MODEL_LABELS, SystemContext  # noqa: E402
from src.demo.walkthrough_ui import CSS, build_walkthrough_tabs  # noqa: E402

METRICS_PATH = os.path.join(REPO_ROOT, "outputs", "runs", "corn-final", "performance_metrics.json")

OUT_OF_SCOPE_NOTE = (
    "The models answer *healthy* or *diseased* for **any** photo, including ones that are not a corn leaf. "
    "They were trained and tested on public dataset photos, so photos taken differently (lighting, "
    "background, distance) may be less reliable."
)

# Light theme with local fonts only (no web fonts: the demo must run offline).
THEME = gr.themes.Soft(primary_hue="green", secondary_hue="blue", neutral_hue="slate",
                       font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"])
# Always show the light version (the figures are drawn on white), whatever the computer's setting.
FORCE_LIGHT = """() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'light') { url.searchParams.set('__theme', 'light'); window.location.replace(url.href); }
}"""

predictor = None  # set in main()
system = None  # SystemContext for the walkthrough tabs, set in main()


def about_markdown():
    text = ["### The models in this demo",
            f"MobileNetV2, ResNet18 and VGG16, each pretrained on ImageNet and fine-tuned on the corn (*Zea mays*) "
            f"dataset of the corn-only revision to answer **healthy** or **diseased**: configuration A, seed 42, "
            f"checkpoints `saved_models/{predictor.checkpoint_tag}/`. Every photo is pre-processed as in the "
            "evaluation: resize to 224 × 224, Gaussian blur (radius 1.5), ImageNet normalization.", ""]
    if os.path.isfile(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            models = json.load(f)["models"]
        n_test = sum(sum(r) for r in next(iter(models.values()))["confusion_matrix"])
        text += [f"### Results on the {n_test:,} corn test photos (corn-final)",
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
             "(`outputs/runs/corn-final/error_analysis/`) shows how many diseased test leaves each model called "
             "healthy. Answers below 95% confidence are marked **uncertain**.", "",
             "### Limits", OUT_OF_SCOPE_NOTE]
    return "\n".join(text)


def build_ui():
    with gr.Blocks(title="DS16 Corn Leaf Health Demo") as ui:
        gr.HTML("<div class='app-banner'><h1>Corn leaf health check</h1><span>How the system handles a new "
                "corn (<i>Zea mays</i>) leaf photo: pre-processing, three fine-tuned models (MobileNetV2, ResNet18, "
                "VGG16) and a results profile.</span></div>")
        with gr.Tabs() as tabs:
            build_walkthrough_tabs(system, tabs)
            with gr.Tab("About the models", id="about"):
                gr.Markdown(about_markdown())
    return ui


def main():
    global predictor, system
    parser = argparse.ArgumentParser(description="DS16 defense demo GUI.")
    parser.add_argument("--checkpoint-tag", default=DEFAULT_CHECKPOINT_TAG)
    parser.add_argument("--device", default="cpu", help="cpu (default; phone-like) or cuda.")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CPU threads (default 4).")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    args = parser.parse_args()

    print("Loading models ...", flush=True)
    predictor = Predictor(checkpoint_tag=args.checkpoint_tag, device=args.device, threads=args.threads)
    print("Loading the walkthrough (corn test-set profile from Module 3's saved results and the image cache) ...",
          flush=True)
    system = SystemContext(predictor)
    for note in system.messages:
        print("NOTE:", note)
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=not args.no_browser,
        css=CSS, theme=THEME, js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
