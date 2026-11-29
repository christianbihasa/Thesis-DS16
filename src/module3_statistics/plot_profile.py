"""Figure IV.15: computational profile of the three models (parameters, checkpoint size, FLOPs,
CPU and GPU latency at batch size 1), read from outputs/runs/<tag>/performance_metrics.json.

    python -m src.module3_statistics.plot_profile --tag corn-final
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
MODELS = ("mobilenetv2", "resnet18", "vgg16")
LABELS = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}
# MobileNetV2 (the model under test) in a strong blue, the two baselines in greys.
COLORS = {"mobilenetv2": "#2563a8", "resnet18": "#9aa3ad", "vgg16": "#5f6b78"}

PANELS = (  # key, std key, title, scale, number format
    ("params", None, "Parameters\n(millions)", 1e-6, "{:.2f}"),
    ("size_mb", None, "Checkpoint\nsize (MB)", 1, "{:.2f}"),
    ("flops", None, "GFLOPs per\n224×224 image", 1e-9, "{:.3f}"),
    ("cpu_latency_ms_mean", "cpu_latency_ms_std", "CPU latency\n(ms, 4 threads)", 1, "{:.2f}"),
    ("latency_ms_mean", "latency_ms_std", "GPU latency\n(ms)", 1, "{:.3f}"),
)


def main(tag):
    run_dir = os.path.join(REPO_ROOT, "outputs", "runs", tag)
    with open(os.path.join(run_dir, "performance_metrics.json"), encoding="utf-8") as f:
        pm = json.load(f)
    prof = {m: pm["models"][m]["profile"] for m in MODELS}

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(6.5, 2.8), layout="constrained")
    x = range(len(MODELS))
    for ax, (key, std_key, title, scale, fmt) in zip(axes, PANELS):
        vals = [prof[m][key] * scale for m in MODELS]
        errs = [prof[m][std_key] * scale for m in MODELS] if std_key else None
        ax.bar(x, vals, color=[COLORS[m] for m in MODELS], width=0.7,
               yerr=errs, capsize=2, error_kw={"elinewidth": 0.7, "ecolor": "#333333"})
        top = max(v + (e if errs else 0) for v, e in zip(vals, errs or [0] * 3))
        for i, v in enumerate(vals):
            ax.text(i, v + top * 0.05 + (errs[i] if errs else 0), fmt.format(v), ha="center", va="bottom", fontsize=6.5)
        ax.set_ylim(0, top * 1.25)
        ax.set_xticks(list(x), [LABELS[m] for m in MODELS], rotation=35, ha="right", fontsize=7)
        ax.set_title(title, fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=6.5)
    out_dir = os.path.join(run_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "computational_profile.png")
    fig.savefig(path, dpi=300, facecolor="white")
    print(f"Figure saved to {os.path.relpath(path, REPO_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default="corn-final")
    main(parser.parse_args().tag)
