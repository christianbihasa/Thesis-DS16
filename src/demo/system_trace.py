"""What the system does with one new corn leaf photo, step by step, for the demo's walkthrough tab.

The panel gives the system a photo and sees, in the order of the system architecture:

Everything comes from the corn-only revision (branch revision/corn-only): the corn manifest and split
lock, the seed-42 checkpoints of the configuration the corn ablation chose (saved_models/corn-abl-A-s42/,
checked by SHA-256 against the corn-final holdout record), and the corn-final results of Modules 2 and 3.

* Module 1 (pre-processing), live: the photo is resized to 224 x 224, blurred (r = 1.5) and
  normalized with the ImageNet statistics, by the evaluation's own code (transforms.py).
* Module 2 (the fine-tuned models), live: what each of MobileNetV2, ResNet18 and VGG16 picks up
  layer by layer, where it looked (Grad-CAM), and its answer as healthy : diseased percentages.
* Module 3 (results profile of this photo): the system's Module 3 measures applied to this photo:
  the three models compared on it (agreement, time, size), how reliable that confidence was on the
  455 test photos (calibration bins and error counts from the error analysis), and the photo's image
  properties (brightness, contrast, sharpness, closest dataset photo) against the test set, computed
  with Module 3's own functions.

Nothing here trains a model or writes to outputs/.
"""

import base64
import csv
import html
import io
import json
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from PIL import Image  # noqa: E402

from src.demo.gradcam import TARGET_LAYERS  # noqa: E402
from src.demo.inference import DISEASED, REPO_ROOT, checkpoint_path  # noqa: E402
from src.module1_preprocessing.transforms import (BLUR_RADIUS, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,  # noqa: E402
                                                  base_pipeline, eval_transform, load_rgb)
from src.module2_training.models import CLASS_NAMES  # noqa: E402
from src.module3_statistics.error_analysis import NEAR_DUP_BITS, dhash_bits, image_properties  # noqa: E402

MODEL_LABELS = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}
DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")
MANIFEST_PATH = os.path.join(DATASETS_ROOT, "manifest.csv")
CACHE_PATH = os.path.join(DATASETS_ROOT, "cache", "images_224_blur1.5.npy")
SPLIT_LOCK_PATH = os.path.join(REPO_ROOT, "outputs", "reports", "corn", "split_lock.json")
FINAL = os.path.join(REPO_ROOT, "outputs", "runs", "corn-final")
# Display only: answers below this confidence are labelled "uncertain"; every decision still uses the 50% rule.
# Set at 95%, the confidence level of the thesis's Wilson intervals. On the 455 corn test photos every answer at or
# above it was right (all three models), and all five of VGG16's errors were below it.
UNCERTAIN_BELOW = 0.95

# (module, short title) in the order of the system architecture.
STEPS = [
    (1, "Input photo"),
    (1, "Resize 224×224"),
    (1, "Gaussian blur"),
    (1, "Normalization"),
    (2, "Feature extraction"),
    (2, "Identification: healthy : diseased"),
    (3, "Model comparison"),
    (3, "Confidence and reliability"),
    (3, "Image profile"),
    (4, "Results profile"),
]
MODULE_NAMES = {1: "Module 1: Pre-processing", 2: "Module 2: Fine-tuned models",
                3: "Module 3: Results profile", 4: "System output"}

# Layers whose outputs are shown in "Feature extraction", early to late. The last one is the Grad-CAM
# layer (the same one the demo's Grad-CAM tab uses).
STAGES = {
    "mobilenetv2": [("block 3", lambda m: m.features[3]), ("block 6", lambda m: m.features[6]),
                    ("block 13", lambda m: m.features[13]), ("last conv", TARGET_LAYERS["mobilenetv2"])],
    "resnet18": [("layer1", lambda m: m.layer1), ("layer2", lambda m: m.layer2),
                 ("layer3", lambda m: m.layer3), ("layer4", TARGET_LAYERS["resnet18"])],
    "vgg16": [("conv2_2", lambda m: m.features[8]), ("conv3_3", lambda m: m.features[15]),
              ("conv4_3", lambda m: m.features[22]), ("conv5_3", TARGET_LAYERS["vgg16"])],
}
PROPERTY_NAMES = {"brightness": "Brightness", "contrast": "Contrast", "sharpness": "Sharpness"}
PROPERTY_HELP = {"brightness": "mean grey level, 0 to 255", "contrast": "spread of the grey levels",
                 "sharpness": "variance of the Laplacian"}

GREEN, RED, BLUE = "#2e7d32", "#c62828", "#1565c0"
HEALTHY_COLOR, DISEASED_COLOR = "#43a047", "#e53935"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fig_to_image(fig, dpi=110):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def short_source(source):
    return {"Acharya (Kaggle)": "Acharya", "TARI (Zenodo)": "TARI"}.get(source, source)


def short_label(status):
    return re.sub(r"^(MSV000|SETOTU)_", "", re.sub(r"^ZEAMX[_ ]", "", status or ""))


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def sha256_file(path, chunk_size=1024 * 1024):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def hf_energy(img):
    """Mean absolute Laplacian of the grey image: how much fine detail (and noise) it has."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(np.abs(lap).mean())


def detail_window(img, size=56):
    """Top-left corner of the size x size window with the most fine detail (for the blur zoom)."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    best, corner = -1.0, (0, 0)
    for y in range(0, g.shape[0] - size + 1, 14):
        for x in range(0, g.shape[1] - size + 1, 14):
            w = g[y:y + size, x:x + size]
            e = np.abs(np.diff(w, axis=0)).mean() + np.abs(np.diff(w, axis=1)).mean()
            if e > best:
                best, corner = e, (x, y)
    return corner


def _axis_image(ax, img, title=None, below=None, **kwargs):
    ax.imshow(img, **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    if below:
        ax.set_xlabel(below, fontsize=8)


# ---------------------------------------------------------------------------
# Everything that does not depend on the photo, loaded once
# ---------------------------------------------------------------------------

class SystemContext:
    def __init__(self, predictor):
        self.predictor = predictor
        self.models = predictor.models
        self.messages = []
        self._traces = {}

        self.manifest = []
        if os.path.isfile(MANIFEST_PATH):
            with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
                self.manifest = list(csv.DictReader(f))
        self.lock = _read_json(SPLIT_LOCK_PATH)
        self.test_indices = list(self.lock["test_indices"]) if self.lock else []
        self.metrics = _read_json(os.path.join(FINAL, "performance_metrics.json"))
        self.error_summary = _read_json(os.path.join(FINAL, "error_analysis", "summary.json")) or {}
        self.errors = {}
        errors_csv = os.path.join(FINAL, "error_analysis", "errors.csv")
        if os.path.isfile(errors_csv):
            with open(errors_csv, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.errors.setdefault(int(row["index"]), []).append(row)
        self.holdout, self.checkpoints = {}, {}
        for name in MODEL_LABELS:
            rec = _read_json(os.path.join(FINAL, "holdout", f"{name}.json"))
            if rec:
                self.holdout[name] = {it["index"]: it for it in rec["test_items"]}
            # The checkpoint loaded must be the one the corn-final holdout numbers came from.
            if name in self.models:
                path = checkpoint_path(name, predictor.checkpoint_tag)
                recorded = (rec or {}).get("checkpoint", {})
                digest = sha256_file(path)
                self.checkpoints[name] = {"tag": predictor.checkpoint_tag, "sha256": digest,
                                          "recorded_tag": recorded.get("tag"),
                                          "match": digest == recorded.get("sha256")}
                if not self.checkpoints[name]["match"]:
                    self.messages.append(f"{MODEL_LABELS[name]}: saved_models/{predictor.checkpoint_tag} is NOT the "
                                         f"checkpoint behind the corn-final holdout results "
                                         f"({recorded.get('tag')}).")

        # Module 3's image properties of the test photos, and the dHash of every dataset photo, both
        # from the Module 1 image cache (the same 224 x 224 blurred images Module 3 measured).
        self.test_props, self.dhash = {}, None
        if os.path.isfile(CACHE_PATH) and self.manifest:
            cache = np.load(CACHE_PATH, mmap_mode="r")
            if cache.shape[0] == len(self.manifest):
                props = [image_properties(np.asarray(cache[i])) for i in self.test_indices]
                wrong = set(self.errors)
                self.test_props = {
                    "all": {k: np.array([p[k] for p in props]) for k in PROPERTY_NAMES},
                    "wrong": {k: np.array([p[k] for i, p in zip(self.test_indices, props) if i in wrong])
                              for k in PROPERTY_NAMES},
                }
                # Like Module 3's near-duplicate check: compared with the photos the models learned from.
                self.train_indices = list(self.lock["train_indices"]) if self.lock else list(range(len(self.manifest)))
                self.dhash = np.array([dhash_bits(np.asarray(cache[i])) for i in self.train_indices])
                self.test_nearest = np.array([int((self.dhash != dhash_bits(np.asarray(cache[i]))).sum(axis=1).min())
                                              for i in self.test_indices])
        if self.dhash is None:
            self.messages.append("Image cache not found: the image-profile step cannot compare with the dataset.")
        self.samples = self._pick_samples()

    def _pick_samples(self):
        """Test photos to try when no new photo is at hand: per source label one that every model gets
        right (two for the larger Acharya labels), and every test photo a model got wrong."""
        if not (self.lock and self.holdout):
            return []
        samples, per_group = [], Counter()
        for i in self.test_indices:
            row = self.manifest[i]
            key = (row["source"], row["disease_status"])
            ok = all(i in h and h[i]["y_pred"] == h[i]["y_true"] for h in self.holdout.values())
            if ok and i not in self.errors and per_group[key] < (2 if row["source"].startswith("Acharya") else 1):
                per_group[key] += 1
                samples.append({"kind": "dataset", "index": i,
                                "label": f"Test photo · {short_source(row['source'])} · "
                                         f"{short_label(row['disease_status'])} · #{i}"})
        samples.sort(key=lambda s: (self.manifest[s["index"]]["source"],
                                    int(self.manifest[s["index"]]["binary_label"]),
                                    self.manifest[s["index"]]["disease_status"]))
        for i in sorted(self.errors):
            row = self.manifest[i]
            who = ", ".join(MODEL_LABELS.get(e["model"], e["model"]) for e in self.errors[i])
            samples.append({"kind": "dataset", "index": i,
                            "label": f"Test photo a model got wrong ({who}) · {short_source(row['source'])} · "
                                     f"{short_label(row['disease_status'])} · #{i}"})
        return samples

    def sample_by_label(self, label):
        return next((s for s in self.samples if s["label"] == label), None)

    def sample_path(self, sample):
        return os.path.join(DATASETS_ROOT, self.manifest[sample["index"]]["file_path"])

    def trace(self, item):
        key = ("dataset", item["index"]) if item["kind"] == "dataset" else \
            ("file", item["path"], os.path.getmtime(item["path"]))
        if key not in self._traces:
            self._traces[key] = Trace(self, item)
        return self._traces[key]


# ---------------------------------------------------------------------------
# One photo through the system
# ---------------------------------------------------------------------------

class Trace:
    def __init__(self, ctx, item):
        self.ctx = ctx
        self.item = item
        self._figs = {}
        self.index = item.get("index")
        if item["kind"] == "dataset":
            self.path = ctx.sample_path(item)
            self.row = ctx.manifest[self.index]
            self.true = int(self.row["binary_label"])
        else:
            self.path, self.row, self.true = item["path"], None, None
        self.name = item.get("name") or os.path.basename(self.path)

        # Module 1, one transform at a time (the evaluation pipeline).
        self.raw = load_rgb(self.path)
        resize, blur = base_pipeline.transforms
        self.resized = resize(self.raw)
        self.blurred = blur(self.resized)
        self.tensor = eval_transform(self.blurred)
        self.hf_before, self.hf_after = hf_energy(self.resized), hf_energy(self.blurred)

        # Module 2, live.
        self.model_out = {name: self._run_model(name, model) for name, model in ctx.models.items()}

        # Module 3 image properties (same function, same 224 x 224 blurred image as the error analysis).
        blurred = np.asarray(self.blurred)
        self.props = image_properties(blurred)
        self.nearest = None
        if ctx.dhash is not None:
            d = (ctx.dhash != dhash_bits(blurred)).sum(axis=1)
            j = int(d.argmin())
            i = ctx.train_indices[j]
            self.nearest = {"index": i, "distance": int(d[j]), "row": ctx.manifest[i],
                            "share_closer": float((ctx.test_nearest < d[j]).mean())}

    def _run_model(self, name, model):
        predictor = self.ctx.predictor
        batch = self.tensor.unsqueeze(0)
        times = []
        for _ in range(3):
            probs, ms = predictor.predict_tensor(name, batch)
            times.append(ms)
        p_dis = float(probs[0][DISEASED])
        pred = int(probs[0].argmax())

        captured, grads, handles = {}, {}, []
        stages = STAGES[name]
        for k, (_, get) in enumerate(stages):
            def keep(_m, _i, out, k=k):
                captured[k] = out
                if k == len(stages) - 1:
                    out.register_hook(lambda g: grads.__setitem__("g", g))
            handles.append(get(model).register_forward_hook(keep))
        try:
            with torch.enable_grad():
                logits = model(batch.to(predictor.device))
                model.zero_grad(set_to_none=True)
                logits[0, pred].backward()
        finally:
            for h in handles:
                h.remove()
        maps = []
        for k, (label, _) in enumerate(stages):
            a = captured[k].detach()[0].cpu()
            top = torch.argsort(a.mean(dim=(1, 2)), descending=True)[:8]
            mp = a[top].mean(dim=0).numpy()
            maps.append({"label": label, "shape": tuple(a.shape),
                         "map": (mp - mp.min()) / (mp.max() - mp.min() + 1e-8)})
        acts, g = captured[len(stages) - 1].detach(), grads["g"].detach()
        cam = torch.relu((g.mean(dim=(2, 3), keepdim=True) * acts).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=IMAGE_SIZE, mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = (cam / cam.max() if cam.max() > 0 else cam).cpu().numpy()
        model.zero_grad(set_to_none=True)
        saved = self.ctx.holdout.get(name, {}).get(self.index) if self.index is not None else None
        return {"p_diseased": p_dis, "pred": pred, "confidence": max(p_dis, 1 - p_dis),
                "logits": [float(v) for v in logits[0].detach().cpu()], "ms": float(np.median(times)),
                "maps": maps, "cam": cam, "saved": saved}

    # -- shared bits -------------------------------------------------------

    @property
    def label_text(self):
        return CLASS_NAMES[self.true] if self.true is not None else "unknown"

    def verdicts(self):
        return {n: CLASS_NAMES[o["pred"]] for n, o in self.model_out.items()}

    def majority(self):
        return Counter(self.verdicts().values()).most_common(1)[0]

    def overlay(self, name, alpha=0.45):
        base = np.asarray(self.resized, dtype=np.float32) / 255.0
        colored = colormaps["turbo"](self.model_out[name]["cam"])[..., :3]
        return np.clip((1 - alpha) * base + alpha * colored, 0, 1)

    def reliability(self, name):
        """The error analysis' calibration bin that this photo's confidence falls in."""
        cal = (self.ctx.error_summary.get("calibration") or {}).get(name)
        if not cal:
            return None
        conf = self.model_out[name]["confidence"]
        return next((b for b in cal["bins"]
                     if b["low"] <= conf < b["high"] or (b["high"] >= 0.999 and conf >= b["low"])), None)

    def property_flags(self):
        """Properties outside the range of the test photos (conditions the models were not tested under)."""
        flags = []
        allp = self.ctx.test_props.get("all")
        if allp:
            for k, v in self.props.items():
                if v < float(allp[k].min()):
                    flags.append(f"{PROPERTY_NAMES[k].lower()} below every test photo")
                elif v > float(allp[k].max()):
                    flags.append(f"{PROPERTY_NAMES[k].lower()} above every test photo")
        return flags

    def step(self, i):
        """(markdown, PIL figure or None) for step i of STEPS."""
        md, fig_fn = STEP_FUNCTIONS[i](self)
        if fig_fn is not None and i not in self._figs:
            self._figs[i] = fig_to_image(fig_fn())
        return md, self._figs.get(i)

    def summary_row(self):
        row = [self.item.get("label", self.name), self.label_text]
        for o in self.model_out.values():
            mark = "" if self.true is None else (" ✓" if o["pred"] == self.true else " ✗")
            row.append(f"{CLASS_NAMES[o['pred']]}{mark} · {1 - o['p_diseased']:.1%} : {o['p_diseased']:.1%}")
        label, n = self.majority()
        row.append(f"{label} ({n}/{len(self.model_out)})")
        row.append("; ".join(self.property_flags()) or "within the test photos' range")
        return row

    def card(self):
        """Input and the three Grad-CAMs (for the several-photos gallery)."""
        fig, axes = plt.subplots(2, 2, figsize=(5.4, 5.8))
        axes = axes.ravel()
        _axis_image(axes[0], self.resized, title="input" if self.true is None else f"input (true: {self.label_text})")
        for ax, (name, o) in zip(axes[1:], self.model_out.items()):
            _axis_image(ax, self.overlay(name), title=f"{MODEL_LABELS[name]}: {CLASS_NAMES[o['pred']]} "
                                                      f"{o['confidence']:.1%}")
            ax.title.set_color(HEALTHY_COLOR if o["pred"] == 0 else DISEASED_COLOR)
        fig.tight_layout()
        return fig_to_image(fig, dpi=90)

    def report_html(self):
        """All steps as one self-contained HTML page (text and figures)."""
        try:
            from markdown_it import MarkdownIt
            render = MarkdownIt("commonmark").enable("table").render
        except ImportError:  # pragma: no cover
            def render(text):
                return f"<pre>{html.escape(text)}</pre>"
        parts = [f"<h1>DS16: how the system handles {html.escape(self.name)}</h1>"]
        for i, (module, _) in enumerate(STEPS):
            md, img = self.step(i)
            parts.append(f"<section><p class='module'>{MODULE_NAMES[module]}</p>{render(md)}")
            if img is not None:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                parts.append(f"<img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>")
            parts.append("</section>")
        style = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:auto;padding:20px;color:#222}"
                 "section{border-top:1px solid #ddd;padding:12px 0}img{max-width:100%}"
                 "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px;font-size:14px}"
                 ".module{color:#666;font-size:13px;margin:0}")
        return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>DS16 walkthrough</title>"
                f"<style>{style}</style></head><body>{''.join(parts)}</body></html>")


# ---------------------------------------------------------------------------
# The steps: each returns (markdown, function drawing its figure, or None)
# ---------------------------------------------------------------------------

def step_input(t):
    w, h = t.raw.size
    if t.row:
        origin = (f"A photo from the **test split** ({t.row['source']}, folder *{short_label(t.row['disease_status'])}*): "
                  f"the models never saw it in training. Its true class is known: **{t.label_text}**.")
    else:
        origin = ("A **new photo**: not from the datasets, so the models have never seen it, and its true class is "
                  "unknown to the system.")
    md = f"""### Input: a corn leaf photo
**What the system does.** It takes an RGB photo of a corn (*Zea mays*) leaf, of any size, and passes it to Module 1.

**This photo:** `{t.name}`, {w:,} × {h:,} px ({w * h / 1e6:.1f} megapixels). {origin}
"""

    def fig():
        f, ax = plt.subplots(figsize=(6, 4.2))
        _axis_image(ax, t.raw, title=f"{t.name}  ·  {w} × {h} px")
        return f
    return md, fig


def step_resize(t):
    w, h = t.raw.size
    md = f"""### Module 1 · Resize to 224 × 224 pixels
**What the system does.** `transforms.Resize((224, 224))` (bilinear, with antialiasing) scales the photo to the
224 × 224 input size the ImageNet-pretrained networks expect. Width and height are scaled separately, so a photo that
is not square is slightly stretched.

**This photo:** {w:,} × {h:,} px → **224 × 224 px** (width × {224 / w:.3f}, height × {224 / h:.3f}).
{w * h:,} pixels become 50,176, about {w * h / 50176:,.0f} times fewer.
"""

    def fig():
        f, axes = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [max(w / h, 0.6), 1]})
        _axis_image(axes[0], t.raw, title=f"original  {w} × {h} px")
        _axis_image(axes[1], t.resized, title="resized  224 × 224 px")
        return f
    return md, fig


def step_blur(t):
    drop = 1 - t.hf_after / t.hf_before if t.hf_before else 0
    md = f"""### Module 1 · Gaussian blur (r = {BLUR_RADIUS})
**What the system does.** A Gaussian blur with radius {BLUR_RADIUS} smooths sensor noise and JPEG artefacts, so the
models respond to the leaf's colour and lesion patterns rather than to pixel-level noise.

**This photo:** fine detail (mean |Laplacian| of the grey image) goes from **{t.hf_before:.1f}** to
**{t.hf_after:.1f}**, {drop:.0%} less. The yellow box marks the most detailed part, enlarged on the right.
"""

    def fig():
        x, y = detail_window(t.resized)
        f, axes = plt.subplots(1, 4, figsize=(12, 3.3))
        for ax, img, title in ((axes[0], t.resized, "before blur"),
                               (axes[1], t.blurred, f"after blur (r = {BLUR_RADIUS})")):
            _axis_image(ax, img, title=title)
            ax.add_patch(plt.Rectangle((x, y), 56, 56, fill=False, color="yellow", lw=1.5))
        _axis_image(axes[2], t.resized.crop((x, y, x + 56, y + 56)), title="detail before (×4)", interpolation="nearest")
        _axis_image(axes[3], t.blurred.crop((x, y, x + 56, y + 56)), title="detail after (×4)", interpolation="nearest")
        return f
    return md, fig


def step_normalize(t):
    before = np.asarray(t.blurred, dtype=np.float32) / 255.0
    after = t.tensor.numpy()
    rows = [[name, f"{IMAGENET_MEAN[c]:.3f}", f"{IMAGENET_STD[c]:.3f}", f"{before[..., c].mean():.3f}",
             f"{after[c].mean():+.3f}", f"{after[c].min():+.2f} to {after[c].max():+.2f}"]
            for c, name in enumerate(("red", "green", "blue"))]
    md = f"""### Module 1 · Tensor conversion and ImageNet normalization
**What the system does.** `ToTensor()` turns the 224 × 224 RGB image into numbers between 0 and 1, and
`Normalize(mean, std)` rescales each colour channel as **(value − mean) / std** using the ImageNet statistics, the same
statistics the pretrained networks were trained on. This ends Module 1.

**This photo** is now a tensor of shape **[1, 3, 224, 224]**: {after.size:,} numbers, one per channel and pixel.

{md_table(["Channel", "ImageNet mean", "ImageNet std", "Photo mean before", "Photo mean after", "Range after"], rows)}
"""

    def fig():
        f, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        disp = after.transpose(1, 2, 0)
        _axis_image(axes[0], (disp - disp.min()) / (disp.max() - disp.min()),
                    title="normalized tensor (rescaled to show)")
        for c, color in enumerate(("#d32f2f", "#388e3c", "#1976d2")):
            axes[1].hist(before[..., c].ravel(), bins=64, color=color, alpha=0.45)
            axes[2].hist(after[c].ravel(), bins=64, color=color, alpha=0.45)
        axes[1].set_title("pixel values before (0 to 1)", fontsize=9)
        axes[2].set_title("after (value − mean) / std", fontsize=9)
        axes[2].axvline(0, color="black", lw=0.8, ls=":")
        for ax in axes[1:]:
            ax.set_yticks([])
            ax.tick_params(labelsize=8)
        return f
    return md, fig


def step_features(t):
    lines = [f"- **{MODEL_LABELS[n]}**: " + " → ".join(f"{m['shape'][1]}×{m['shape'][2]}×{m['shape'][0]}"
                                                      for m in o["maps"])
             for n, o in t.model_out.items()]
    md = f"""### Module 2 · Feature extraction: how each model looks at the photo
**What the system does.** Each fine-tuned network passes the tensor through its layers. Early layers (left) keep fine
detail and respond to edges, veins and colour changes; deeper layers (right) are coarser and respond to larger
patterns such as lesions, streaks and yellowing. Each panel averages the 8 most active channels of that layer (yellow
= strong response). The last column, **Grad-CAM**, shows which regions raised the score of the answer the model gave:
bright = where the evidence came from.

**This photo** (feature map size: height × width × channels):
{chr(10).join(lines)}
"""

    def fig():
        names = list(t.model_out)
        f, axes = plt.subplots(len(names), 6, figsize=(14, 2.55 * len(names)))
        for r, name in enumerate(names):
            o = t.model_out[name]
            _axis_image(axes[r][0], t.blurred, title="input 224×224" if r == 0 else None)
            axes[r][0].set_ylabel(MODEL_LABELS[name], fontsize=10)
            for c, m in enumerate(o["maps"], start=1):
                _axis_image(axes[r][c], m["map"], cmap="viridis", interpolation="nearest",
                            title=f"{m['label']}  {m['shape'][1]}×{m['shape'][2]}×{m['shape'][0]}")
            _axis_image(axes[r][5], t.overlay(name), title=f"Grad-CAM: {CLASS_NAMES[o['pred']]}")
        f.tight_layout()
        return f
    return md, fig


def step_identify(t):
    rows = []
    for name, o in t.model_out.items():
        flag = " (uncertain)" if o["confidence"] < UNCERTAIN_BELOW else ""
        correct = "" if t.true is None else (" ✓" if o["pred"] == t.true else " ✗")
        rows.append([MODEL_LABELS[name], f"{o['logits'][0]:+.2f} / {o['logits'][1]:+.2f}",
                     f"**{1 - o['p_diseased']:.2%}**", f"**{o['p_diseased']:.2%}**",
                     f"**{CLASS_NAMES[o['pred']].upper()}**{flag}{correct}", f"{o['ms']:.1f} ms"])
    dev = t.ctx.predictor.device.type.upper()
    truth = f"true class: **{t.label_text}**" if t.true is not None else "true class unknown"
    ck = t.ctx.checkpoints
    ok = ck and all(c["match"] for c in ck.values())
    models_line = (f"The models are the corn-only seed-42 checkpoints `saved_models/{t.ctx.predictor.checkpoint_tag}/` "
                   + ("(SHA-256 identical to the checkpoints behind the corn-final holdout results)." if ok else
                      "(**WARNING: not the checkpoints behind the corn-final holdout results**)."))
    md = f"""### Module 2 · Identification: healthy : diseased
**What the system does.** Each model's last layer gives two scores (logits), one for *healthy* and one for
*diseased*. Softmax turns them into two percentages that add up to 100%. The answer is the larger one, i.e.
**diseased when P(diseased) ≥ 50%**, the rule behind every result in the thesis. Below {UNCERTAIN_BELOW:.0%}
confidence the demo marks the answer *uncertain* (display only). {models_line}

**This photo** ({truth}; time = median of three runs, batch size 1, {dev}):

{md_table(["Model", "Logits healthy / diseased", "Healthy", "Diseased", "Answer", "Time"], rows)}
"""
    saved = [o for o in t.model_out.values() if o["saved"]]
    if saved:
        same = all(o["saved"]["y_pred"] == o["pred"] for o in saved)
        diff = max(abs(o["saved"]["p_diseased"] - o["p_diseased"]) for o in saved)
        md += (f"\nThis is a test photo, so the thesis's holdout test already classified it: the answers here are "
               f"**{'the same' if same else 'NOT the same'}** (largest difference in P(diseased): {diff:.1e}).\n")

    def fig():
        names = list(t.model_out)[::-1]
        f, ax = plt.subplots(figsize=(9, 2.9))
        for y, n in enumerate(names):
            o = t.model_out[n]
            p = o["p_diseased"]
            ax.barh(y, 1 - p, color=HEALTHY_COLOR, height=0.6)
            ax.barh(y, p, left=1 - p, color=DISEASED_COLOR, height=0.6)
            if 1 - p >= 0.14:
                ax.text((1 - p) / 2, y, f"healthy {1 - p:.1%}", ha="center", va="center", color="white", fontsize=9,
                        fontweight="bold")
            if p >= 0.14:
                ax.text(1 - p / 2, y, f"diseased {p:.1%}", ha="center", va="center", color="white", fontsize=9,
                        fontweight="bold")
            ax.text(1.01, y, CLASS_NAMES[o["pred"]].upper(), va="center", fontsize=9, fontweight="bold",
                    color=HEALTHY_COLOR if o["pred"] == 0 else DISEASED_COLOR)
        ax.axvline(0.5, color="black", ls="--", lw=1)
        ax.set_yticks(range(len(names)), [MODEL_LABELS[n] for n in names])
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("← healthy                    diseased →", fontsize=9)
        ax.tick_params(labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        return f
    return md, fig


def step_compare(t):
    models = (t.ctx.metrics or {}).get("models", {})
    label, n = t.majority()
    ps = [o["p_diseased"] for o in t.model_out.values()]
    rows = []
    for name, o in t.model_out.items():
        prof = models.get(name, {}).get("profile", {})
        rows.append([MODEL_LABELS[name], f"{CLASS_NAMES[o['pred']]} ({o['confidence']:.1%})", f"{o['ms']:.1f} ms",
                     f"{prof.get('cpu_latency_ms_mean', float('nan')):.1f} ms", f"{prof.get('params', 0) / 1e6:.1f} M",
                     f"{prof.get('size_mb', float('nan')):.1f} MB", f"{prof.get('flops', 0) / 1e9:.2f}"])
    fastest = min(t.model_out, key=lambda k: t.model_out[k]["ms"])
    agree = ("**all three models agree**" if n == len(t.model_out)
             else f"**the models disagree**: {n} of {len(t.model_out)} say")
    md = f"""### Module 3 · Model comparison on this photo
**What the system does.** Module 3 compares MobileNetV2, ResNet18 and VGG16 on the same inputs, for accuracy and for
resource efficiency (time, parameters, file size, FLOPs). Here the comparison is made on this one photo.

**This photo:** {agree} **{label}**. P(diseased) ranges from {min(ps):.1%} to {max(ps):.1%} across the models, and
{MODEL_LABELS[fastest]} answered fastest.

{md_table(["Model", "Answer", "Time, this photo", "CPU time in the thesis (mean of 100)", "Parameters", "File size",
           "GFLOPs"], rows)}
"""

    def fig():
        names = list(t.model_out)
        f, axes = plt.subplots(1, 2, figsize=(11, 2.8))
        colors = ["#43a047", "#1e88e5", "#8e24aa"][:len(names)]
        p = [t.model_out[n]["p_diseased"] for n in names]
        ms = [t.model_out[n]["ms"] for n in names]
        axes[0].bar([MODEL_LABELS[n] for n in names], p, color=colors, width=0.55)
        axes[0].axhline(0.5, color="black", ls="--", lw=1)
        axes[0].set_ylim(0, 1.1)
        axes[0].set_title("P(diseased) on this photo", fontsize=9)
        axes[1].bar([MODEL_LABELS[n] for n in names], ms, color=colors, width=0.55)
        axes[1].set_ylim(0, max(ms) * 1.2)
        axes[1].set_title(f"time on this photo (ms, {t.ctx.predictor.device.type.upper()})", fontsize=9)
        for x, v in enumerate(p):
            axes[0].text(x, v, f"{v:.1%}", ha="center", va="bottom", fontsize=8)
        for x, v in enumerate(ms):
            axes[1].text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        for ax in axes:
            ax.tick_params(labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        f.tight_layout()
        return f
    return md, fig


def step_reliability(t):
    s = t.ctx.error_summary
    et = s.get("error_types", {})
    rows = []
    for name, o in t.model_out.items():
        b = t.reliability(name)
        e = et.get(name, {})
        if o["pred"] == 1:
            risk = f"false alarm: {e.get('false_positives', 0)} of {e.get('n_healthy', 0)} healthy test photos"
        else:
            risk = f"missed disease: {e.get('false_negatives', 0)} of {e.get('n_diseased', 0)} diseased test photos"
        rows.append([MODEL_LABELS[name], f"{o['confidence']:.1%}",
                     f"{b['low']:.0%} to {b['high']:.0%}: {b['n']} photo{'s' if b['n'] != 1 else ''}" if b else "none",
                     f"{round(b['accuracy'] * b['n'])} of {b['n']} ({b['accuracy']:.1%})" if b else "-", risk])
    md = f"""### Module 3 · Confidence and reliability
**What the system does.** Module 3's error analysis checks whether each model's confidence can be trusted. It groups
the {s.get('n_test', 455)} test photos by how confident the model was (calibration bins of 5 points) and counts how
often the model was right in each group. It also counts the two kinds of error: a **missed disease** (diseased leaf
called healthy) and a **false alarm** (healthy leaf called diseased).

**This photo:** each model's confidence, and how that model did on the test photos where it was about as confident.
The last column is the kind of mistake that would apply if this answer were wrong, and how often the model made it.

{md_table(["Model", "Confidence on this photo", "Test photos with similar confidence", "Right on them",
           "If wrong, the mistake is a"], rows)}
"""
    unsure = [MODEL_LABELS[n] for n, o in t.model_out.items() if o["confidence"] < UNCERTAIN_BELOW]
    if unsure:
        md += (f"\n**{', '.join(unsure)} {'is' if len(unsure) == 1 else 'are'} unsure about this photo** (below "
               f"{UNCERTAIN_BELOW:.0%}). On the 455 corn test photos every answer at or above {UNCERTAIN_BELOW:.0%} "
               "was right, and only 4 to 10 per model fell below it, so treat this answer as a prompt to have the "
               "leaf checked.\n")
    return md, None


def step_image_profile(t):
    tp = t.ctx.test_props
    rows = []
    if tp:
        for k, v in t.props.items():
            a, w = tp["all"][k], tp["wrong"][k]
            rows.append([f"{PROPERTY_NAMES[k]} ({PROPERTY_HELP[k]})", f"**{v:.1f}**", f"{a.min():.1f} to {a.max():.1f}",
                         f"{np.median(a):.1f}", f"{(a < v).mean():.0%}", f"{w.mean():.1f}" if len(w) else "-"])
    flags = t.property_flags()
    if flags:
        verdict = ("**outside the range of the test photos**: " + "; ".join(flags) + ". The models were never "
                   "tested on photos like this, so their answer is less certain to be right.")
    else:
        verdict = "every property is **within the range of the test photos**, the conditions the models were tested under."
    near, near_md = t.nearest, ""
    if near:
        nrow, tn = near["row"], t.ctx.test_nearest
        kind = (f"a **near-copy** of a training photo ({NEAR_DUP_BITS} or fewer of 64 bits different)"
                if near["distance"] <= NEAR_DUP_BITS else "**not a copy** of any training photo")
        near_md = (f"\n**Closest training photo** (Module 3's dHash near-duplicate check: a 64-bit fingerprint of the "
                   f"image's light and dark pattern): this photo is {kind}. The closest is "
                   f"`{os.path.basename(nrow['file_path'])}` ({short_source(nrow['source'])}, "
                   f"{short_label(nrow['disease_status'])}), **{near['distance']} of 64 bits** different. For the test "
                   f"photos the closest training photo is a median of {np.median(tn):.0f} bits away (range {tn.min()} to "
                   f"{tn.max()}); {near['share_closer']:.0%} of test photos are closer to the training photos than this one.")
    n_test = len(tp["all"]["brightness"]) if tp else 455
    md = f"""### Module 3 · Image profile
**What the system does.** Module 3's error analysis measures the brightness, contrast and sharpness of every test
photo (on the 224 × 224 blurred image) to see whether misclassified photos differ from the rest, and checks how close
test photos are to the training photos. Here the same measures are taken for this photo and placed among the
{n_test} test photos.

**This photo:** {verdict}

{md_table(["Property", "This photo", "Test photos, range", "Test photos, median", "Test photos below this one",
           "Misclassified test photos, mean"], rows) if rows else "Image cache not found: no comparison."}
{near_md}
"""
    if not tp:
        return md, None

    def fig():
        show_near = near is not None
        f, axes = plt.subplots(1, 4 if show_near else 3, figsize=(14 if show_near else 11, 2.9))
        for ax, k in zip(axes, PROPERTY_NAMES):
            ax.hist(tp["all"][k], bins=30, color="#90a4ae", label="test photos")
            if len(tp["wrong"][k]):
                ax.scatter(tp["wrong"][k], np.zeros(len(tp["wrong"][k])), color=RED, marker="x", zorder=3,
                           label="misclassified")
            ax.axvline(t.props[k], color=BLUE, lw=2, label="this photo")
            ax.set_title(PROPERTY_NAMES[k], fontsize=9)
            ax.set_yticks([])
            ax.tick_params(labelsize=8)
        axes[0].legend(fontsize=7, loc="upper right")
        if show_near:
            img = load_rgb(os.path.join(DATASETS_ROOT, near["row"]["file_path"]))
            _axis_image(axes[3], base_pipeline.transforms[0](img),
                        title=f"closest training photo ({near['distance']}/64 bits)")
        f.tight_layout()
        return f
    return md, fig


def step_output(t):
    label, n = t.majority()
    rows = []
    for name, o in t.model_out.items():
        b = t.reliability(name)
        row = [MODEL_LABELS[name], f"{1 - o['p_diseased']:.1%} : {o['p_diseased']:.1%}",
               f"**{CLASS_NAMES[o['pred']]}**" + (" (uncertain)" if o["confidence"] < UNCERTAIN_BELOW else ""),
               f"{b['accuracy']:.1%} of {b['n']}" if b else "-", f"{o['ms']:.1f} ms"]
        if t.true is not None:
            row.append("✓" if o["pred"] == t.true else "✗")
        rows.append(row)
    header = ["Model", "Healthy : diseased", "Answer", "Right on equally confident test photos", "Time"] + \
             (["Correct"] if t.true is not None else [])
    flags = t.property_flags()
    near = t.nearest
    near_line = (f" Closest training photo: {near['distance']} of 64 dHash bits different"
                 f"{' (near-copy)' if near['distance'] <= NEAR_DUP_BITS else ''}; "
                 f"{near['share_closer']:.0%} of test photos are closer to the training photos." if near else "")
    md = f"""### System output: results profile of this photo
**{n} of {len(t.model_out)} models say {label.upper()}.**{f' True class: {t.label_text}.' if t.true is not None else ''}

{md_table(header, rows)}

**Image profile:** {'; '.join(flags) if flags else 'within the range of the test photos'}.{near_line}
"""

    def fig():
        f, axes = plt.subplots(1, 4, figsize=(13, 3.7))
        _axis_image(axes[0], t.resized, title="input" if t.true is None else f"input · true: {t.label_text}")
        for ax, (name, o) in zip(axes[1:], t.model_out.items()):
            _axis_image(ax, t.overlay(name), title=f"{MODEL_LABELS[name]}: {CLASS_NAMES[o['pred']].upper()}",
                        below=f"healthy {1 - o['p_diseased']:.1%} : diseased {o['p_diseased']:.1%}")
            ax.title.set_color(HEALTHY_COLOR if o["pred"] == 0 else DISEASED_COLOR)
        f.tight_layout()
        return f
    return md, fig


STEP_FUNCTIONS = [step_input, step_resize, step_blur, step_normalize, step_features, step_identify,
                  step_compare, step_reliability, step_image_profile, step_output]
assert len(STEP_FUNCTIONS) == len(STEPS)


if __name__ == "__main__":
    # Check without the GUI: trace the sample photos (and any photos given) and render every step.
    import argparse
    import sys
    import time

    from src.demo.inference import Predictor

    parser = argparse.ArgumentParser(description="Trace photos through the system, without the GUI.")
    parser.add_argument("photos", nargs="*", help="Extra (new) photos to trace.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save", help="Folder to write one HTML walkthrough per photo.")
    args = parser.parse_args()
    start = time.perf_counter()
    ctx = SystemContext(Predictor(device=args.device))
    print(f"Context ready in {time.perf_counter() - start:.1f} s; {len(ctx.samples)} sample photos; checkpoints "
          + ", ".join(f"{n} {c['tag']} {'= corn-final record' if c['match'] else 'DIFFERS from the corn-final record'}"
                      for n, c in ctx.checkpoints.items()))
    for m in ctx.messages:
        print("NOTE:", m)
    items = list(ctx.samples) + [{"kind": "file", "path": p, "label": os.path.basename(p)} for p in args.photos]
    failures = sum(not c["match"] for c in ctx.checkpoints.values())
    for k, item in enumerate(items):
        t0 = time.perf_counter()
        tr = ctx.trace(item)
        for i in range(len(STEPS)):
            tr.step(i)
        same = all(o["saved"]["y_pred"] == o["pred"] for o in tr.model_out.values() if o["saved"])
        failures += not same
        print(f"{time.perf_counter() - t0:5.1f} s  {item['label'][:58]:<58} "
              + " | ".join(f"{MODEL_LABELS[n][:5]} {o['p_diseased']:.3f}" for n, o in tr.model_out.items())
              + f"  same_as_holdout={same} flags={tr.property_flags()} nearest={tr.nearest and tr.nearest['distance']}")
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            with open(os.path.join(args.save, f"walkthrough_{k:02d}.html"), "w", encoding="utf-8") as f:
                f.write(tr.report_html())
    print("FAILURES:", failures)
    sys.exit(1 if failures else 0)
