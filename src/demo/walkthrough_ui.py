"""Gradio tabs that show what the system does with a new corn leaf photo.

* **System walkthrough**: one screen. On the left, the photo and the 10 steps of the system architecture
  (Module 1 -> Module 2 -> Module 3 -> output); on the right, a pipeline strip that shows the photo at every
  stage (the system's own intermediate images and numbers, nothing drawn by hand or generated), and the
  selected step's figure with what the system does and what it did to this photo.
* **Several photos**: many photos at once, one row each, with each model's healthy : diseased split and
  Grad-CAM. Click a photo to open it in the walkthrough.

The work is done in system_trace.py; this file is the layout, the pipeline strip and the callbacks.
"""

import base64
import html
import io
import os
import re

import gradio as gr
import numpy as np
from matplotlib import colormaps
from PIL import Image

from src.demo.system_trace import MODEL_LABELS, MODULE_NAMES, STEPS, UNCERTAIN_BELOW

SHORT_MODEL = {"mobilenetv2": "MNetV2", "resnet18": "ResNet18", "vgg16": "VGG16"}

# Pipeline strip: (group, stage label). Steps of STEPS map onto these stages below.
STAGE_GROUPS = [
    ("g0", "Input", [(0, "Photo")]),
    ("g1", "Module 1 · Pre-processing", [(1, "Resize 224×224"), (2, "Gaussian blur"), (3, "Normalize")]),
    ("g2", "Module 2 · Fine-tuned models", [(4, "Feature maps"), (5, "Grad-CAM"), (6, "Healthy : diseased")]),
    ("g3", "Module 3", [(7, "Results profile")]),
    ("g4", "Output", [(8, "Verdict")]),
]
STEP_TO_STAGES = {0: [0], 1: [1], 2: [2], 3: [3], 4: [4, 5], 5: [6], 6: [7], 7: [7], 8: [7], 9: [8]}

OUTPUT_WHAT = ("The system's answer for the photo: each model's healthy : diseased split and answer, how often "
               "that model was right on test photos where it was as confident, and the photo's image profile, "
               "with the three Grad-CAM heatmaps.")

HOW_IT_WORKS = """\
**Module 1 · Pre-processing.** The photo is resized to 224 × 224 pixels, smoothed with a Gaussian blur
(r = 1.5) and normalized with the ImageNet colour statistics.

**Module 2 · Fine-tuned models.** MobileNetV2, ResNet18 and VGG16, fine-tuned on the corn dataset, each pass
the photo through their layers (feature maps), show where they looked (Grad-CAM) and give a
**healthy : diseased** percentage.

**Module 3 · Results profile.** The three answers are compared, checked against how reliable each model was on
the 455 corn test photos, and the photo's brightness, contrast and sharpness are compared with the test photos.
"""

CSS = """
.gradio-container {max-width: 100% !important; padding-top: 8px !important;}
.app-banner * {color: #fff !important;}
.app-banner {background: linear-gradient(90deg, #1b5e20 0%, #2e7d32 45%, #558b2f 100%); color: #fff;
             border-radius: 12px; padding: 12px 18px; display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap;}
.app-banner h1 {font-size: 22px; margin: 0; color: #fff;}
.app-banner span {font-size: 13.5px; color: #f1f8e9 !important;}
.side-card {background: #f7faf7; border: 1px solid #dfe9df; border-radius: 12px; padding: 10px !important;}
.side-title p {font-size: 13px !important; font-weight: 700; color: #33691e; margin: 6px 0 2px 2px !important;
               text-transform: uppercase; letter-spacing: .04em;}
.mod-label p {font-size: 11.5px !important; font-weight: 700; margin: 5px 0 0 2px !important;}
.mod-label.m1 p {color: #2e7d32;} .mod-label.m2 p {color: #1565c0;} .mod-label.m3 p {color: #6a1b9a;}
.mod-label.m4 p {color: #e65100;}
button.step-btn {justify-content: flex-start !important; text-align: left !important; font-size: 13px !important;
                 padding: 4px 10px !important; min-height: 30px !important; border-radius: 8px !important;
                 margin: 0 !important; font-weight: 500 !important;}
button.step-btn.m1.secondary {background: #fff; border: 1px solid #c8e6c9 !important; border-left: 5px solid #43a047 !important;}
button.step-btn.m2.secondary {background: #fff; border: 1px solid #bbdefb !important; border-left: 5px solid #1e88e5 !important;}
button.step-btn.m3.secondary {background: #fff; border: 1px solid #e1bee7 !important; border-left: 5px solid #8e24aa !important;}
button.step-btn.m4.secondary {background: #fff; border: 1px solid #ffe0b2 !important; border-left: 5px solid #fb8c00 !important;}
button.step-btn.m1.primary {background: #2e7d32 !important; border-color: #2e7d32 !important; color: #fff !important;}
button.step-btn.m2.primary {background: #1565c0 !important; border-color: #1565c0 !important; color: #fff !important;}
button.step-btn.m3.primary {background: #6a1b9a !important; border-color: #6a1b9a !important; color: #fff !important;}
button.step-btn.m4.primary {background: #e65100 !important; border-color: #e65100 !important; color: #fff !important;}
.step-list {gap: 3px !important;}
.side-card {gap: 8px !important;}

.pipe {display: flex; align-items: stretch; gap: 4px; padding: 2px 0 4px 0; justify-content: center;}
.pgroup {border-radius: 10px; padding: 3px 5px 5px 5px; background: #fafafa; border: 1px solid #e6e6e6;}
.pgroup.g0 {border-top: 4px solid #757575;} .pgroup.g1 {border-top: 4px solid #43a047;}
.pgroup.g2 {border-top: 4px solid #1e88e5;} .pgroup.g3 {border-top: 4px solid #8e24aa;}
.pgroup.g4 {border-top: 4px solid #fb8c00;}
.glabel {font-size: 11px; font-weight: 700; color: #555; margin-bottom: 4px; white-space: nowrap;}
.stages {display: flex; align-items: center; gap: 2px;}
.parrow {display: flex; align-items: center; font-size: 16px; color: #9e9e9e; padding-top: 12px;}
.sarrow {color: #bdbdbd; font-size: 14px;}
.stage {display: flex; flex-direction: column; align-items: center; border-radius: 8px; padding: 3px;
        border: 2px solid transparent; transition: all .15s;}
.stage.active {border-color: #ff9800; background: #fff8e1; box-shadow: 0 0 0 3px rgba(255,152,0,.18);}
.sbox {width: 72px; height: 72px; border-radius: 6px; overflow: hidden; background: #eceff1;
       display: flex; align-items: center; justify-content: center;}
.sbox img {width: 100%; height: 100%; object-fit: cover; display: block;}
.sbox.wide {width: 176px;} .sbox.mid {width: 128px;}
.sbox.empty {border: 2px dashed #cfd8dc; background: #f5f7f8; color: #90a4ae; font-size: 11px; text-align: center;}
.slabel {font-size: 10.5px; color: #424242; margin-top: 3px; white-space: nowrap;}
.mini {width: 100%; padding: 2px 5px; font-size: 10px; color: #333; box-sizing: border-box; line-height: 1.1;}
.mini .row {display: flex; align-items: center; gap: 4px; margin: 5px 0; white-space: nowrap;}
.mini .nm {width: 50px; font-weight: 600; text-align: left;}
.mini .bar {flex: 1; height: 11px; border-radius: 3px; overflow: hidden; display: flex; background: #eee;}
.mini .h {background: #43a047;} .mini .d {background: #e53935;}
.mini .pc {width: 46px; text-align: right; white-space: nowrap; font-weight: 600;}
.badge {display: block; border-radius: 4px; padding: 1px 3px; margin: 2px 0; font-weight: 600; font-size: 10.5px;
        text-align: center;}
.badge {font-size: 9.5px !important; line-height: 1.25;}
.badge.ok {background: #e8f5e9; color: #1b5e20;} .badge.warn {background: #fff3e0; color: #e65100;}
.verdict {font-size: 15px; font-weight: 800; text-align: center; line-height: 1.2;}
.verdict small {display: block; font-size: 10.5px; font-weight: 500; color: #555;}
.verdict.healthy {color: #2e7d32;} .verdict.diseased {color: #c62828;}

.stephead {display: flex; align-items: center; gap: 10px; justify-content: center; white-space: nowrap;}
.nav-row {align-items: center !important; flex-wrap: nowrap !important;}
.nav-row button {max-height: 38px !important; min-height: 34px !important; flex: 0 0 140px !important;}
.stephead .mod {color: #fff; border-radius: 999px; padding: 3px 10px; font-size: 12px; font-weight: 700;}
.stephead.m1 .mod {background: #2e7d32;} .stephead.m2 .mod {background: #1565c0;}
.stephead.m3 .mod {background: #6a1b9a;} .stephead.m4 .mod {background: #e65100;}
.stephead .ttl {font-size: 17px; font-weight: 700;} .stephead .num {font-size: 13px; color: #666;}
.panel {border-radius: 10px; padding: 8px 12px !important; border: 1px solid #e3e3e3;}
.panel-what {background: #f5f7fa;}
.panel-this {background: #fffdf5; border-left: 5px solid #ff9800 !important;}
.panel p, .panel li, .panel td, .panel th {font-size: 13.5px !important;}
.panel table {margin-top: 4px;}
.fig img {object-fit: contain !important;}
"""


# ---------------------------------------------------------------------------
# Pipeline strip
# ---------------------------------------------------------------------------

def _data_uri(arr_or_img, size=172):
    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    img = img.convert("RGB")
    img.thumbnail((size, size)) if max(img.size) > size else None
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _square(img):
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def _thumbs(trace):
    """Small images of the photo at each stage, made once per photo from the system's own outputs."""
    if getattr(trace, "_ui_thumbs", None) is None:
        norm = trace.tensor.numpy().transpose(1, 2, 0)
        norm = ((norm - norm.min()) / (norm.max() - norm.min()) * 255).astype(np.uint8)
        fmap = trace.model_out["mobilenetv2"]["maps"][1]["map"] if "mobilenetv2" in trace.model_out else \
            next(iter(trace.model_out.values()))["maps"][1]["map"]
        fmap = (colormaps["viridis"](fmap)[..., :3] * 255).astype(np.uint8)
        fmap = np.asarray(Image.fromarray(fmap).resize((172, 172), Image.NEAREST))
        first = next(iter(trace.model_out))
        cam = (trace.overlay(first) * 255).astype(np.uint8)
        trace._ui_thumbs = {
            0: _data_uri(_square(trace.raw)), 1: _data_uri(trace.resized), 2: _data_uri(trace.blurred),
            3: _data_uri(norm), 4: _data_uri(fmap), 5: _data_uri(cam),
        }
    return trace._ui_thumbs


def _stage_content(trace, stage):
    if trace is None:
        return None
    if stage <= 5:
        return f"<img src='{_thumbs(trace)[stage]}'>"
    if stage == 6:
        rows = []
        for name, o in trace.model_out.items():
            p = o["p_diseased"]
            rows.append(f"<div class='row'><span class='nm'>{SHORT_MODEL.get(name, name)}</span>"
                        f"<span class='bar'><span class='h' style='width:{(1 - p) * 100:.1f}%'></span>"
                        f"<span class='d' style='width:{p * 100:.1f}%'></span></span>"
                        f"<span class='pc'>{'D' if o['pred'] == 1 else 'H'} {o['confidence']:.0%}</span></div>")
        return f"<div class='mini'>{''.join(rows)}</div>"
    if stage == 7:
        label, n = trace.majority()
        total = len(trace.model_out)
        rel = [trace.reliability(name) for name in trace.model_out]
        rel = [b["accuracy"] for b in rel if b]
        flags = trace.property_flags()
        unsure = any(o["confidence"] < UNCERTAIN_BELOW for o in trace.model_out.values())
        badges = [f"<span class='badge {'ok' if n == total else 'warn'}'>{n}/{total} models agree</span>",
                  f"<span class='badge {'warn' if unsure else 'ok'}'>{'some unsure' if unsure else 'all confident'}</span>",
                  f"<span class='badge {'warn' if flags else 'ok'}'>{'unusual image' if flags else 'image in test range'}</span>"]
        if rel:
            badges.insert(1, f"<span class='badge {'ok' if min(rel) >= 0.95 else 'warn'}'>"
                             f"≥{min(rel):.0%} right when this sure</span>")
        return f"<div class='mini'>{''.join(badges)}</div>"
    label, n = trace.majority()
    return (f"<div class='verdict {label}'>{label.upper()}<small>{n} of {len(trace.model_out)} models</small></div>")


def strip_html(trace, step):
    active = set(STEP_TO_STAGES.get(step, [])) if trace is not None else set()
    parts = ["<div class='pipe'>"]
    for g, (gid, glabel, stages) in enumerate(STAGE_GROUPS):
        if g:
            parts.append("<div class='parrow'>➜</div>")
        cells = []
        for k, (stage, label) in enumerate(stages):
            if k:
                cells.append("<span class='sarrow'>›</span>")
            content = _stage_content(trace, stage)
            size = " wide" if stage == 6 else (" mid" if stage == 7 else "")
            if content is None:
                box = f"<div class='sbox empty{size}'></div>"
            else:
                box = f"<div class='sbox{size}'>{content}</div>"
            cells.append(f"<div class='stage{' active' if stage in active else ''}'>{box}"
                         f"<div class='slabel'>{html.escape(label)}</div></div>")
        parts.append(f"<div class='pgroup {gid}'><div class='glabel'>{html.escape(glabel)}</div>"
                     f"<div class='stages'>{''.join(cells)}</div></div>")
    parts.append("</div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Step text
# ---------------------------------------------------------------------------

def split_step(md):
    """Splits a step's markdown (system_trace) into 'what the system does' and 'what happened to this photo'."""
    body = re.sub(r"^###[^\n]*\n", "", md.strip())
    if "**What the system does.**" in body:
        what, _, this = body.partition("\n\n**This photo")
        what = what.replace("**What the system does.**", "").strip()
        this = ("**This photo" + this) if this else ""
        this = re.sub(r"^\*\*This photo:\*\*\s*", "", this)
        return what, this
    return OUTPUT_WHAT, body


def step_header(step, trace):
    module, title = STEPS[step]
    mod = {1: "Module 1", 2: "Module 2", 3: "Module 3", 4: "Output"}[module]
    if module == 1 and step == 0:
        mod = "Input"
    return (f"<div class='stephead m{module if step else 1}'><span class='mod'>{mod}</span>"
            f"<span class='ttl'>{html.escape(title)}</span><span class='num'>step {step + 1} of {len(STEPS)}</span></div>")


def _upload_item(path):
    name = os.path.basename(path)
    return {"kind": "file", "path": path, "name": name, "label": name}


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def build_walkthrough_tabs(ctx, tabs):
    """Adds the two tabs. Call inside `with gr.Tabs() as tabs:`."""

    def render(item, i):
        i = max(0, min(int(i), len(STEPS) - 1))
        if item is None:
            return [i, strip_html(None, i), step_header(i, None),
                    gr.update(value=None, visible=False), HOW_IT_WORKS,
                    "Upload a corn leaf photo on the left (or take one with the webcam) and press "
                    "**Run through the system**.",
                    *[gr.update(variant="primary" if k == i else "secondary") for k in range(len(STEPS))]]
        trace = ctx.trace(item)
        md, fig = trace.step(i)
        what, this = split_step(md)
        return [i, strip_html(trace, i), step_header(i, trace), gr.update(value=fig, visible=fig is not None),
                what, this, *[gr.update(variant="primary" if k == i else "secondary") for k in range(len(STEPS))]]

    # ------------------------------------------------------------------ walkthrough tab
    with gr.Tab("System walkthrough", id="walkthrough"):
        w_item = gr.State(None)
        w_index = gr.State(0)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=270, elem_classes="side-card"):
                w_photo = gr.Image(type="filepath", format="png", sources=["upload", "webcam", "clipboard"],
                                   label="Corn leaf photo", height=175)
                w_run = gr.Button("▶  Run through the system", variant="primary")
                step_buttons = []
                with gr.Column(elem_classes="step-list"):
                    for module in (1, 2, 3, 4):
                        gr.Markdown(MODULE_NAMES[module] if module != 4 else "Output",
                                    elem_classes=["mod-label", f"m{module}"])
                        for k, (mod, title) in enumerate(STEPS):
                            if mod == module:
                                step_buttons.append(gr.Button(f"{k + 1}.  {title}", size="sm",
                                                              elem_classes=["step-btn", f"m{module}"]))
            with gr.Column(scale=4):
                w_strip = gr.HTML(strip_html(None, 0))
                with gr.Row(equal_height=False, elem_classes="nav-row"):
                    w_prev = gr.Button("◀  Previous", size="sm", scale=0, min_width=140)
                    w_head = gr.HTML(step_header(0, None), elem_classes="step-head")
                    w_next = gr.Button("Next  ▶", size="sm", variant="primary", scale=0, min_width=140)
                w_fig = gr.Image(show_label=False, interactive=False, visible=False, type="pil", height=345,
                                 elem_classes="fig", buttons=["fullscreen"])
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, elem_classes=["panel", "panel-what"]):
                        gr.Markdown("**What the system does**")
                        w_what = gr.Markdown(HOW_IT_WORKS)
                    with gr.Column(scale=3, elem_classes=["panel", "panel-this"]):
                        gr.Markdown("**What happened to this photo**")
                        w_this = gr.Markdown("Upload a corn leaf photo on the left (or take one with the webcam) "
                                             "and press **Run through the system**.")
        for m in ctx.messages:
            gr.Markdown(f"*Note: {m}*")

        rendered = [w_index, w_strip, w_head, w_fig, w_what, w_this, *step_buttons]

        def run(photo):
            if not photo:
                raise gr.Error("Give the system a photo first: upload one, take one with the webcam, or paste it.")
            item = _upload_item(photo)
            try:
                ctx.trace(item)
            except Exception as exc:  # noqa: BLE001 -- show unreadable uploads as a message
                raise gr.Error(f"Could not process this photo: {exc}") from exc
            return [item] + render(item, 0)

        w_run.click(run, [w_photo], [w_item] + rendered)
        w_photo.upload(run, [w_photo], [w_item] + rendered)
        w_prev.click(lambda item, i: render(item, i - 1), [w_item, w_index], rendered)
        w_next.click(lambda item, i: render(item, i + 1), [w_item, w_index], rendered)
        for k, b in enumerate(step_buttons):
            b.click(lambda item, k=k: render(item, k), [w_item], rendered)

    # ------------------------------------------------------------------ several photos tab
    with gr.Tab("Several photos", id="several"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=270, elem_classes="side-card"):
                a_upload = gr.File(label="Corn leaf photos", file_types=["image"], file_count="multiple", height=170)
                a_run = gr.Button("▶  Run every photo through the system", variant="primary")
                a_summary = gr.Markdown("Each photo goes through Module 1, the three models and the Module 3 "
                                        "profile. **Click a photo** to open it step by step.")
            with gr.Column(scale=4):
                a_gallery = gr.Gallery(label="Input and each model's Grad-CAM (title green = healthy, red = diseased)",
                                       columns=4, height=430, object_fit="contain", allow_preview=False)
        header = ["Photo"] + [f"{MODEL_LABELS[n]}  healthy : diseased" for n in ctx.models] + \
                 ["Majority", "Image profile (Module 3)"]
        a_table = gr.Dataframe(headers=header, label="One row per photo", wrap=True)
        a_items = gr.State([])

        def run_all(files, progress=gr.Progress()):
            items = [_upload_item(f if isinstance(f, str) else f.name) for f in (files or [])]
            if not items:
                raise gr.Error("Upload one or more corn leaf photos first.")
            cards, rows, traces = [], [], []
            for item in progress.tqdm(items, desc="Running photos"):
                try:
                    trace = ctx.trace(item)
                except Exception as exc:  # noqa: BLE001
                    rows.append([item["label"], f"could not read: {exc}"] + [""] * (len(header) - 2))
                    continue
                traces.append(trace)
                cards.append((trace.card(), item["label"]))
                row = trace.summary_row()
                rows.append([row[0]] + row[2:])  # no true-class column: uploads have none
            n_dis = sum(t.majority()[0] == "diseased" for t in traces)
            agree = sum(len(set(t.verdicts().values())) == 1 for t in traces)
            unusual = sum(bool(t.property_flags()) for t in traces)
            summary = (f"**{len(traces)} photos:** {n_dis} diseased, {len(traces) - n_dis} healthy (majority of the "
                       f"three models). The models agree on {agree} of {len(traces)}."
                       + (f" {unusual} photo(s) are unusual compared with the test photos." if unusual else "")
                       + " **Click a photo** to open it step by step.")
            return summary, cards, rows, [t.item for t in traces]

        a_run.click(run_all, [a_upload], [a_summary, a_gallery, a_table, a_items])

        def open_in_walkthrough(items, evt: gr.SelectData):
            item = items[evt.index]
            return [gr.Tabs(selected="walkthrough"), item["path"], item] + render(item, 0)

        a_gallery.select(open_in_walkthrough, [a_items], [tabs, w_photo, w_item] + rendered)
