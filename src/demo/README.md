# DS16 Defense Demo

> **Corn-only revision (Dec 2026).** Everything in this demo follows branch `revision/corn-only`: the only
> dataset is corn (`datasets/manifest.csv`, 4,545 images from Acharya and TARI), the models are the seed-42
> checkpoints of the configuration the corn ablation chose, `saved_models/corn-abl-A-s42/` (read from
> `outputs/reports/corn/ablation/decision.json`), and every result shown or checked against is
> `outputs/runs/corn-final/`. The walkthrough verifies the checkpoints' SHA-256 against the corn-final holdout
> record at start-up. All checks below were re-run on the corn models on 3 Dec 2026.

A demonstration of the trained healthy / diseased corn leaf classifier for the thesis defense: an offline GUI
that walks a new corn photo through the system step by step (one photo or several), and an ONNX export that runs
without PyTorch.

> **Scope.** The demo is for demonstration only. Its checks exist to prove that what the panel sees is the
> evaluated system. Nothing here is a thesis result: the ONNX export and every demo test run stay in this
> repository and are not reported in the thesis. The thesis results are the corn-final benchmark (see the
> root [README](../../README.md) and `outputs/runs/corn-final/`).

## System walkthrough (Dec 2026)

The GUI shows how the system reacts to a **new corn leaf photo**, in the order of the system architecture
(Figure IV.1). No training is shown: the models are the fine-tuned seed-42 checkpoints.

```bash
python -m src.demo.app        # starts in ~20 s, opens http://127.0.0.1:7860
```

**System walkthrough tab** (one screen, made for presenting):

- **Left:** the photo (upload, webcam or paste; uploading runs it at once, or press *Run through the system*) and
  the 10 steps, grouped and coloured by module. Click any step to open it.
- **Top right, pipeline strip:** the photo at every stage of the architecture, filled in from the system's own
  outputs (the resized, blurred and normalized images, a feature map, Grad-CAM, the healthy : diseased bars, the
  Module 3 badges and the verdict). The stages of the open step are highlighted. Nothing in it is drawn by hand or
  generated; it is what the system computed for this photo.
- **Right:** the open step's figure, *What the system does* and *What happened to this photo*, with Previous / Next.

**Several photos tab:** upload many photos at once; one row per photo with each model's healthy : diseased split,
the majority answer and the image profile, plus each model's Grad-CAM. Click a photo to open it in the walkthrough.

| Step | Module | What the panel sees |
| --- | --- | --- |
| 1 Input photo | | The photo and its size |
| 2 Resize 224×224 | 1 | Before / after, scale factors |
| 3 Gaussian blur | 1 | Before / after with an enlarged detail, and how much fine detail is removed |
| 4 Normalization | 1 | Channel histograms before / after, per-channel means, the [1, 3, 224, 224] tensor |
| 5 Feature extraction | 2 | What 4 layers of each model respond to, early to late, and Grad-CAM (where the evidence came from) |
| 6 Identification | 2 | Logits → softmax → **healthy % : diseased %** per model, the answer (diseased when P(diseased) ≥ 50%), time |
| 7 Model comparison | 3 | The three models on this photo: agreement, spread of P(diseased), time now vs. the thesis, parameters, size, GFLOPs |
| 8 Confidence and reliability | 3 | Each model's confidence, and how often it was right on the corn test photos with similar confidence (error analysis calibration bins); the kind of error that would apply (missed disease / false alarm) and how often it happened |
| 9 Image profile | 3 | Brightness, contrast and sharpness (Module 3's `image_properties`) against the 455 corn test photos, flagged when outside their range; closest training photo by dHash (Module 3's near-duplicate check) |
| 10 Results profile | Output | All three models' answers in one table with the Grad-CAMs |

Module 1 and Module 2 run live on the photo with the evaluation's own code. The Module 3 profile applies Module 3's
own measures to the photo and compares them with the saved corn-final results
(`outputs/runs/corn-final/error_analysis/`, `performance_metrics.json`). The page always opens in the light theme
and uses only local fonts, so it works offline.

Check without the GUI (runs the 13 corn test photos it picks from the holdout results, and any photos given,
renders every step, and fails if a checkpoint is not the corn-final one or a live answer differs from the saved
holdout answer):

```bash
python -m src.demo.system_trace path\to\new_photo.jpg
```

**Result (3 Dec 2026, CPU):** checkpoints identical to the corn-final holdout record; 13/13 test photos give the
same answers as the holdout test; 2.5 to 7 s per photo for all steps.

## What it runs

The corn-only seed-42 checkpoints in `saved_models/corn-abl-A-s42/` (configuration A, chosen by the corn
ablation), the three models behind every corn-final holdout number: MobileNetV2, ResNet18 and VGG16, each
ImageNet-pretrained and fine-tuned to output *healthy* or *diseased* for corn (*Zea mays*) leaves. The VGG16
file is the 35-epoch retrain of scenario S2; the superseded 25-epoch file is kept in `superseded_25ep/` and is
not used.

Every photo is preprocessed exactly as in the evaluation, by the same code
(`src/module1_preprocessing/transforms.py`): resize to 224x224, Gaussian blur (radius 1.5), ImageNet
normalization. The demo runs on the CPU by default with 4 threads, the setting used for the thesis CPU
latency.

## Setup

1. Install the project as in the root README, then the demo packages:

   ```bash
   python -m pip install -r requirements-demo.txt
   ```

   This adds `gradio`, `onnx`, `onnxruntime` and `onnxscript` and leaves the benchmark packages in
   `requirements.txt` untouched.

2. Get the checkpoints. They are not in git (564 MB for all three; MobileNetV2 alone is 8.7 MB). Copy
   `saved_models/corn-abl-A-s42/` from the group's shared drive. The walkthrough checks each file against the
   SHA-256 recorded with the corn-final holdout results (`checkpoint.sha256` in
   `outputs/runs/corn-final/holdout/<model>.json`) and warns if one differs; by hand:

   ```powershell
   Get-FileHash saved_models\corn-abl-A-s42\mobilenetv2_best.pth -Algorithm SHA256
   ```

3. The walkthrough's test photos and its image profile also need `datasets/corn/`, `datasets/manifest.csv`
   and the image cache `datasets/cache/` (built by the corn revision script). Uploaded photos work without them.

## The GUI

```bash
python -m src.demo.app        # starts in ~20 s, opens http://127.0.0.1:7860
```

| Tab | What it does |
| --- | --- |
| **System walkthrough** | One photo through the system, step by step (see above) |
| **Several photos** | Many photos at once, one row each; click one to open it in the walkthrough |
| **About the models** | Model card: training recipe, corn test-set results from `outputs/runs/corn-final/performance_metrics.json`, limitations |

| Option | Default | Meaning |
| --- | --- | --- |
| `--device` | `cpu` | `cuda` to use the GPU |
| `--threads` | `4` | CPU threads |
| `--port` | `7860` | Local port |
| `--no-browser` | off | Don't open the browser automatically |
| `--checkpoint-tag` | from the ablation decision (`corn-abl-A-s42`) | Folder under `saved_models/` |

Things to know before presenting:

- **It runs offline.** The server listens on `127.0.0.1` only, with no share link, no analytics and no web
  fonts. Test it once with Wi-Fi off on the defense laptop.
- **Screen.** The walkthrough is laid out for a 1920 × 1080 screen with the browser maximized; on a smaller
  screen, zoom the browser out (Ctrl + minus) instead of scrolling.
- **Uncertain results.** Answers below 95% confidence (the confidence level of the thesis's Wilson intervals)
  are labelled *uncertain*. This only changes what is displayed; every answer still uses the 50% rule. On the 455
  corn test photos every answer at or above 95% was right for all three models, and all five of VGG16's errors were
  below it (4 to 10 photos per model fell below 95%).
- **It answers for any photo.** The models have two outputs, so they will call a photo of anything "healthy"
  or "diseased". Say this once as a known limitation instead of being caught by it.
- **Speed varies** with whatever else the laptop is doing. Close other programs and plug in the charger.

## Proof that the demo is the evaluated system

```bash
python -m src.demo.parity_check
```

Runs all 455 corn test images, read from their original photo files, through the demo's own preprocessing and
models on the CPU, and compares every prediction with the corn-final holdout predictions. Output:
`outputs/runs/demo-parity/parity.json`. Takes about 2 minutes.

**Result (3 Dec 2026, `corn-abl-A-s42` vs. `corn-final`):** 455 of 455 predictions match for each of the three
models; recomputed accuracy 100.00% / 100.00% / 98.90%, the same as reported.

## ONNX export and the PyTorch-free predictor

```bash
python -m src.demo.onnx_export                                   # export, verify, time (~4 min)
python -m src.demo.onnx_predict path/to/leaf.jpg path/to/folder  # numpy + Pillow + onnxruntime only
```

`onnx_export` writes `saved_models/corn-abl-A-s42/onnx/<model>.onnx` (opset 18, any batch size) and
`outputs/runs/onnx/onnx_report.json`; `onnx_predict` finds the same folder from the ablation decision. The export
checks that:

1. each file passes `onnx.checker`;
2. ONNX Runtime's outputs match PyTorch's on real test images;
3. `onnx_predict`'s NumPy preprocessing matches the evaluation pipeline;
4. the PyTorch-free path reproduces every corn-final holdout prediction.

It then times ONNX Runtime on the CPU (batch 1, 50 warm-up + 100 timed images, 4 threads, two passes in
opposite model orders). `--latency-only --out-tag <tag>` re-times the existing files without exporting.

`onnx_predict` prints one line per photo (actual output, MobileNetV2):

```text
diseased  100.0%    14.3 ms  datasets\defense_batch\photos\corn_diseased_01.jpg
healthy   100.0%     5.0 ms  datasets\defense_batch\photos\corn_healthy_01.jpg
```

**Results (3 Dec 2026, corn models):**

| | MobileNetV2 | ResNet18 | VGG16 |
| --- | --- | --- | --- |
| ONNX file | 8.5 MB | 42.6 MB | 512.2 MB |
| Largest logit difference vs PyTorch | 1.2e-5 | 6.7e-6 | 1.5e-5 |
| NumPy vs evaluation preprocessing | identical (max difference 0 over 200 images) | | |
| Holdout predictions reproduced without PyTorch | 455 / 455 | 455 / 455 | 455 / 455 |
| ONNX Runtime CPU, batch 1, 4 threads (pass 1 / pass 2) | 4.55 / 3.91 ms | 16.32 / 15.80 ms | 144.13 / 144.69 ms |
| PyTorch CPU, same settings (`outputs/runs/corn-final/cpu_profile/`) | 14.08 ms | 27.56 ms | 197.54 ms |

These timings are one export run on a laptop that was not left idle first. The older three-repeat timings in
`outputs/runs/onnx-lat-r1..r3/` are from the three-crop models and are superseded.

## Suggested defense flow

1. **System walkthrough:** upload a new corn leaf photo (or take one with the webcam). Point at the pipeline strip
   first (the photo at every stage), then step through Module 1 (resize, blur, normalize), Module 2 (feature maps,
   Grad-CAM, healthy : diseased) and the Module 3 results profile.
2. **A disagreement:** upload `datasets/defense_batch/photos/corn_healthy_04.jpg` (a TARI healthy leaf):
   MobileNetV2 and ResNet18 say healthy, VGG16 says diseased at 92.6%, below 95% so it is marked *uncertain*.
   Show the bars, the Grad-CAMs and the *2 of 3 models* verdict.
3. **Several photos:** upload the photos in `datasets/defense_batch/photos/` (built by
   `python -m src.demo.make_defense_batch` from the corn test split: 3 healthy and 3 diseased photos that all three
   models get right, plus 3 that VGG16 gets wrong, `corn_healthy_04`, `corn_diseased_04` and `corn_diseased_05`;
   MobileNetV2 and ResNet18 make no mistakes on corn). File names give the true class, and `key.csv` lists each
   photo's source file and every model's holdout prediction. Click one to open it step by step.
4. **Limitation:** the models always answer healthy or diseased, even for a photo that is not a corn leaf.
5. **Proof, if asked:** `parity.json` (the demo is the evaluated corn model) and `onnx_predict` running with
   no PyTorch at all.

Record the whole flow once as a backup video in case the live demo fails.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Gradio GUI |
| `system_trace.py` | A photo through Module 1 → Module 2 → Module 3 results profile (the walkthrough's logic and figures) |
| `walkthrough_ui.py` | The *System walkthrough* and *Several photos* tabs, the pipeline strip and the page style |
| `inference.py` | Loads checkpoints, preprocesses and predicts; shared by the GUI and the checks |
| `gradcam.py` | Which layer each network's Grad-CAM uses |
| `parity_check.py` | Demo predictions vs. the saved holdout predictions |
| `onnx_export.py` | ONNX export, verification and CPU timing |
| `onnx_predict.py` | Predictor that needs only numpy, Pillow and onnxruntime |
| `make_defense_batch.py` | Builds the defense photo set from the corn test set |

## Troubleshooting

- **`Missing checkpoint 'saved_models/corn-abl-A-s42/...'`**: copy the checkpoints (Setup, step 2).
- **`ModuleNotFoundError: gradio` / `onnxruntime`**: install `requirements-demo.txt` into the same venv.
- **`Missing 'datasets/manifest.csv'`**: `parity_check`, `onnx_export` and `make_defense_batch` need the corn dataset;
  the GUI runs without it (no image profile), and `onnx_predict` doesn't need it.
- **Port 7860 in use**: `python -m src.demo.app --port 7861`.
