# DS16 Defense Demo

> **Corn-only revision (Nov 2026):** the demo now loads the corn models. The default checkpoint folder is
> `saved_models/corn-abl-<winning config>-s42/` (read from `outputs/reports/corn/ablation/decision.json`),
> and the parity check compares against `outputs/runs/corn-final/`. Numbers, photo names and the
> defense script below are from the three-crop study and must be re-done after the corn re-run
> (`python -m src.demo.make_defense_batch`, then `python -m src.demo.parity_check`).

A demonstration of the trained healthy / diseased leaf classifier for the thesis defense: an offline GUI
for single photos and batches, Grad-CAM heatmaps, a live model comparison, and an ONNX export that runs
without PyTorch.

> **Scope.** This branch (`feat/demo`) is for demonstration only. Its checks exist to prove that what the
> panel sees is the evaluated system and to support the thesis results and discussion. Nothing here is a
> thesis result: the ONNX export and every demo test run stay in this repository and are not reported in
> the thesis. The thesis results are the configuration-C benchmark on `exp/ablation`
> (see the root [README](../../README.md) and `outputs/runs/final/`).

## What it runs

The seed-42 configuration-C checkpoints in `saved_models/abl-C-s42/`, the same three models behind every
holdout number in the thesis: MobileNetV2, ResNet18 and VGG16, each ImageNet-pretrained and fine-tuned
to output *healthy* or *diseased* for rice, corn and coconut leaves.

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
   `saved_models/abl-C-s42/` from the group's shared drive, then check each file against the SHA-256
   recorded when the thesis numbers were produced (`checkpoint.sha256` in
   `outputs/runs/final/holdout/<model>.json`):

   ```powershell
   Get-FileHash saved_models\abl-C-s42\mobilenetv2_best.pth -Algorithm SHA256
   ```

## The GUI

```bash
python -m src.demo.app        # starts in ~20 s, opens http://127.0.0.1:7860
```

| Tab | What it does |
| --- | --- |
| **Single photo** | Healthy or diseased, with the probability, the time taken and an optional Grad-CAM heatmap of where the model looked |
| **Batch** | Several photos or a `.zip`: thumbnail gallery with labels, a results table, totals, and a CSV download |
| **Compare models** | The same photos through MobileNetV2, ResNet18 and VGG16, each timed one photo at a time, with the speed relative to MobileNetV2 |
| **About** | Model card: training recipe, test-set results from `outputs/runs/final/performance_metrics.json`, limitations |

| Option | Default | Meaning |
| --- | --- | --- |
| `--device` | `cpu` | `cuda` to use the GPU |
| `--threads` | `4` | CPU threads |
| `--port` | `7860` | Local port |
| `--no-browser` | off | Don't open the browser automatically |
| `--checkpoint-tag` | `abl-C-s42` | Folder under `saved_models/` |

Things to know before presenting:

- **It runs offline.** The server listens on `127.0.0.1` only, with no share link, no analytics and no web
  fonts. Test it once with Wi-Fi off on the defense laptop.
- **Uncertain results.** Predictions below the confidence slider (default 80%) are labelled
  *uncertain*. This only changes what is displayed; it doesn't change any result.
- **It answers for any photo.** The model has two outputs, so it will call a photo of anything "healthy"
  or "diseased". Show this once as a known limitation instead of being caught by it.
- **Speed in the Compare tab varies** with whatever else the laptop is doing. Close other programs and
  plug in the charger before the defense.

## Proof that the demo is the evaluated system

```bash
python -m src.demo.parity_check
```

Runs all 2,471 test images, read from their original photo files, through the demo's own preprocessing and
models on the CPU, and compares every prediction with the holdout predictions saved by the evaluation.
Output: `outputs/runs/demo-parity/parity.json`. Takes about 8 minutes.

**Result (5 Nov 2026):** 2,471 of 2,471 predictions match for each of the three models; recomputed
accuracy 97.17% / 97.17% / 96.64%, the same as reported.

## ONNX export and the PyTorch-free predictor

```bash
python -m src.demo.onnx_export                                   # export, verify, time (~8 min)
python -m src.demo.onnx_predict path/to/leaf.jpg path/to/folder  # numpy + Pillow + onnxruntime only
```

`onnx_export` writes `saved_models/abl-C-s42/onnx/<model>.onnx` (opset 18, any batch size) and
`outputs/runs/onnx/onnx_report.json`. It checks that:

1. each file passes `onnx.checker`;
2. ONNX Runtime's outputs match PyTorch's on real test images;
3. `onnx_predict`'s NumPy preprocessing matches the evaluation pipeline;
4. the PyTorch-free path reproduces every holdout prediction.

It then times ONNX Runtime on the CPU (batch 1, 50 warm-up + 100 timed images, 4 threads, two passes in
opposite model orders). `--latency-only --out-tag <tag>` re-times the existing files without exporting.

`onnx_predict` prints one line per photo (actual output, MobileNetV2, paths shortened):

```text
diseased   98.6%     6.4 ms  datasets\rice\...\Rice Blast\RB_223.jpg
healthy   100.0%     3.5 ms  datasets\corn\...\Healthy corn\20200727_091445.jpg
```

**Results (5 Nov 2026):**

| | MobileNetV2 | ResNet18 | VGG16 |
| --- | --- | --- | --- |
| ONNX file | 8.7 MB | 42.7 MB | 512 MB |
| Largest output difference vs PyTorch | 6e-6 or less (all three) | | |
| NumPy vs evaluation preprocessing | identical (max difference 0 over 200 images) | | |
| Holdout predictions reproduced without PyTorch | 2,471 / 2,471 | 2,471 / 2,471 | 2,471 / 2,471 |

**CPU speed (5 Nov 2026):** ONNX Runtime, batch 1, 4 threads. Measured three times after a 10-minute
idle, on committed code (`be29818`, no local changes). Output: `outputs/runs/onnx-lat-r1..r3/onnx_latency.json`.

| | MobileNetV2 | ResNet18 | VGG16 |
| --- | --- | --- | --- |
| ONNX Runtime, median of the 3 repeats (pass 1) | 4.31 ms | 16.40 ms | 130.98 ms |
| ONNX Runtime, range over all 6 passes | 2.83 to 5.15 ms | 10.97 to 18.03 ms | 91.57 to 136.94 ms |
| PyTorch, same CPU and settings (`outputs/runs/final/cpu_profile/`) | 14.95 ms | 27.65 ms | 198.16 ms |
| Speed-up from ONNX Runtime (median) | 3.5x | 1.7x | 1.5x |

The timings jump between a fast and a slow mode from one pass to the next, so the two passes of a
repeat often differ by more than one standard deviation. The likely cause is which cores the hybrid
laptop CPU schedules the work on; this hasn't been confirmed. Every pass still ranks the models the same
way (MobileNetV2, then ResNet18, then VGG16), and even the slowest ONNX pass is faster than PyTorch.

## Suggested defense flow

1. **Single photo:** a diseased rice leaf, with the heatmap. Explain what the bright region means.
2. **Batch:** `datasets/defense_batch/defense_batch.zip`, built by `python -m src.demo.make_defense_batch`.
   It holds 21 test-set photos: 3 per crop and class that all three models get right, plus 3 that
   MobileNetV2 gets wrong (`rice_healthy_04`, `corn_healthy_04`, `coconut_diseased_04`). File names give
   the true answer, and `key.csv` lists each photo's source and every model's holdout prediction. The
   selection is fixed, so every copy is the same.
3. **Compare models:** the same batch; point at the speed column (lightweight claim, H02).
4. **Limitation:** one non-leaf photo, to show it still answers.
5. **Proof, if asked:** `parity.json` (the demo is the evaluated model) and `onnx_predict` running with
   no PyTorch at all.

Record the whole flow once as a backup video in case the live demo fails.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Gradio GUI |
| `inference.py` | Loads checkpoints, preprocesses and predicts; shared by the GUI and the checks |
| `gradcam.py` | Grad-CAM on each network's last convolutional block |
| `parity_check.py` | Demo predictions vs. the saved holdout predictions |
| `onnx_export.py` | ONNX export, verification and CPU timing |
| `onnx_predict.py` | Predictor that needs only numpy, Pillow and onnxruntime |
| `make_defense_batch.py` | Builds the defense photo set from the test set |

## Troubleshooting

- **`Missing checkpoint 'saved_models/abl-C-s42/...'`**: copy the checkpoints (Setup, step 2).
- **`ModuleNotFoundError: gradio` / `onnxruntime`**: install `requirements-demo.txt` into the same venv.
- **`Missing 'datasets/manifest.csv'`**: only `parity_check`, `onnx_export` and `make_defense_batch` need the dataset; the GUI and
  `onnx_predict` don't.
- **Port 7860 in use**: `python -m src.demo.app --port 7861`.
