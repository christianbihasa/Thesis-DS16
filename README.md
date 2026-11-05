# Thesis-DS16

Comparative study of three pre-trained CNNs (MobileNetV2, ResNet18, VGG16) for binary **healthy vs. diseased** classification of crop leaf images across **coconut**, **corn**, and **rice**. The project is split into three modules: pre-processing, training and evaluation, and statistical testing.

## Final results

The final benchmark (configuration C, run on an RTX 4070 Laptop GPU / Ryzen AI 9 HX 370) is on branch
`exp/ablation`. Diseased is the positive class; test set = 2,471 images (503 healthy / 1,968 diseased).

| | MobileNetV2 | ResNet18 | VGG16 |
| --- | --- | --- | --- |
| Test accuracy [95% Wilson CI], seed 42 | **97.17%** [96.44, 97.75] | 97.17% [96.44, 97.75] | 96.64% [95.86, 97.28] |
| Holdout accuracy, seeds 42/43/44 | 96.95 ± 0.37% | 97.11 ± 0.06% | 97.01 ± 0.32% |
| 5-fold CV accuracy | 97.00 ± 0.17% | 97.08 ± 0.19% | 96.98 ± 0.25% |
| Parameters | **2,226,434** | 11,177,538 | 134,268,738 |
| Checkpoint size | **8.73 MB** | 42.72 MB | 512.21 MB |
| GFLOPs per 224x224 image | **0.599** | 3.627 | 30.932 |
| CPU latency, batch 1, 4 threads | **14.95 ms** | 27.65 ms | 198.16 ms |
| GPU latency, batch 1 (median of 3 repeats) | 2.403 ms | **1.430 ms** | 4.776 ms |

* **H01 rejected (H11):** MobileNetV2's accuracy and its whole 95% Wilson interval are above 95%.
* **H02 rejected (H12):** MobileNetV2 has fewer parameters, a smaller file and fewer FLOPs than both other models.
* **No detectable accuracy difference** between the three models: CV repeated-measures ANOVA p = 0.80; holdout McNemar, all Holm p ≥ 0.18.
* At batch size 1 on the GPU, MobileNetV2 is slower than ResNet18 (per-layer overhead dominates); on the CPU it is the fastest.

Where to read more:

* [outputs/runs/final/statistical_reports/report.md](outputs/runs/final/statistical_reports/report.md): Module 3 report (verdicts, tests, per-crop table, seeds).
* [outputs/reports/ablation/ablation_summary.md](outputs/reports/ablation/ablation_summary.md): how configuration C was chosen (validation data only).
* [outputs/reports/protocol_deviations.md](outputs/reports/protocol_deviations.md): departures from the plan (DEV-1 to DEV-3) and why.
* [outputs/reports/final_benchmark_plan.md](outputs/reports/final_benchmark_plan.md): the plan and decision rules fixed before the runs.

## Clone

```bash
git clone https://github.com/christianbihasa/Thesis-DS16.git
cd Thesis-DS16
```

## Venv

```bash
python -m venv venv
```

### Windows

```powershell
.\venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
source venv/bin/activate
```

## Install

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the CUDA 13.0 build of PyTorch (`torch==2.14.0+cu130`) for
an NVIDIA GPU with a CUDA 13.x-capable driver. On a machine without a
compatible NVIDIA GPU, replace those two lines with the CPU build instead:
`pip install torch==2.14.0 torchvision==0.29.0`.

### Verify the PyTorch install

Run this after installing to confirm PyTorch picked up the GPU build and can
see your GPU:

```bash
python -c "
import torch
print('torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
else:
    print('WARNING: running on CPU. If you have an NVIDIA GPU, reinstall with:')
    print('  pip install torch==2.14.0+cu130 torchvision==0.29.0+cu130 --extra-index-url https://download.pytorch.org/whl/cu130')
"
```

Expected output on a working GPU install: `torch version: 2.14.0+cu130`,
`CUDA available: True`, and your GPU's name. If `torch.__version__` ends in
`+cpu` instead of `+cu130`, the CPU-only wheel was installed (common cause:
`pip` cache or a stale `--extra-index-url`) — reinstall with the command
printed above. If `CUDA available` is `False` even with the `+cu130` build,
your NVIDIA driver is likely too old for CUDA 13.x; run `nvidia-smi` and
check the driver's supported CUDA version, or fall back to the CPU build. On
Windows, also check that **Smart App Control** isn't blocking torch's DLLs
(Settings -> Privacy & security -> Windows Security -> App & browser control) —
turning it off cannot be undone without reinstalling Windows.

## Project Structure

```text
Thesis-DS16/
├── datasets/                   # Input images (git-ignored), one subfolder per crop
│   ├── coconut/
│   ├── corn/
│   ├── rice/
│   ├── cache/                  # Preprocessed Resize+Blur images (built by build_cache.py)
│   └── manifest.csv            # crop/disease_status/binary_label index, built by build_manifest.py
├── src/
│   ├── module1_preprocessing/
│   │   ├── build_manifest.py   # Crawls datasets/, excludes augmented-derivative images, dedupes, writes manifest.csv
│   │   ├── build_cache.py      # Stores the Resize+Blur output once (3.7 GB) and verifies it is pixel-identical
│   │   ├── transforms.py       # Resize, blur, normalize and train augmentation (no dataset needed)
│   │   └── preprocessing.py    # Manifest-driven Dataset, 80/10/10 split, class weights, loaders
│   ├── module2_training/
│   │   ├── models.py           # The three architectures with a binary head (no dataset needed)
│   │   ├── trainer.py          # ModelTrainer (validation loop, scheduler, early stopping, checkpointing, 95% pass gate)
│   │   ├── train_all.py        # Configs A/B/C, the shared training recipe, fine-tunes the three models
│   │   ├── evaluate.py         # Holdout metrics, latency, k-fold CV and aggregation, in separate stages
│   │   ├── gates.py            # Sanity gates G1-G6 run after training and holdout evaluation
│   │   ├── compare_ablation.py # Picks config A, B or C with the pre-registered rule (validation data only)
│   │   └── run_utils.py        # Seeding, run folders, provenance, keep-awake, atomic JSON writes
│   ├── module3_statistics/
│   │   ├── normality_tests.py      # Shapiro-Wilk per model/metric
│   │   ├── parametric_tests.py     # Repeated Measures ANOVA + Greenhouse-Geisser, Tukey HSD, paired t (Holm)
│   │   ├── non_parametric_tests.py # Friedman test + Nemenyi post-hoc
│   │   ├── holdout_tests.py        # Exact McNemar between models (Holm), Wilson interval
│   │   ├── correlation_tests.py    # Reformats evaluate.py's Pearson correlations
│   │   └── run_all.py              # Orchestrator: branch logic, H01/H02 verdicts, ranking, report
│   └── demo/                   # Defense demo (see Demo below)
│       ├── app.py              # Offline Gradio GUI: single photo, batch, model comparison, model card
│       ├── inference.py        # Loads checkpoints, preprocesses photos exactly like the evaluation
│       ├── gradcam.py          # Grad-CAM heatmaps
│       ├── parity_check.py     # Demo predictions vs. the thesis holdout predictions
│       ├── onnx_export.py      # ONNX export + verification + CPU timing
│       └── onnx_predict.py     # Predictor that needs only numpy, Pillow and onnxruntime
├── saved_models/<tag>/         # Best weights per run, *.pth (git-ignored)
└── outputs/
    ├── runs/<tag>/             # Everything one run produces (see below)
    └── reports/                # Write-ups: LR sweep, ablation summary, benchmark plan, protocol deviations
```

`outputs/` is git-ignored; results that go into the thesis are committed with `git add -f`
(the ablation `abl-*`, `final`, `final-s43`, `final-s44`, `final-lat-r1..3` and `cv35-sens` runs).
Checkpoints (`*.pth`) are never committed.

Every training or evaluation command takes a `--tag` (a run name). Nothing is ever overwritten
across runs: run `<tag>` writes only to `saved_models/<tag>/` and `outputs/runs/<tag>/`:

```text
outputs/runs/<tag>/
├── train/<model>_history.json   # per-epoch loss/acc/LR, best epoch, stopped by, gates G1-G4
├── train/<model>_run.json       # recipe, seed, timing, provenance (commit, GPU, manifest/cache hashes)
├── train/<model>_convergence.png
├── holdout/<model>.json         # test metrics, Wilson CI, per-crop table, predictions, gates G5-G6
├── latency/<model>.json         # two GPU latency passes (second in reverse model order)
├── cpu_profile/<model>.json     # FLOPs per image and two CPU latency passes (--cpu-profile)
├── cv_folds/<model>_fold<k>.json
├── confusion_matrices/
├── performance_metrics.json     # aggregated input for Module 3
└── statistical_reports/         # Module 3 output
```

## Pipeline

All commands are run **from the project root** with the virtual environment active. The `src.` imports and the `saved_models/` and `outputs/` paths are anchored to the repo root regardless of that working directory.

The final-benchmark procedure (which runs to do, in which order, and the decision rules fixed before
seeing results) is in [outputs/reports/final_benchmark_plan.md](outputs/reports/final_benchmark_plan.md).

### Module 1: Pre-processing

**Build the manifest first** (one-time, or whenever `datasets/` changes):

```bash
python -m src.module1_preprocessing.build_manifest
```

Crawls `datasets/{coconut,corn,rice}/`, skips any path containing an
augmented-derivative folder (e.g. `Augmented Dataset/`, `After Augmentation/`,
anything with "aug" in the name) so near-duplicate images can't leak across
train/val/test splits, deduplicates by content hash, and writes
`datasets/manifest.csv` with columns `file_path, crop, disease_status,
binary_label` (0 = healthy, 1 = diseased). Prints per-crop and healthy/diseased
counts. The label taxonomy is **not** unified across the merged source
datasets (e.g. rice has both `Rice`/`rice` and `Tungro`/`Rice Tungro` as
separate raw labels) — `disease_status` records the raw source folder name
as-is; review it before relying on anything beyond the binary label.

**Then build the image cache** (one-time, about 2 minutes; recommended):

```bash
python -m src.module1_preprocessing.build_cache
```

Steps 1-2 below are deterministic, so their output is stored once in `datasets/cache/` (3.7 GB
instead of re-decoding ~20 GB of photos every epoch). The command then checks 500 random images:
the cached input must be **pixel-identical** to the original pipeline, with and without
augmentation (`--verify-only --verify N` re-checks any time). The cache is used automatically only
if it was built from the current `manifest.csv`; set `THESIS_NO_CACHE=1` to bypass it.

Every image goes through:

1. Resize to 224x224
2. Gaussian blur (radius 1.5) for noise reduction
3. *(training images only, config C)* random horizontal and vertical flips, rotation up to 15°, and
   colour jitter (brightness 0.2, contrast 0.2, saturation 0.1; no hue, because colour is a disease signal)
4. Convert to tensor
5. Normalize with ImageNet mean and std

Validation, test and cross-validation held-out images never get step 3.

`ManifestDataset` reads `datasets/manifest.csv` and exposes the same `.classes`
(`["healthy", "diseased"]`) / `.targets` interface as `ImageFolder`. The data is split 80% train /
10% validation / 10% test with seed 42 — **exactly the split used by the LR sweep**: the 2,471-image
test set is checked against a stored fingerprint on every evaluation (gate G6). Loaders use batch
size 32 and `min(8, CPUs)` workers (override with `THESIS_NUM_WORKERS`).

`python -m src.module1_preprocessing.preprocessing` prints the image source, split sizes, the
fingerprint check, the class weights and an augmented sample batch.

**Class imbalance:** the dataset is heavily skewed toward diseased images
(coconut especially, ~99% diseased). `compute_class_weights()` computes
inverse-frequency weights from the **training split only** and exposes them as
`class_weights`; `train_all.py` and `evaluate.py`'s cross-validation both pass
these into `nn.CrossEntropyLoss(weight=...)` so the minority (healthy) class
isn't drowned out, without duplicating or dropping any images.

### Module 2: Training and evaluation

**Training configurations** (the learning rate 1e-4 was chosen on validation loss from the 1e-3 to
1e-6 sweep, see [learning_rate_comparison.md](outputs/reports/learning_rate_comparison.md)):

| Config | Optimizer | LR schedule | Training augmentation |
| --- | --- | --- | --- |
| `A` | Adam, lr 1e-4 | constant | none |
| `B` | Adam, lr 1e-4 | `ReduceLROnPlateau` on val loss (factor 0.1, patience 1, min 1e-6) | none |
| `C` | AdamW, lr 1e-4, weight decay 1e-2 | as B | flips, rotation, colour jitter |

All configs: class-weighted cross-entropy, batch 32, up to 25 epochs, early stopping after 5 epochs
without a validation-loss improvement, best-validation-loss checkpoint. The recipe is defined once
(`build_training_components` in `train_all.py`) and used by both training and cross-validation.

**Train:**

```bash
python -m src.module2_training.train_all --config A --seed 42 --tag abl-A-s42
```

| Option | Description |
| --- | --- |
| `--config {A,B,C}` | Training configuration (default A) |
| `--seed N` | Training seed: weight init, shuffle order, augmentation draws — never the data split (default 42) |
| `--tag NAME` | Run name (default `<config>-s<seed>`) |
| `--models a,b` | Train only some models, e.g. re-run `vgg16` after a crash |
| `--max-epochs N` | Epoch cap (default 25; use 1-2 for smoke tests) |

* Loads ImageNet-pre-trained `MobileNetV2`, `ResNet18`, and `VGG16` from `torchvision.models`, replaces each classifier head with a binary layer, and fine-tunes every layer.
* Seeds Python/NumPy/PyTorch with the same seed before each model. cuDNN stays non-deterministic for speed, so runs are *seeded, not bit-exact*.
* Prints, per epoch, **"Target Pass?"** (the thesis's 95% validation-accuracy gate) separately from **"Best (saved)?"** (the checkpoint criterion, validation loss), plus the current learning rate.
* After each model, runs the sanity gates G1-G4 (no collapse, learned something, reached 95%, not stopped by the epoch cap while still improving) and prints PASS/FAIL.
* Asks Windows not to sleep while it runs (`keep_awake()`; released when the process exits), so long unattended runs aren't interrupted. Sleep from closing the lid or unplugging still follows your power settings.
* Records provenance with every model: commit (and whether the working tree was dirty), GPU, driver, torch/CUDA versions, manifest and cache hashes, test fingerprint, timing.

**Choose the configuration** after the ablation runs (`abl-A-s42`, `abl-A-s43`, `abl-B-s42`, `abl-C-s42`):

```bash
python -m src.module2_training.compare_ablation
```

Applies the decision rule fixed in advance (final_benchmark_plan.md §5.2) to **validation** losses
only and writes `outputs/reports/ablation/ablation_summary.md` + `decision.json`. It never reads test
results. If the decision is borderline it says which config needs a second seed.

**Evaluate** (stages can run separately or all at once):

```bash
# holdout + latency + aggregate, from saved_models/abl-C-s42/ (example)
python -m src.module2_training.evaluate --tag final --checkpoint-tag abl-C-s42 --skip-cv

# 5-fold cross-validation with config C (resumable; one fold or model at a time also works)
python -m src.module2_training.evaluate --tag final --config C --cv
python -m src.module2_training.evaluate --tag final --config C --cv --models vgg16 --fold-ids 3

# supplementary: FLOPs per image and CPU latency (4 threads), not run by default
python -m src.module2_training.evaluate --tag final --checkpoint-tag abl-C-s42 --cpu-profile

# combine everything into outputs/runs/final/performance_metrics.json
python -m src.module2_training.evaluate --tag final --aggregate

# as used for the final results: GPU latency from 3 re-measurements (scenario S16)
# and extra-seed holdouts reported alongside
python -m src.module2_training.evaluate --tag final --config C --aggregate \
    --latency-repeat-tags final-lat-r1,final-lat-r2,final-lat-r3 --seed-tags final-s43,final-s44
```

| Option | Description |
| --- | --- |
| `--tag NAME` | Output folder `outputs/runs/<tag>/` (required) |
| `--checkpoint-tag NAME` | Read checkpoints from `saved_models/<name>/` (default: `--tag`) |
| `--holdout` / `--latency` / `--cv` / `--aggregate` | Run only these stages (default: all, in this order) |
| `--cpu-profile`, `--cpu-threads N` | Supplementary stage: FLOPs per image and CPU latency (default 4 threads); runs only when asked for |
| `--skip-cv` | With no stage flags: everything except CV |
| `--config`, `--seed` | Training recipe and seed for CV folds (fold k uses seed + k) |
| `--models`, `--fold-ids` | Subsets, e.g. to run folds on several GPUs in parallel |
| `--folds N`, `--cv-epochs N` | Number of folds (default 5), epoch cap per fold (default 25) |
| `--latency-warmup N`, `--latency-runs N` | Latency protocol for GPU and CPU (default 50 warm-up + 100 timed images) |
| `--latency-repeat-tags a,b,c` | Aggregate only: take GPU latency from these re-measurement runs, median of the repeats (scenario S16) |
| `--seed-tags a,b` | Aggregate only: add the holdout accuracy/F1 of these extra-seed runs as mean ± std |

What it computes:

* **Holdout** (the 10% test split): accuracy with its 95% Wilson interval, macro precision/recall/F1/specificity, confusion matrices, a **per-crop table with counts** (coconut has only 10 healthy test images), and gates G5 (both classes recalled ≥ 80%) and G6 (same test set as the sweep).
* **Latency**: parameter count, checkpoint size and batch-size-1 GPU latency for all models back to back, then again in reverse order. A model whose mean moves by more than one standard deviation between the passes is flagged as unstable; re-measure under new tags and pass them to `--latency-repeat-tags`.
* **CPU profile** (`--cpu-profile`): FLOPs for one 224x224 image (`torch.utils.flop_counter`; a multiply-add counts as 2, so MACs = FLOPs / 2) and batch-size-1 CPU latency with a fixed thread count, using the same two-pass protocol.
* **Cross-validation**: stratified 5-fold CV on the full dataset, retraining each model per fold with the chosen config (augmentation on the fold's training images only) and per-fold class weights. Each fold is saved as soon as it finishes; re-running the same command skips finished folds.
* **Aggregate**: combines the pieces into `performance_metrics.json` (keys `config`, `models`, `correlations`, `arrays`; `arrays` holds `cv_accuracy`, `cv_f1`, `latency_ms`, `cpu_latency_ms` (if measured), `y_true`, `y_pred` per model for Module 3) plus Pearson correlations between complexity and performance (n = 3 models: descriptive only).

### Module 3: Statistical tests

Runs the hypothesis-testing pipeline from the thesis (Ch. III) on a run's `performance_metrics.json`:

```bash
python -m src.module3_statistics.run_all --tag final
```

| Option | Description |
| --- | --- |
| `--tag NAME` | Reads `outputs/runs/<tag>/performance_metrics.json`, writes `outputs/runs/<tag>/statistical_reports/` |
| `--metrics-path PATH`, `--report-dir DIR` | Explicit input/output instead of `--tag` |
| `--alpha FLOAT` | Significance level (default 0.05) |

For each of `cv_accuracy`, `cv_f1`, `latency_ms` and (when measured) `cpu_latency_ms`: runs **Shapiro-Wilk** per model, then branches to **Repeated Measures ANOVA** (with the Greenhouse-Geisser-corrected p-value alongside) **→ Tukey HSD and Holm-corrected paired t-tests** (if normal) or **Friedman → Nemenyi** (if not). `cv_accuracy`/`cv_f1` are skipped gracefully if CV wasn't run. It also runs **exact McNemar tests** between every pair of models on the holdout predictions (Holm-corrected), and computes explicit verdicts for:

* **H01/H11** — MobileNetV2's holdout test accuracy vs. the 95% threshold (primary evidence), always reported with its 95% Wilson interval and the CV mean ± std, and flagged when the interval contains 95%.
* **H02/H12** — MobileNetV2's parameters, checkpoint size and (when measured) FLOPs per image vs. ResNet18 and VGG16; H12 requires it to be lighter on every measure. This is a direct descriptive comparison (single scalars per model, so no significance test applies). The tested GPU and CPU latency distributions are reported alongside as supporting evidence, not as the H02 criterion.

This module only reads the JSON file — it doesn't import torch or touch the dataset, so it can run on its own once `performance_metrics.json` exists.

Outputs: `statistical_reports/report.md` (verdicts, ranking, holdout across seeds, per-metric tests, McNemar, per-crop table, holdout gates, correlations) and `statistical_reports/results.json` (the same as structured JSON).

## Demo (thesis defense)

A demonstration harness for the evaluated models; it is not a production app. Everything runs offline
on this machine, on the CPU by default (4 threads, as in the thesis CPU-latency measurement), using the
seed-42 configuration-C checkpoints in `saved_models/abl-C-s42/`: the models behind every holdout number.

**Setup** (on top of the normal install):

```bash
python -m pip install -r requirements-demo.txt
```

The checkpoints are not in git. Copy `saved_models/abl-C-s42/` (three `*_best.pth` files, 564 MB;
MobileNetV2 alone is 8.7 MB) from the group's shared drive, and check each file's SHA-256 against
`checkpoint.sha256` in `outputs/runs/final/holdout/<model>.json`:

```powershell
Get-FileHash saved_models\abl-C-s42\mobilenetv2_best.pth -Algorithm SHA256
```

### GUI

```bash
python -m src.demo.app            # opens http://127.0.0.1:7860
```

| Tab | Does |
| --- | --- |
| Single photo | Healthy / diseased with confidence and time taken, plus a Grad-CAM heatmap of where the model looked |
| Batch | Many photos or a `.zip`: gallery, table, totals and a CSV download |
| Compare models | The same photos through MobileNetV2, ResNet18 and VGG16, each timed one photo at a time |
| About | Model card built from `outputs/runs/final/performance_metrics.json`, plus limitations |

Results below the confidence slider (default 80%) are marked **uncertain**; this is display only and
changes no reported metric. The model answers healthy or diseased for any photo, including ones that
are not a rice, corn or coconut leaf. Options: `--device cuda`, `--threads N`, `--port N`, `--no-browser`.

### Parity check: the demo is the evaluated model

```bash
python -m src.demo.parity_check
```

Runs all 2,471 test images from their original files through the demo's own preprocessing and models
(CPU) and compares every prediction with the holdout predictions saved by `evaluate.py`. Writes
`outputs/runs/demo-parity/parity.json`.

### ONNX export and PyTorch-free prediction

```bash
python -m src.demo.onnx_export                                   # export + verify + time
python -m src.demo.onnx_predict path/to/leaf.jpg path/to/folder  # needs only numpy, Pillow, onnxruntime
```

`onnx_export` writes `saved_models/abl-C-s42/onnx/<model>.onnx` and `outputs/runs/onnx/onnx_report.json`.
It checks that ONNX Runtime's outputs match PyTorch's, that `onnx_predict`'s NumPy preprocessing matches
the evaluation pipeline, and that the PyTorch-free path reproduces every holdout prediction. It then
times ONNX Runtime on the CPU with the thesis protocol (batch 1, 50 warm-up + 100 timed images,
4 threads, two passes in opposite model orders).

**Verified (5 Nov 2026):**

* Demo path (`parity_check`): **2,471 / 2,471** predictions match the thesis holdout for each model;
  accuracy 97.17% / 97.17% / 96.64%, exactly as reported.
* ONNX export (`onnx_export`): ONNX Runtime logits within 6e-6 of PyTorch; NumPy preprocessing identical
  to the evaluation pipeline (max difference 0 over 200 test images); the PyTorch-free path also matches
  **2,471 / 2,471** predictions per model. ONNX files: MobileNetV2 8.7 MB, ResNet18 42.7 MB, VGG16 512 MB.

ONNX Runtime CPU latency: see `outputs/runs/onnx-lat-r*/onnx_latency.json`.

## Troubleshooting & Tips

### Missing Dependency Error

If you encounter a missing dependency error, reinstall all required packages:

```bash
python -m pip install -r requirements.txt
```

Or set the virtual environment in VS Code:

1. Press `Ctrl + Shift + P`
2. Type `Python: Select Interpreter`
3. Select the `venv` interpreter (`.\venv\Scripts\python.exe`)

### Inactive Virtual Environment

If your virtual environment is not active, activate it before executing scripts:

#### Windows

```powershell
.\venv\Scripts\Activate.ps1
```

#### macOS / Linux

```bash
source venv/bin/activate
```

### `ModuleNotFoundError: No module named 'src'`

Run the scripts as modules from the project root (`python -m src.module2_training.train_all`), not as `python src/module2_training/train_all.py`. (Direct script execution also works now — both `train_all.py` and `evaluate.py` bootstrap the repo root onto `sys.path` themselves — but running as a module from the project root is the more standard approach.)

### `FileNotFoundError: Missing checkpoint ... Run train_all.py first`

`evaluate.py` loads `saved_models/<checkpoint-tag>/*_best.pth`. Train with the same `--tag` first, or point `--checkpoint-tag` at the run that holds the checkpoints.

### `FileNotFoundError: Missing 'datasets/manifest.csv'`

Run `python -m src.module1_preprocessing.build_manifest` first (see Module 1 above).

### `FileNotFoundError` when running `module3_statistics.run_all`

Module 3 reads `outputs/runs/<tag>/performance_metrics.json`, which `evaluate.py --aggregate` writes after the holdout and latency stages. Run Module 2's evaluation for that tag first.

### `Image source: original files (...)` instead of `cache`

The cache is missing or was built from a different `manifest.csv`. Run `python -m src.module1_preprocessing.build_cache`. Everything still works without it, just slower (each epoch re-decodes the original photos).

### `WARNING: uncommitted changes to tracked files`

The run is recorded with `git_dirty: true`. Fine for experiments, but commit before any run whose results go into the thesis. Because the final results are committed, re-running `--aggregate` or Module 3 on them modifies tracked files and prints this warning; that is harmless there, since the aggregate keeps the holdout runs' provenance rather than recording its own.

### Pre-trained Weights Download

The first run of `train_all.py` downloads the ImageNet weights (VGG16 is about 528 MB) and caches them locally, requiring an active internet connection.
