# Learning-Rate Sweep: MobileNetV2 vs ResNet18 vs VGG16

**Date:** 2026-09-25 · **Hardware:** NVIDIA RTX 4070 Laptop GPU (CUDA, torch 2.14.0+cu130)

## Setup

| | |
|---|---|
| Learning rates | 1e-4, 1e-5, 1e-6 (new runs) + 1e-3 (previous default, reference) |
| Run artifacts | `outputs/reports/lr_sweep/lr-<value>/`. The per-run experiment branches were merged into this archive and deleted; the 1e-3 reference comes from `BIHASA` (`bee24b0`) |
| Only change per run | `LEARNING_RATE` in `src/module2_training/train_all.py` (also used by `evaluate.py`'s CV) |
| Held constant | Adam, class-weighted cross-entropy, batch 32, max 25 epochs, early stopping patience 5 on val loss, 80/10/10 split with seed 42, same `manifest.csv` |
| Evaluation | `python -m src.module2_training.evaluate --skip-cv` on the best-val-loss checkpoint |
| Test set | Identical 2,471 images (503 healthy / 1,968 diseased) across every run, verified from saved `y_true` |
| Checkpoints | Kept locally in `saved_models/lr-<value>/` (not committed; VGG16 is 537 MB) |

### What's in `lr_sweep/`

| Path | Contents |
|---|---|
| `settings.json` | Every setting shared across runs, the one that varied, hardware, source commits, start/end times, per-model training time |
| `lr-<value>/training_history.json` | Per-epoch train/val loss and accuracy, 95%-target flags |
| `lr-<value>/performance_metrics.json` | Test metrics, per-class metrics, confusion matrices, latency samples, raw `y_true`/`y_pred` |
| `lr-<value>/*_convergence.png` | Per-model loss and accuracy curves |
| `lr-<value>/confusion_matrices/` | Row-normalised test confusion matrices |
| `lr-<value>/console_*.txt` | Raw console output of `train_all` / `evaluate` (1e-4, 1e-5, 1e-6 only) |
| `lr_comparison_curves.png` | All learning rates overlaid per model (figure below) |
| `compare_runs.py` | Regenerates the tables, McNemar tests and the overlay figure from the folders above: `python outputs/reports/lr_sweep/compare_runs.py` |

## Results

"Best epoch" is the checkpoint that was saved and evaluated. "Final val loss" is the last epoch that ran before early stopping (or the 25-epoch cap). "≥95% epoch" is the first epoch where validation accuracy reached the thesis's 95% target.

| LR | Model | Epochs run | Stopped by | Best epoch | ≥95% epoch | Best val loss | Final val loss | Test acc | Macro F1 | Latency (ms/img) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1e-3 | MobileNetV2 | 16 | early stop | 11 | 3 | 0.0998 | 0.1046 | 95.51% | 0.9345 | 3.01 ± 1.11 |
| 1e-3 | ResNet18 | 20 | early stop | 15 | 5 | 0.1125 | 0.1264 | 95.31% | 0.9290 | 3.07 ± 1.16 |
| 1e-3 | VGG16 | 8 | early stop | 3 | never | **0.6903** | 0.6956 | **79.64%** | **0.4433** | 7.16 ± 2.87 |
| **1e-4** | MobileNetV2 | 9 | early stop | 4 | 1 | **0.0734** | 0.1061 | 95.71% | 0.9369 | 3.03 ± 1.05 |
| **1e-4** | ResNet18 | 9 | early stop | 4 | 3 | **0.0768** | 0.1052 | **96.60%** | **0.9496** | 2.85 ± 0.86 |
| **1e-4** | VGG16 | 14 | early stop | 9 | 2 | **0.0878** | 0.1230 | **97.09%** | **0.9558** | 6.72 ± 3.04 |
| 1e-5 | MobileNetV2 | 14 | early stop | 9 | 2 | 0.0759 | 0.0924 | **96.20%** | **0.9436** | 3.53 ± 1.48 |
| 1e-5 | ResNet18 | 9 | early stop | 4 | 2 | 0.0856 | 0.1082 | 95.83% | 0.9384 | 2.79 ± 0.93 |
| 1e-5 | VGG16 | 8 | early stop | 3 | 3 | 0.0928 | 0.1693 | 95.87% | 0.9390 | 6.85 ± 2.76 |
| 1e-6 | MobileNetV2 | 25 | **epoch cap** | 25 | 15 | 0.0984 | 0.0984 | 94.78% | 0.9247 | 2.84 ± 0.57 |
| 1e-6 | ResNet18 | 25 | **epoch cap** | 25 | 9 | 0.0963 | 0.0963 | 96.40% | 0.9462 | 2.95 ± 0.76 |
| 1e-6 | VGG16 | 14 | early stop | 9 | 6 | 0.1098 | 0.1212 | 94.90% | 0.9267 | 6.73 ± 2.06 |

Bold marks each model's best value across learning rates, plus the VGG16 failure at 1e-3.

### Per-class recall on the test set

| LR | MobileNetV2 healthy / diseased | ResNet18 healthy / diseased | VGG16 healthy / diseased |
|---|---|---|---|
| 1e-3 | 96.8% / 95.2% | 91.1% / 96.4% | **0.0% / 100.0%** |
| 1e-4 | 96.0% / 95.6% | 97.2% / 96.4% | 95.0% / 97.6% |
| 1e-5 | 96.2% / 96.2% | 95.6% / 95.9% | 95.8% / 95.9% |
| 1e-6 | 96.8% / 94.3% | 95.6% / 96.6% | 97.6% / 94.2% |

### Are the accuracy differences real? (paired McNemar tests)

Every run predicts the same 2,471 test images. The exact McNemar test compares the images that one learning rate classifies correctly and the other gets wrong.

| Model | 1e-4 vs 1e-5 | 1e-4 vs 1e-6 | 1e-5 vs 1e-6 | 1e-3 vs 1e-4 |
|---|---|---|---|---|
| MobileNetV2 | p = 0.23 (no difference) | p = 0.022 (1e-4 better) | p < 0.001 (1e-5 better) | p = 0.70 (no difference) |
| ResNet18 | p = 0.034 (1e-4 better) | p = 0.64 (no difference) | p = 0.10 (no difference) | p = 0.002 (1e-4 better) |
| VGG16 | p = 0.001 (1e-4 better) | p < 0.001 (1e-4 better) | p = 0.006 (1e-5 better) | p < 0.001 (1e-4 better) |

That's 12 tests on one training run per setting. With a Bonferroni-corrected threshold (0.05 / 12 ≈ 0.004), only the results shown as p ≤ 0.002 or p < 0.001 hold. The 0.006, 0.022 and 0.034 results are suggestive, not conclusive.

### Loss curves

![Loss and validation accuracy per model across learning rates](lr_sweep/lr_comparison_curves.png)

Solid lines are validation loss, dashed lines are training loss (log scale). The bottom row is validation accuracy, with the dotted line at the 95% target.

## Diagnosis

### 1e-3 (previous default): too high, VGG16 collapsed

- **VGG16 failed completely.** Training and validation loss stayed at about 0.69 (ln 2, the value for random guessing between two classes) from the first epoch. Validation accuracy jumped between 0.19 and 0.81, the healthy and diseased shares of the validation set, meaning the model labelled every image as one class. On the test set it predicted "diseased" for every image (healthy recall 0%). VGG16 has no BatchNorm, so a large Adam step size can push it into saturation it never recovers from.
- **MobileNetV2 and ResNet18 trained, but unevenly.** Validation loss jumped by 31–41% between epochs, and their best validation loss (0.100 / 0.112) was clearly worse than at 1e-4 or 1e-5.
- **Consequence for the thesis:** the results in `outputs/logs/performance_metrics.json` and `outputs/statistical_reports/` on `BIHASA` compare two working models with one broken VGG16. The architecture ranking, and anything built on it, needs to be redone.

### 1e-4: best overall, fast convergence, then overfitting

- It gives the lowest best validation loss for all three models, and the best test accuracy and F1 for ResNet18 and VGG16. Its MobileNetV2 is statistically tied with 1e-5.
- It converges fastest: best checkpoint by epoch 4 (MobileNetV2, ResNet18) or epoch 9 (VGG16), and the 95% target within 1–3 epochs.
- **After the best epoch the models overfit, rather than overshoot.** Training loss keeps falling (to 0.03–0.04) while validation loss rises 30–45% above its minimum. There's some noise, notably one ResNet18 spike (0.086 → 0.230 → 0.108 over epochs 6–8), but no divergence. Early stopping catches this correctly.

### 1e-5: smooth, good for MobileNetV2, overfits VGG16 faster

- These are the smoothest curves before the best epoch. MobileNetV2 reaches its best test accuracy here (96.2%, tied with 1e-4).
- VGG16 overfits hardest at this rate: training loss reaches 0.016 by epoch 8 while validation loss nearly doubles (0.093 → 0.169). The noisier updates at 1e-4 seem to act as regularisation for the 138-million-parameter VGG16.
- This is not underfitting; every model met the 95% target by epoch 3.

### 1e-6: too low, underfitting

- MobileNetV2 and ResNet18 **used all 25 epochs**, with validation loss still falling at the last epoch. Their training and validation losses stay close together (MobileNetV2: 0.088 vs 0.098), which is the textbook sign of an under-trained model, not an overfitted one.
- MobileNetV2 needed 15 epochs just to reach the 95% target, and its test accuracy (94.8%) is significantly worse than at 1e-5.
- ResNet18's test accuracy (96.4%) is competitive, but it takes about 6× the epochs for no gain over 1e-4.
- VGG16 still early-stopped (best at epoch 9), with a worse best validation loss (0.110) than any other working setting.

### Latency

Latency only depends on the architecture, not the learning rate. The spread across learning rates (MobileNetV2 2.84–3.53 ms, ResNet18 2.79–3.07 ms, VGG16 6.72–7.16 ms) is within one standard deviation of the measurement noise. The ranking is the same in every run: ResNet18 ≈ MobileNetV2, both less than half of VGG16. At batch size 1 on this GPU, MobileNetV2 has no latency advantage over ResNet18. Keep that in mind for H02, which relies on parameters and model size, not speed.

## Recommendations before the final thesis benchmarks

1. **Change the default to `LEARNING_RATE = 1e-4`** for all three architectures. It's best or tied-best for each model, and using one shared learning rate keeps the architecture comparison fair. Don't go below 1e-5: at 1e-6, 25 epochs isn't enough to converge.
2. **Add `ReduceLROnPlateau`** (for example `factor=0.1, patience=2` on validation loss), keeping early-stopping patience at 5 so the scheduler can act before training stops. At 1e-4 every model peaks within 4–9 epochs and then plateaus or overfits. Dropping to 1e-5 at that point combines 1e-4's fast start with 1e-5's smoother fine-tuning. It's a small change in `ModelTrainer`, one `scheduler.step(val_loss)` per epoch. `CosineAnnealingLR` over 25 epochs is a reasonable alternative.
3. **Address overfitting, which is now the main problem, not the learning rate.** The training transforms have no augmentation (just resize, blur and normalise), and there's no weight decay. Adding random flips, small rotations and colour jitter to the *training* split only, and/or switching to `AdamW(weight_decay=1e-4)`, should delay the point where validation loss starts rising.
4. **One run per setting isn't enough for the thesis.** Several of the gaps above are 10–25 images out of 2,471 and don't survive multiple-comparison correction. Before reporting final numbers, run the chosen setup with 5-fold CV (`evaluate.py` without `--skip-cv`, which will pick up the new learning rate automatically) or with 3 or more seeds, and report the mean ± std. Module 3's tests expect this data anyway.
5. **A further learning-rate search is optional.** Once the scheduler and augmentation are in, a quick check of 3e-5 against 1e-4 would confirm the choice, but the 1e-4 to 1e-5 range is already flat for MobileNetV2. Re-running points 2 and 3 with CV is a better use of GPU time than more fixed learning rates.
6. **Re-run Modules 2 and 3 on the final configuration** and replace the `BIHASA` outputs. Any results produced at lr = 1e-3 include the collapsed VGG16.
