# Thesis tables and numbers (run `corn-final`)

Generated 2026-11-29 07:53 by `python -m src.module3_statistics.thesis_tables`.

## Table III.1: Dataset composition after removing exact duplicates

| Source | Healthy | Diseased | Total |
|---|---|---|---|
| Acharya (Kaggle) | 2,000 | 2,225 | 4,225 |
| TARI (Zenodo) | 52 | 268 | 320 |
| **Total** | **2,052 (45.1%)** | **2,493 (54.9%)** | **4,545** |

Source labels (Figure IV.4 mapping):

| Source | Source label | Binary class | Images |
|---|---|---|---|
| Acharya (Kaggle) | Healthy | healthy | 2,000 |
| Acharya (Kaggle) | Infected | diseased | 2,225 |
| TARI (Zenodo) | Healthy | healthy | 52 |
| TARI (Zenodo) | ZEAMX Maize lethal necrosis | diseased | 102 |
| TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | diseased | 81 |
| TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | diseased | 85 |

## Split (80/10/10, seed 42) and test set per source (Table IV.2)

| Split | Images | Healthy | Diseased |
|---|---|---|---|
| train | 3,636 | 1,627 | 2,009 |
| val | 454 | 200 | 254 |
| test | 455 | 225 | 230 |

| Source | Test images | Healthy | Diseased |
|---|---|---|---|
| Acharya (Kaggle) | 426 | 222 | 204 |
| TARI (Zenodo) | 29 | 3 | 26 |
| **Total** | **455** | **225** | **230** |

Class weights (training split, n / (2 x count)): healthy **1.1174**, diseased **0.9049**.

## Table III.2: Final training configuration (configuration A)

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.0001, no weight decay |
| Batch size | 32 |
| Learning-rate schedule | Constant learning rate |
| Augmentation | None |

Placeholders: [[CONFIG]] = A; [[T32_OPTIMIZER]] = Adam, learning rate 0.0001, no weight decay; [[T32_SCHEDULE]] = Constant learning rate

## Table IV.3: Learning-rate sweep, best validation loss (chosen: 0.0001)

| LR | MobileNetV2 | ResNet18 | VGG16 |
|---|---|---|---|
| 1e-06 | 0.0825 | 0.0804 | 0.0593 |
| 1e-05 | 0.0128 | 0.0233 | 0.0262 |
| 0.0001 | **0.0063** | **0.0027** | **0.0021** |
| 0.001 | 0.0101 | 0.0324 | 0.2796 (failed G2) |

*Note. Bold marks each model's lowest validation loss. All three models agree.*

## Table IV.4: Ablation, best validation loss (decision: configuration A)

| Config | MobileNetV2 | ResNet18 | VGG16 |
|---|---|---|---|
| A. Adam, constant LR | 0.0083 | 0.0033 | 0.0069 |
| B. A + scheduler | 0.0112 | 0.0087 | 0.0195 |
| C. B + augmentation + AdamW | 0.0025 | 0.0063 | 0.0041 |
| Noise band δ | 0.0054 | 0.0050 | 0.0097 |

- B vs A: not adopted; A kept (MobileNetV2 tie, ResNet18 worse, VGG16 worse; seeds [42] vs [42]).
- C vs A: not adopted; A kept (MobileNetV2 better, ResNet18 tie, VGG16 tie; seeds [42, 43] vs [42, 43]).

## Training results of the final models (new table: training results)

| Model | Epochs run | Best epoch | Stopped by | First epoch ≥ 95% val acc | Loss train / val @ best | Accuracy train / val @ best | Val − train loss @ best | Training time (min) | Seconds per epoch |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 12 | 7 | early_stop | 1 | 0.0045 / 0.0110 | 99.89% / 99.34% | +0.0066 | 2.0 | 10.1 |
| ResNet18 | 20 | 15 | early_stop | 1 | 0.0002 / 0.0016 | 100.00% / 100.00% | +0.0015 | 2.3 | 6.8 |
| VGG16 | 25 | 25 | epoch_cap | 1 | 0.0000 / 0.0021 | 100.00% / 100.00% | +0.0021 | 29.4 | 70.5 |

Checkpoints: corn-abl-A-s42 (lowest validation loss epoch).

## Table IV.1: Final results (seed 42 holdout unless stated)

| Measure | MobileNetV2 | ResNet18 | VGG16 |
|---|---|---|---|
| Test accuracy [95% Wilson CI], seed 42 | **100.00%** [99.16, 100.00] | **100.00%** [99.16, 100.00] | 99.12% [97.76, 99.66] |
| Sensitivity (diseased recall) | **100.00%** | **100.00%** | 99.13% |
| Specificity (healthy recall) | **100.00%** | **100.00%** | 99.11% |
| Precision (diseased) | **100.00%** | **100.00%** | 99.13% |
| F1-score (diseased) | **100.00%** | **100.00%** | 99.13% |
| Macro-F1 | **1.000** | **1.000** | 0.991 |
| Holdout accuracy, seeds 42/43/44 | 99.78 ± 0.22% | 99.71 ± 0.51% | 99.41 ± 0.25% |
| 5-fold CV accuracy | 99.58 ± 0.09% | 99.60 ± 0.17% | 98.88 ± 0.75% |
| Parameters | **2,226,434** | 11,177,538 | 134,268,738 |
| Checkpoint size | **8.73 MB** | 42.72 MB | 512.21 MB |
| GFLOPs per 224x224 image | **0.599** | 3.627 | 30.932 |
| CPU latency, batch 1, 4 threads | **14.08 ms** | 27.56 ms | 197.54 ms |
| GPU latency, batch 1 (median of repeats) | 4.859 ms | **2.725 ms** | 4.990 ms |

### Ratios quoted in the text (MobileNetV2 vs ResNet18 / VGG16)

- fewer parameters: 5.0x and 60.3x
- smaller checkpoint: 4.9x and 58.7x
- fewer FLOPs: 6.1x and 51.6x
- CPU latency: 1.96x and 14.0x faster
- GPU latency: ResNet18 / MobileNetV2 = 0.56; VGG16 / MobileNetV2 = 1.03 (>1 means MobileNetV2 is faster)
- MobileNetV2 negative predictive value (healthy predictions that are truly healthy): 100.00% (0 missed diseased leaves); precision 100.00% (0 false alarms of 225 healthy)

## Table IV.5: Confusion matrices (seed 42; diseased = positive class)

| Model | Healthy → Healthy | Healthy → Diseased | Diseased → Healthy | Diseased → Diseased |
|---|---|---|---|---|
| MobileNetV2 | 225 | 0 | 0 | 230 |
| ResNet18 | 225 | 0 | 0 | 230 |
| VGG16 | 223 | 2 | 2 | 228 |

## Table IV.6: Results per source dataset, per model

Accuracy [95% Wilson CI]; healthy recall / diseased recall; n = healthy / diseased test images.

| Group | n (H / D) | MobileNetV2 | ResNet18 | VGG16 |
|---|---|---|---|---|
| Acharya (Kaggle) | 222 / 204 | 100.00% [99.1, 100.0] (100.00 / 100.00) | 100.00% [99.1, 100.0] (100.00 / 100.00) | 99.06% [97.6, 99.6] (99.10 / 99.02) |
| TARI (Zenodo) | 3 / 26 | 100.00% [88.3, 100.0] (100.00 / 100.00) | 100.00% [88.3, 100.0] (100.00 / 100.00) | 100.00% [88.3, 100.0] (100.00 / 100.00) |

## Table IV.7: Results per source label (disease), per model

Accuracy [95% Wilson CI]; healthy recall / diseased recall; n = healthy / diseased test images.

| Group | n (H / D) | MobileNetV2 | ResNet18 | VGG16 |
|---|---|---|---|---|
| Acharya (Kaggle) | Healthy | 222 / 0 | 100.00% [98.3, 100.0] (100.00 / –) | 100.00% [98.3, 100.0] (100.00 / –) | 99.10% [96.8, 99.8] (99.10 / –) |
| Acharya (Kaggle) | Infected | 0 / 204 | 100.00% [98.2, 100.0] (– / 100.00) | 100.00% [98.2, 100.0] (– / 100.00) | 99.02% [96.5, 99.7] (– / 99.02) |
| TARI (Zenodo) | Healthy | 3 / 0 | 100.00% [43.9, 100.0] (100.00 / –) | 100.00% [43.9, 100.0] (100.00 / –) | 100.00% [43.9, 100.0] (100.00 / –) |
| TARI (Zenodo) | ZEAMX Maize lethal necrosis | 0 / 7 | 100.00% [64.6, 100.0] (– / 100.00) | 100.00% [64.6, 100.0] (– / 100.00) | 100.00% [64.6, 100.0] (– / 100.00) |
| TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | 0 / 13 | 100.00% [77.2, 100.0] (– / 100.00) | 100.00% [77.2, 100.0] (– / 100.00) | 100.00% [77.2, 100.0] (– / 100.00) |
| TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | 0 / 6 | 100.00% [61.0, 100.0] (– / 100.00) | 100.00% [61.0, 100.0] (– / 100.00) | 100.00% [61.0, 100.0] (– / 100.00) |

## Holdout accuracy across seeds

| Model | Seed 42 | Seed 43 | Seed 44 | Mean ± SD |
|---|---|---|---|---|
| MobileNetV2 | 100.00% | 99.56% | 99.78% | 99.78% ± 0.22% |
| ResNet18 | 100.00% | 99.12% | 100.00% | 99.71% ± 0.51% |
| VGG16 | 99.12% | 99.56% | 99.56% | 99.41% ± 0.25% |

## 5-fold CV held-out accuracy

| Model | F1 | F2 | F3 | F4 | F5 | Mean ± SD | Macro-F1 |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 99.45 | 99.56 | 99.67 | 99.67 | 99.56 | 99.58 ± 0.09 | 0.996 ± 0.001 |
| ResNet18 | 99.78 | 99.56 | 99.45 | 99.78 | 99.45 | 99.60 ± 0.17 | 0.996 ± 0.002 |
| VGG16 | 99.23 | 99.23 | 97.58 | 98.90 | 99.45 | 98.88 ± 0.75 | 0.989 ± 0.008 |

CV folds with failed blocking gates: none

## Statistical tests (Section IV.E text)

- **cv_accuracy**: Shapiro-Wilk p = 0.314/0.086/0.049 -> Friedman χ² = 6.78, p = 0.034; Nemenyi run: True
  - Nemenyi: {"mobilenetv2|resnet18": 0.9863120493298858, "mobilenetv2|vgg16": 0.06888689651544055, "resnet18|vgg16": 0.09929240181999455}
- **cv_f1**: Shapiro-Wilk p = 0.315/0.087/0.050 -> repeated-measures ANOVA F = 4.22, p = 0.056; Greenhouse-Geisser ε = 0.544, corrected p = 0.103; post-hoc run: False
- **latency_ms**: Shapiro-Wilk p = 3.66e-09/2.16e-11/3.49e-04 -> Friedman χ² = 155.78, p = 1.49e-34; Nemenyi run: True
  - Nemenyi: {"mobilenetv2|resnet18": 0.0, "mobilenetv2|vgg16": 0.04282462616143046, "resnet18|vgg16": 0.0}
- **cpu_latency_ms**: Shapiro-Wilk p = 7.19e-11/4.67e-08/0.006 -> Friedman χ² = 200.00, p = 3.72e-44; Nemenyi run: True
  - Nemenyi: {"mobilenetv2|resnet18": 4.612199511200288e-12, "mobilenetv2|vgg16": 0.0, "resnet18|vgg16": 4.612199511200288e-12}

### Table IV.9: Pairwise exact McNemar tests (Holm-corrected)

| Pair | Only first correct | Only second correct | p | Holm p |
|---|---|---|---|---|
| MobileNetV2 vs ResNet18 | 0 | 0 | 1.000 | 1.000 |
| MobileNetV2 vs VGG16 | 4 | 0 | 0.125 | 0.375 |
| ResNet18 vs VGG16 | 4 | 0 | 0.125 | 0.375 |

- H01: H11 (acceptable performance) -- MobileNetV2 accuracy 100.00%, Wilson CI [99.16%, 100.00%], CI includes 95%: False
- H02: H12 (more lightweight)

### Pearson correlations (descriptive, n = 3)

| x | y | r |
|---|---|---|
| params | latency_ms | 0.492 |
| params | accuracy | -0.998 |
| size_mb | latency_ms | 0.492 |
| size_mb | accuracy | -0.998 |

## Error analysis

See outputs/runs/corn-final/error_analysis/error_analysis.md for the full tables and figures (Tables IV.E1-IV.E4).

