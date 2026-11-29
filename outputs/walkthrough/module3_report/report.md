# Module 3 — Statistical Analysis Report

Classes: ['healthy', 'diseased'] | Device used for evaluation: cuda

## Hypothesis Verdicts

### H01 / H11 — Classification performance
- mobilenetv2 test accuracy: **1.0000** (95% Wilson CI 0.9916-1.0000; threshold: 95%)
- mobilenetv2 5-fold CV accuracy: 0.9958 +/- 0.0009
- Precision: 1.0000 | Recall: 1.0000 | F1: 1.0000 | Specificity: 1.0000
- **Verdict: H11 (acceptable performance)** (primary evidence: holdout point estimate)

### H02 / H12 — Lightweight comparison
- vs resnet18: params 2,226,434 vs 11,177,538 (lighter); size 8.73MB vs 42.72MB (lighter); GFLOPs/image 0.599 vs 3.627 (lighter)
- vs vgg16: params 2,226,434 vs 134,268,738 (lighter); size 8.73MB vs 512.21MB (lighter); GFLOPs/image 0.599 vs 30.932 (lighter)
- **Verdict: H12 (more lightweight)** (descriptive comparison; see latency_ms / cpu_latency_ms below for the tested distributions)

## Model Ranking (by test accuracy, then F1)

| Rank | Model | Accuracy | F1 | Params | Size (MB) | Latency (ms/img) | GFLOPs/img | CPU latency (ms/img) |
|---|---|---|---|---|---|---|---|---|
| 1 | mobilenetv2 | 1.0000 | 1.0000 | 2,226,434 | 8.73 | 4.859 | 0.599 | 14.078 |
| 2 | resnet18 | 1.0000 | 1.0000 | 11,177,538 | 42.72 | 2.725 | 3.627 | 27.558 |
| 3 | vgg16 | 0.9890 | 0.9890 | 134,268,738 | 512.21 | 4.990 | 30.932 | 197.542 |

Latency: median of 3 repeats (scenario S16); per-image samples are the per-image median across repeats of the two-pass mean.

CPU latency: batch size 1, 4 threads, 50 warm-up + 100 timed images, first of two passes in opposite model orders. FLOPs: one 224x224 image (a multiply-add counts as 2).

## Holdout Across Training Seeds

Same configuration retrained with different seeds (corn-final, corn-final-s43, corn-final-s44); the hypothesis verdicts above use the first run only.

| Model | Acc (corn-final) | Acc (corn-final-s43) | Acc (corn-final-s44) | Acc mean +/- std | F1 mean +/- std |
|---|---|---|---|---|---|
| mobilenetv2 | 1.0000 | 0.9956 | 0.9978 | 0.9978 +/- 0.0022 | 0.9978 +/- 0.0022 |
| resnet18 | 1.0000 | 0.9912 | 1.0000 | 0.9971 +/- 0.0051 | 0.9971 +/- 0.0051 |
| vgg16 | 0.9890 | 0.9956 | 0.9956 | 0.9934 +/- 0.0038 | 0.9934 +/- 0.0038 |

## Per-Metric Statistical Tests

### cv_accuracy
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.8810, p=0.314, normal
- resnet18: W=0.8030, p=0.08569, normal
- vgg16: W=0.7738, p=0.04874, not normal
- Overall: NOT normal -> branch = **non_parametric**

**Friedman test:** chi2=6.7778, p=0.03375, significant

**Nemenyi post-hoc (pairwise p-values):**
| Pair | p-value |
|---|---|
| mobilenetv2 vs resnet18 | 0.9863 |
| mobilenetv2 vs vgg16 | 0.06889 |
| resnet18 vs vgg16 | 0.09929 |

### cv_f1
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.8813, p=0.3153, normal
- resnet18: W=0.8036, p=0.08667, normal
- vgg16: W=0.7751, p=0.05004, normal
- Overall: normal -> branch = **parametric**

**Repeated Measures ANOVA:** F=4.2211, p=0.05604, not significant
- Greenhouse-Geisser epsilon = 0.544, corrected p = 0.1027 (not significant)

### latency_ms
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.8358, p=3.66e-09, not normal
- resnet18: W=0.7634, p=2.155e-11, not normal
- vgg16: W=0.9442, p=0.0003494, not normal
- Overall: NOT normal -> branch = **non_parametric**

**Friedman test:** chi2=155.7800, p=1.489e-34, significant

**Nemenyi post-hoc (pairwise p-values):**
| Pair | p-value |
|---|---|
| mobilenetv2 vs resnet18 | 0 |
| mobilenetv2 vs vgg16 | 0.04282 |
| resnet18 vs vgg16 | 0 |

### cpu_latency_ms
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.7820, p=7.192e-11, not normal
- resnet18: W=0.8656, p=4.672e-08, not normal
- vgg16: W=0.9627, p=0.006289, not normal
- Overall: NOT normal -> branch = **non_parametric**

**Friedman test:** chi2=200.0000, p=3.72e-44, significant

**Nemenyi post-hoc (pairwise p-values):**
| Pair | p-value |
|---|---|
| mobilenetv2 vs resnet18 | 4.612e-12 |
| mobilenetv2 vs vgg16 | 0 |
| resnet18 vs vgg16 | 4.612e-12 |

## Holdout McNemar Tests (exact, Holm-corrected)

Paired on the same 455 test images.

| Model A | Model B | Only A correct | Only B correct | p | p (Holm) | Reject H0 |
|---|---|---|---|---|---|---|
| mobilenetv2 | resnet18 | 0 | 0 | 1 | 1 | False |
| mobilenetv2 | vgg16 | 5 | 0 | 0.0625 | 0.1875 | False |
| resnet18 | vgg16 | 5 | 0 | 0.0625 | 0.1875 | False |

## Holdout Results per Source Dataset

Counts are shown because some cells are small (e.g. TARI healthy leaves); a rate on a handful of images is inconclusive, so read it with its n and Wilson interval.

| Model | Source | n (healthy / diseased) | Errors | Accuracy [95% Wilson CI] | Healthy recall | Diseased recall |
|---|---|---|---|---|---|---|
| mobilenetv2 | Acharya (Kaggle) | 426 (222 / 204) | 0 | 1.0000 [0.9911, 1.0000] | 1.0000 | 1.0000 |
| mobilenetv2 | TARI (Zenodo) | 29 (3 / 26) | 0 | 1.0000 [0.8830, 1.0000] | 1.0000 | 1.0000 |
| resnet18 | Acharya (Kaggle) | 426 (222 / 204) | 0 | 1.0000 [0.9911, 1.0000] | 1.0000 | 1.0000 |
| resnet18 | TARI (Zenodo) | 29 (3 / 26) | 0 | 1.0000 [0.8830, 1.0000] | 1.0000 | 1.0000 |
| vgg16 | Acharya (Kaggle) | 426 (222 / 204) | 4 | 0.9906 [0.9761, 0.9963] | 0.9955 | 0.9853 |
| vgg16 | TARI (Zenodo) | 29 (3 / 26) | 1 | 0.9655 [0.8282, 0.9939] | 0.6667 | 1.0000 |

## Holdout Results per Source Label (disease)

Counts are shown because some cells are small (e.g. TARI healthy leaves); a rate on a handful of images is inconclusive, so read it with its n and Wilson interval.

| Model | Source | label | n (healthy / diseased) | Errors | Accuracy [95% Wilson CI] | Healthy recall | Diseased recall |
|---|---|---|---|---|---|---|
| mobilenetv2 | Acharya (Kaggle) | Healthy | 222 (222 / 0) | 0 | 1.0000 [0.9830, 1.0000] | 1.0000 | n/a |
| mobilenetv2 | Acharya (Kaggle) | Infected | 204 (0 / 204) | 0 | 1.0000 [0.9815, 1.0000] | n/a | 1.0000 |
| mobilenetv2 | TARI (Zenodo) | Healthy | 3 (3 / 0) | 0 | 1.0000 [0.4385, 1.0000] | 1.0000 | n/a |
| mobilenetv2 | TARI (Zenodo) | ZEAMX Maize lethal necrosis | 7 (0 / 7) | 0 | 1.0000 [0.6457, 1.0000] | n/a | 1.0000 |
| mobilenetv2 | TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | 13 (0 / 13) | 0 | 1.0000 [0.7719, 1.0000] | n/a | 1.0000 |
| mobilenetv2 | TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | 6 (0 / 6) | 0 | 1.0000 [0.6097, 1.0000] | n/a | 1.0000 |
| resnet18 | Acharya (Kaggle) | Healthy | 222 (222 / 0) | 0 | 1.0000 [0.9830, 1.0000] | 1.0000 | n/a |
| resnet18 | Acharya (Kaggle) | Infected | 204 (0 / 204) | 0 | 1.0000 [0.9815, 1.0000] | n/a | 1.0000 |
| resnet18 | TARI (Zenodo) | Healthy | 3 (3 / 0) | 0 | 1.0000 [0.4385, 1.0000] | 1.0000 | n/a |
| resnet18 | TARI (Zenodo) | ZEAMX Maize lethal necrosis | 7 (0 / 7) | 0 | 1.0000 [0.6457, 1.0000] | n/a | 1.0000 |
| resnet18 | TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | 13 (0 / 13) | 0 | 1.0000 [0.7719, 1.0000] | n/a | 1.0000 |
| resnet18 | TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | 6 (0 / 6) | 0 | 1.0000 [0.6097, 1.0000] | n/a | 1.0000 |
| vgg16 | Acharya (Kaggle) | Healthy | 222 (222 / 0) | 1 | 0.9955 [0.9749, 0.9992] | 0.9955 | n/a |
| vgg16 | Acharya (Kaggle) | Infected | 204 (0 / 204) | 3 | 0.9853 [0.9577, 0.9950] | n/a | 0.9853 |
| vgg16 | TARI (Zenodo) | Healthy | 3 (3 / 0) | 1 | 0.6667 [0.2077, 0.9385] | 0.6667 | n/a |
| vgg16 | TARI (Zenodo) | ZEAMX Maize lethal necrosis | 7 (0 / 7) | 0 | 1.0000 [0.6457, 1.0000] | n/a | 1.0000 |
| vgg16 | TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | 13 (0 / 13) | 0 | 1.0000 [0.7719, 1.0000] | n/a | 1.0000 |
| vgg16 | TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | 6 (0 / 6) | 0 | 1.0000 [0.6097, 1.0000] | n/a | 1.0000 |

## Holdout Sanity Gates

- mobilenetv2 G5_both_classes: pass (healthy recall 1.0000, diseased recall 1.0000 (both >= 0.80))
- mobilenetv2 G6_same_test_set: pass (fingerprint matches the split lock; y_true matches the lock)
- resnet18 G5_both_classes: pass (healthy recall 1.0000, diseased recall 1.0000 (both >= 0.80))
- resnet18 G6_same_test_set: pass (fingerprint matches the split lock; y_true matches the lock)
- vgg16 G5_both_classes: pass (healthy recall 0.9911, diseased recall 0.9870 (both >= 0.80))
- vgg16 G6_same_test_set: pass (fingerprint matches the split lock; y_true matches the lock)

## Pearson Correlations (complexity vs. performance)

n = 3 models — with only 3 models, treat r as descriptive; p-values are not meaningful (see evaluate.py).

| x | y | r | p-value |
|---|---|---|---|
| params | latency_ms | 0.4921 | 0.6724 |
| params | accuracy | -0.9982 | 0.03864 |
| size_mb | latency_ms | 0.4924 | 0.6723 |
| size_mb | accuracy | -0.9982 | 0.03847 |
