# Module 3 — Statistical Analysis Report

Classes: ['healthy', 'diseased'] | Device used for evaluation: cuda

## Hypothesis Verdicts

### H01 / H11 — Classification performance
- mobilenetv2 test accuracy: **0.9717** (95% Wilson CI 0.9644-0.9775; threshold: 95%)
- mobilenetv2 5-fold CV accuracy: 0.9700 +/- 0.0017
- Precision: 0.9479 | Recall: 0.9674 | F1: 0.9573 | Specificity: 0.9674
- **Verdict: H11 (acceptable performance)** (primary evidence: holdout point estimate)

### H02 / H12 — Lightweight comparison
- vs resnet18: params 2,226,434 vs 11,177,538 (lighter); size 8.73MB vs 42.72MB (lighter); GFLOPs/image 0.599 vs 3.627 (lighter)
- vs vgg16: params 2,226,434 vs 134,268,738 (lighter); size 8.73MB vs 512.21MB (lighter); GFLOPs/image 0.599 vs 30.932 (lighter)
- **Verdict: H12 (more lightweight)** (descriptive comparison; see latency_ms / cpu_latency_ms below for the tested distributions)

## Model Ranking (by test accuracy, then F1)

| Rank | Model | Accuracy | F1 | Params | Size (MB) | Latency (ms/img) | GFLOPs/img | CPU latency (ms/img) |
|---|---|---|---|---|---|---|---|---|
| 1 | resnet18 | 0.9717 | 0.9573 | 11,177,538 | 42.72 | 1.430 | 3.627 | 27.651 |
| 2 | mobilenetv2 | 0.9717 | 0.9573 | 2,226,434 | 8.73 | 2.403 | 0.599 | 14.952 |
| 3 | vgg16 | 0.9664 | 0.9499 | 134,268,738 | 512.21 | 4.776 | 30.932 | 198.157 |

Latency: median of 3 repeats (scenario S16); per-image samples are the per-image median across repeats of the two-pass mean.

CPU latency: batch size 1, 4 threads, 50 warm-up + 100 timed images, first of two passes in opposite model orders. FLOPs: one 224x224 image (a multiply-add counts as 2).

## Holdout Across Training Seeds

Same configuration retrained with different seeds (final, final-s43, final-s44); the hypothesis verdicts above use the first run only.

| Model | Acc (final) | Acc (final-s43) | Acc (final-s44) | Acc mean +/- std | F1 mean +/- std |
|---|---|---|---|---|---|
| mobilenetv2 | 0.9717 | 0.9717 | 0.9652 | 0.9695 +/- 0.0037 | 0.9542 +/- 0.0053 |
| resnet18 | 0.9717 | 0.9713 | 0.9705 | 0.9711 +/- 0.0006 | 0.9566 +/- 0.0008 |
| vgg16 | 0.9664 | 0.9717 | 0.9721 | 0.9701 +/- 0.0032 | 0.9551 +/- 0.0045 |

## Per-Metric Statistical Tests

### cv_accuracy
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.8401, p=0.1651, normal
- resnet18: W=0.9579, p=0.7936, normal
- vgg16: W=0.9590, p=0.8007, normal
- Overall: normal -> branch = **parametric**

**Repeated Measures ANOVA:** F=0.2301, p=0.7996, not significant
- Greenhouse-Geisser epsilon = 0.674, corrected p = 0.7193 (not significant)

### cv_f1
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.8214, p=0.1196, normal
- resnet18: W=0.9290, p=0.5893, normal
- vgg16: W=0.9716, p=0.8854, normal
- Overall: normal -> branch = **parametric**

**Repeated Measures ANOVA:** F=0.2184, p=0.8084, not significant
- Greenhouse-Geisser epsilon = 0.678, corrected p = 0.7293 (not significant)

### latency_ms
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.7651, p=2.396e-11, not normal
- resnet18: W=0.9631, p=0.006708, not normal
- vgg16: W=0.6804, p=1.927e-13, not normal
- Overall: NOT normal -> branch = **non_parametric**

**Friedman test:** chi2=200.0000, p=3.72e-44, significant

**Nemenyi post-hoc (pairwise p-values):**
| Pair | p-value |
|---|---|
| mobilenetv2 vs resnet18 | 4.612e-12 |
| mobilenetv2 vs vgg16 | 4.612e-12 |
| resnet18 vs vgg16 | 0 |

### cpu_latency_ms
**Shapiro-Wilk (alpha=0.05):**
- mobilenetv2: W=0.9415, p=0.0002389, not normal
- resnet18: W=0.9514, p=0.001029, not normal
- vgg16: W=0.9696, p=0.02062, not normal
- Overall: NOT normal -> branch = **non_parametric**

**Friedman test:** chi2=200.0000, p=3.72e-44, significant

**Nemenyi post-hoc (pairwise p-values):**
| Pair | p-value |
|---|---|
| mobilenetv2 vs resnet18 | 4.612e-12 |
| mobilenetv2 vs vgg16 | 0 |
| resnet18 vs vgg16 | 4.612e-12 |

## Holdout McNemar Tests (exact, Holm-corrected)

Paired on the same 2471 test images.

| Model A | Model B | Only A correct | Only B correct | p | p (Holm) | Reject H0 |
|---|---|---|---|---|---|---|
| mobilenetv2 | resnet18 | 18 | 18 | 1 | 1 | False |
| mobilenetv2 | vgg16 | 29 | 16 | 0.07245 | 0.1788 | False |
| resnet18 | vgg16 | 27 | 14 | 0.05958 | 0.1788 | False |

## Holdout Results per Crop

Counts are shown because some cells are tiny (e.g. healthy coconut); treat those as inconclusive.

| Model | Crop | n (healthy / diseased) | Accuracy | Healthy recall | Diseased recall |
|---|---|---|---|---|---|
| mobilenetv2 | coconut | 1075 (10 / 1065) | 0.9991 | 1.0000 (n=10) | 0.9991 |
| mobilenetv2 | corn | 438 (191 / 247) | 0.9954 | 0.9895 (n=191) | 1.0000 |
| mobilenetv2 | rice | 958 (302 / 656) | 0.9301 | 0.9404 (n=302) | 0.9253 |
| resnet18 | coconut | 1075 (10 / 1065) | 0.9991 | 1.0000 (n=10) | 0.9991 |
| resnet18 | corn | 438 (191 / 247) | 0.9954 | 1.0000 (n=191) | 0.9919 |
| resnet18 | rice | 958 (302 / 656) | 0.9301 | 0.9371 (n=302) | 0.9268 |
| vgg16 | coconut | 1075 (10 / 1065) | 0.9981 | 1.0000 (n=10) | 0.9981 |
| vgg16 | corn | 438 (191 / 247) | 0.9932 | 0.9948 (n=191) | 0.9919 |
| vgg16 | rice | 958 (302 / 656) | 0.9186 | 0.9437 (n=302) | 0.9070 |

## Holdout Sanity Gates

- mobilenetv2 G5_both_classes: pass (healthy recall 0.9602, diseased recall 0.9746 (both >= 0.80))
- mobilenetv2 G6_same_test_set: pass (fingerprint matches; y_true matches the LR sweep)
- resnet18 G5_both_classes: pass (healthy recall 0.9622, diseased recall 0.9741 (both >= 0.80))
- resnet18 G6_same_test_set: pass (fingerprint matches; y_true matches the LR sweep)
- vgg16 G5_both_classes: pass (healthy recall 0.9642, diseased recall 0.9670 (both >= 0.80))
- vgg16 G6_same_test_set: pass (fingerprint matches; y_true matches the LR sweep)

## Pearson Correlations (complexity vs. performance)

n = 3 models — with only 3 models, treat r as descriptive; p-values are not meaningful (see evaluate.py).

| x | y | r | p-value |
|---|---|---|---|
| params | latency_ms | 0.9402 | 0.2212 |
| params | accuracy | -0.9982 | 0.03864 |
| size_mb | latency_ms | 0.9403 | 0.221 |
| size_mb | accuracy | -0.9982 | 0.03847 |
