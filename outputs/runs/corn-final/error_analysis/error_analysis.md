# Error analysis (holdout test set, corn only)

Generated 2026-11-29 13:43 by `python -m src.module3_statistics.error_analysis`. Run `corn-final`; diseased = positive class; n = 455 test images.

## 1. Error types (Table IV.E1)

| Model | Errors | False negatives (diseased -> healthy) | False positives (healthy -> diseased) | Miss rate | False-alarm rate |
|---|---|---|---|---|---|
| MobileNetV2 | 0 | 0 of 230 | 0 of 225 | 0.00% | 0.00% |
| ResNet18 | 0 | 0 of 230 | 0 of 225 | 0.00% | 0.00% |
| VGG16 | 5 | 3 of 230 | 2 of 225 | 1.30% | 0.89% |

## 2. Overlap of errors between models

- Test images wrong in **all three** models: 0
- Wrong in exactly two models: 0
- Wrong in MobileNetV2 only: 0
- Wrong in ResNet18 only: 0
- Wrong in VGG16 only: 5
- Wrong in at least one model: 5

## 3. Stability of errors across training seeds

| Model | Errors per seed | Wrong in every seed | Wrong in any seed |
|---|---|---|---|
| MobileNetV2 | 0 / 2 / 1 | 0 | 2 |
| ResNet18 | 0 / 4 / 0 | 0 | 4 |
| VGG16 | 5 / 2 / 2 | 0 | 8 |

## 4a. Errors per source dataset (Table IV.E2)

| Model | Group | n (H / D) | Errors (FN / FP) | Error rate [95% Wilson CI] |
|---|---|---|---|---|
| MobileNetV2 | Acharya (Kaggle) | 426 (222 / 204) | 0 (0 / 0) | 0.00% [0.00%, 0.89%] |
| MobileNetV2 | TARI (Zenodo) | 29 (3 / 26) | 0 (0 / 0) | 0.00% [0.00%, 11.70%] |
| ResNet18 | Acharya (Kaggle) | 426 (222 / 204) | 0 (0 / 0) | 0.00% [0.00%, 0.89%] |
| ResNet18 | TARI (Zenodo) | 29 (3 / 26) | 0 (0 / 0) | 0.00% [0.00%, 11.70%] |
| VGG16 | Acharya (Kaggle) | 426 (222 / 204) | 4 (3 / 1) | 0.94% [0.37%, 2.39%] |
| VGG16 | TARI (Zenodo) | 29 (3 / 26) | 1 (0 / 1) | 3.45% [0.61%, 17.18%] |

## 4b. Errors per source label (disease) (Table IV.E3)

| Model | Group | n (H / D) | Errors (FN / FP) | Error rate [95% Wilson CI] |
|---|---|---|---|---|
| MobileNetV2 | Acharya (Kaggle) | Healthy | 222 (222 / 0) | 0 (0 / 0) | 0.00% [-0.00%, 1.70%] |
| MobileNetV2 | Acharya (Kaggle) | Infected | 204 (0 / 204) | 0 (0 / 0) | 0.00% [0.00%, 1.85%] |
| MobileNetV2 | TARI (Zenodo) | Healthy | 3 (3 / 0) | 0 (0 / 0) | 0.00% [0.00%, 56.15%] |
| MobileNetV2 | TARI (Zenodo) | ZEAMX Maize lethal necrosis | 7 (0 / 7) | 0 (0 / 0) | 0.00% [0.00%, 35.43%] |
| MobileNetV2 | TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | 13 (0 / 13) | 0 (0 / 0) | 0.00% [0.00%, 22.81%] |
| MobileNetV2 | TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | 6 (0 / 6) | 0 (0 / 0) | 0.00% [0.00%, 39.03%] |
| ResNet18 | Acharya (Kaggle) | Healthy | 222 (222 / 0) | 0 (0 / 0) | 0.00% [-0.00%, 1.70%] |
| ResNet18 | Acharya (Kaggle) | Infected | 204 (0 / 204) | 0 (0 / 0) | 0.00% [0.00%, 1.85%] |
| ResNet18 | TARI (Zenodo) | Healthy | 3 (3 / 0) | 0 (0 / 0) | 0.00% [0.00%, 56.15%] |
| ResNet18 | TARI (Zenodo) | ZEAMX Maize lethal necrosis | 7 (0 / 7) | 0 (0 / 0) | 0.00% [0.00%, 35.43%] |
| ResNet18 | TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | 13 (0 / 13) | 0 (0 / 0) | 0.00% [0.00%, 22.81%] |
| ResNet18 | TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | 6 (0 / 6) | 0 (0 / 0) | 0.00% [0.00%, 39.03%] |
| VGG16 | Acharya (Kaggle) | Healthy | 222 (222 / 0) | 1 (0 / 1) | 0.45% [0.08%, 2.51%] |
| VGG16 | Acharya (Kaggle) | Infected | 204 (0 / 204) | 3 (3 / 0) | 1.47% [0.50%, 4.23%] |
| VGG16 | TARI (Zenodo) | Healthy | 3 (3 / 0) | 1 (0 / 1) | 33.33% [6.15%, 79.23%] |
| VGG16 | TARI (Zenodo) | ZEAMX Maize lethal necrosis | 7 (0 / 7) | 0 (0 / 0) | 0.00% [0.00%, 35.43%] |
| VGG16 | TARI (Zenodo) | ZEAMX_MSV000_Maize streak virus (MSV) | 13 (0 / 13) | 0 (0 / 0) | 0.00% [0.00%, 22.81%] |
| VGG16 | TARI (Zenodo) | ZEAMX_SETOTU_Exserohilum turcicum | 6 (0 / 6) | 0 (0 / 0) | 0.00% [0.00%, 39.03%] |

## 5. Confidence and calibration (Table IV.E4)

| Model | ROC-AUC | PR-AUC (diseased) | ECE | Mean confidence, correct | Mean confidence, wrong | Confidently wrong (>= 0.90) | Wrong with confidence < 0.60 |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 1.0000 | 1.0000 | 0.0037 | 0.9963 | n/a | 0 | 0 |
| ResNet18 | 1.0000 | 1.0000 | 0.0011 | 0.9989 | n/a | 0 | 0 |
| VGG16 | 0.9998 | 0.9998 | 0.0079 | 0.9974 | 0.7330 | 1 | 1 |

Threshold sweep on the test set (descriptive only -- a threshold must be chosen on validation data; see section 9):

**MobileNetV2**

| Threshold | Accuracy | Diseased recall | Healthy recall | FN | FP |
|---|---|---|---|---|---|
| 0.10 | 99.34% | 100.00% | 98.67% | 0 | 3 |
| 0.20 | 99.78% | 100.00% | 99.56% | 0 | 1 |
| 0.30 | 99.78% | 100.00% | 99.56% | 0 | 1 |
| 0.40 | 99.78% | 100.00% | 99.56% | 0 | 1 |
| 0.50 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.60 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.70 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.80 | 99.78% | 99.57% | 100.00% | 1 | 0 |
| 0.90 | 99.56% | 99.13% | 100.00% | 2 | 0 |

**ResNet18**

| Threshold | Accuracy | Diseased recall | Healthy recall | FN | FP |
|---|---|---|---|---|---|
| 0.10 | 99.78% | 100.00% | 99.56% | 0 | 1 |
| 0.20 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.30 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.40 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.50 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.60 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.70 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.80 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| 0.90 | 100.00% | 100.00% | 100.00% | 0 | 0 |

**VGG16**

| Threshold | Accuracy | Diseased recall | Healthy recall | FN | FP |
|---|---|---|---|---|---|
| 0.10 | 98.90% | 100.00% | 97.78% | 0 | 5 |
| 0.20 | 99.12% | 100.00% | 98.22% | 0 | 4 |
| 0.30 | 99.12% | 99.57% | 98.67% | 1 | 3 |
| 0.40 | 99.12% | 99.13% | 99.11% | 2 | 2 |
| 0.50 | 98.90% | 98.70% | 99.11% | 3 | 2 |
| 0.60 | 98.90% | 98.70% | 99.11% | 3 | 2 |
| 0.70 | 98.90% | 98.70% | 99.11% | 3 | 2 |
| 0.80 | 98.90% | 98.70% | 99.11% | 3 | 2 |
| 0.90 | 98.68% | 97.83% | 99.56% | 5 | 1 |

## 6. Near-duplicates between training and test (dHash, <= 4 of 64 bits)

Images read from: cache (resized + blurred).

- Test images with a near-copy in the training split: **14 of 455 (3.08%)**; of these, 14 have the same label as their near-copy.

| Model | Accuracy on near-duplicate test images | Accuracy on the rest |
|---|---|---|
| MobileNetV2 | 100.00% (n=14) | 100.00% (n=441) |
| ResNet18 | 100.00% (n=14) | 100.00% (n=441) |
| VGG16 | 100.00% (n=14) | 98.87% (n=441) |

## 7. Image properties: test images misclassified by at least one model versus correct for all three

| Group | n | Brightness (0-255) | Contrast (SD) | Sharpness (Laplacian variance) |
|---|---|---|---|---|
| wrong | 5 | 115.9 | 40.2 | 9.6 |
| correct | 450 | 106.6 | 36.2 | 14.4 |

## 8. Figures

- `reliability.png`
- `confidence_histogram.png`
- `errors_vgg16.png`
- `gradcam_errors_vgg16.png`

## 9. Decision threshold chosen on validation (target diseased recall 99%)

| Model | Threshold | Test accuracy | Diseased recall | Healthy recall | FN | FP |
|---|---|---|---|---|---|---|
| MobileNetV2 (default) | 0.500 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| MobileNetV2 (validation-chosen) | 0.571 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| ResNet18 (default) | 0.500 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| ResNet18 (validation-chosen) | 0.942 | 100.00% | 100.00% | 100.00% | 0 | 0 |
| VGG16 (default) | 0.500 | 98.90% | 98.70% | 99.11% | 3 | 2 |
| VGG16 (validation-chosen) | 0.691 | 98.90% | 98.70% | 99.11% | 3 | 2 |

