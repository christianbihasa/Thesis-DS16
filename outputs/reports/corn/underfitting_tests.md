# Underfitting tests: MobileNetV2, ResNet18, VGG16 (corn-only revision)

**Result: all three models pass every test. None of them underfits.**

Run on 2026-11-30 with `python -m src.module2_training.underfit_check --live` on the training laptop's GPU.
Script: `src/module2_training/underfit_check.py`. Full generated tables:
`outputs/runs/corn-final/underfit_check.md` and `underfit_check.json`.

## What underfitting means here

A model underfits when it cannot fit even its own training data: training accuracy stays low,
training loss barely falls, or training is cut off while the model is still improving. Each test
below looks for one of these signs. Thresholds are fixed in the script before it runs.

| Test | What it checks | Pass if | Data used |
|---|---|---|---|
| U1 | Fits the training data | training accuracy at the kept epoch ≥ 98% | saved training histories |
| U2 | Training loss actually fell | training loss at the kept epoch ≤ 0.25 × epoch-1 training loss | saved training histories |
| U3 | Not cut off while still learning | run ended by early stopping (patience 5), not at the epoch cap | saved training histories |
| U4 | The saved model fits the training data | kept checkpoint, re-scored in eval mode on all 3,636 training images, ≥ 98% accuracy | checkpoints, GPU |
| U5 | The model and recipe can learn at all | from ImageNet weights with the final recipe (Adam, LR 1e-4, weighted cross-entropy), one fixed batch of 32 training images (16 healthy, 16 diseased) reaches 100% within 50 steps | GPU |

U1–U3 cover 24 runs: the three seeds of the final recipe (42, 43, 44) for each model, plus the
15 cross-validation folds (5 per model). U4 covers the 9 seed checkpoints. U5 runs once per model.

U3 is the same condition as sanity gate G4. U1 and U4 differ in how training accuracy is measured:
U1 uses the running accuracy logged during the epoch (dropout on, weights still changing), U4
re-scores the final weights in eval mode.

## Results

| Test | MobileNetV2 | ResNet18 | VGG16 |
|---|---|---|---|
| U1 training acc ≥ 98% | 8/8 | 8/8 | 8/8 |
| U2 training loss fell ≥ 75% | 8/8 | 8/8 | 8/8 |
| U3 stopped by early stopping | 8/8 | 8/8 | 8/8 |
| U4 checkpoints, training acc (seeds 42 / 43 / 44) | 100% / 99.97% / 100% | 100% / 99.97% / 100% | 99.92% / 100% / 99.95% |
| U5 steps to fit 32 images | 12 | 6 | 3 |

### U1–U3: final runs (lowest values per model)

| Model | Lowest training acc (U1) | Largest loss ratio (U2) | Kept epoch / epochs run (range) |
|---|---|---|---|
| MobileNetV2 | 99.54% (CV fold 2) | 0.083 (seed 43) | 3–15 of 8–20, cap 25 |
| ResNet18 | 99.36% (CV fold 5) | 0.149 (CV fold 5) | 2–18 of 7–23, cap 25 |
| VGG16 | 98.81% (CV fold 2) | 0.193 (CV fold 4) | 3–18 of 8–23, cap 25 (35 for seed 42, scenario S2) |

### U4: kept checkpoints re-scored on the whole training split (3,636 images)

| Model | Seed | Training acc | Wrong | Validation acc |
|---|---|---|---|---|
| MobileNetV2 | 42 | 100.00% | 0 | 99.34% |
| MobileNetV2 | 43 | 99.97% | 1 | 100.00% |
| MobileNetV2 | 44 | 100.00% | 0 | 99.78% |
| ResNet18 | 42 | 100.00% | 0 | 100.00% |
| ResNet18 | 43 | 99.97% | 1 | 99.78% |
| ResNet18 | 44 | 100.00% | 0 | 100.00% |
| VGG16 | 42 | 99.92% | 3 | 99.12% |
| VGG16 | 43 | 100.00% | 0 | 99.78% |
| VGG16 | 44 | 99.94% | 2 | 99.78% |

Training and validation accuracy are both high and close together (largest gap 0.8 points), which
is the opposite of the underfitting pattern (both low).

### U5: fitting one fixed batch of 32 images

| Model | Accuracy before training | Loss before | Steps to 100% | Loss at end |
|---|---|---|---|---|
| MobileNetV2 | 53% | 0.691 | 12 | 0.0405 |
| ResNet18 | 50% | 0.903 | 6 | 0.0129 |
| VGG16 | 50% | 0.712 | 3 | 0.0002 |

Before training each model is at chance (about 50%), so the test starts from a model that knows
nothing about the two classes; all three then fit the batch within 12 steps.

## Control: can these tests fail?

The same U1–U3 checks were run on the learning-rate sweep's rejected rates. They are not part of
the result; they show that the tests catch real underfitting.

| Model | Learning rate | Training acc | Loss ratio | Epochs (kept) | U1 | U2 | U3 |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | 1e-3 | 97.99% | 0.332 | 10 (5) | FAIL | FAIL | pass |
| ResNet18 | 1e-3 | 98.60% | 0.134 | 11 (6) | pass | pass | pass |
| VGG16 | 1e-3 | 89.19% | 0.374 | 13 (8) | FAIL | FAIL | pass |
| MobileNetV2 | 1e-6 | 98.18% | 0.110 | 25 (25) | pass | pass | FAIL |
| ResNet18 | 1e-6 | 99.04% | 0.071 | 25 (25) | pass | pass | FAIL |
| VGG16 | 1e-6 | 99.09% | 0.045 | 19 (14) | pass | pass | pass |

At 1e-3 VGG16 stays at 89% training accuracy (too large a step to settle); at 1e-6 MobileNetV2 and
ResNet18 are still improving when the 25-epoch cap ends training (too small a step). The chosen
rate, 1e-4, shows neither problem.

## How to re-run

```
python -m src.module2_training.underfit_check            # U1-U3 only, seconds, no GPU
python -m src.module2_training.underfit_check --live     # adds U4-U5, about 30 minutes on the GPU
```

The script exits with code 0 when every test passes and 1 otherwise.
