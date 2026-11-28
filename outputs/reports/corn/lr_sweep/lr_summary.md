# Learning-rate sweep (corn only): choice of the learning rate

Generated 2026-11-29 07:53 by `python -m src.module2_training.select_lr`. Configuration A (Adam, constant rate, no augmentation), seed 42. Validation data only.

## Decision: **learning rate 0.0001** (lowest best validation loss for all three models)

## Best validation loss (Table IV.3)

| LR | MobileNetV2 | ResNet18 | VGG16 | Mean rank |
|---|---|---|---|---|
| 1e-06 | 0.0825 | 0.0804 | 0.0593 | 3.67 |
| 1e-05 | 0.0128 | 0.0233 | 0.0262 | 2.33 |
| 0.0001 | **0.0063** | **0.0027** | **0.0021** | 1.00 |
| 0.001 | 0.0101 | 0.0324 | 0.2796 (G2 failed) | 3.00 |

## Runs

| LR | Model | Best val loss | Best epoch | Val acc @ best | Epochs | Stopped by | Train time (min) |
|---|---|---|---|---|---|---|---|
| 1e-06 | MobileNetV2 | 0.0825 | 25 | 0.9802 | 25 | epoch_cap | 3.9 |
| 1e-06 | ResNet18 | 0.0804 | 25 | 0.9670 | 25 | epoch_cap | 2.9 |
| 1e-06 | VGG16 | 0.0593 | 14 | 0.9802 | 19 | early_stop | 22.2 |
| 1e-05 | MobileNetV2 | 0.0128 | 25 | 0.9956 | 25 | epoch_cap | 3.9 |
| 1e-05 | ResNet18 | 0.0233 | 19 | 0.9956 | 24 | early_stop | 2.7 |
| 1e-05 | VGG16 | 0.0262 | 9 | 0.9890 | 14 | early_stop | 16.0 |
| 0.0001 | MobileNetV2 | 0.0063 | 10 | 0.9978 | 15 | early_stop | 2.4 |
| 0.0001 | ResNet18 | 0.0027 | 7 | 1.0000 | 12 | early_stop | 1.4 |
| 0.0001 | VGG16 | 0.0021 | 25 | 1.0000 | 25 | epoch_cap | 29.4 |
| 0.001 | MobileNetV2 | 0.0101 | 5 | 0.9956 | 10 | early_stop | 1.8 |
| 0.001 | ResNet18 | 0.0324 | 6 | 0.9868 | 11 | early_stop | 1.2 |
| 0.001 | VGG16 | 0.2796 | 8 | 0.8789 | 13 | early_stop | 14.2 |
