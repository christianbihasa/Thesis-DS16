# Ablation summary: choice of the final training configuration

Generated 2026-10-08 19:59 by `python -m src.module2_training.compare_ablation`. Uses validation data only (training histories); the test set was not read.

## Decision: **config C**

## Runs

| Config | Seed | Model | Best val loss | Best epoch | Val acc @ best | Epochs | Stopped by | LR cut @ epoch | Val - train loss @ best | Failed gates |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 42 | mobilenetv2 | 0.0772 | 9 | 0.9785 | 14 | early_stop | - | 0.0452 | none |
| A | 42 | resnet18 | 0.0795 | 5 | 0.9640 | 10 | early_stop | - | 0.0203 | none |
| A | 42 | vgg16 | 0.0893 | 3 | 0.9656 | 8 | early_stop | - | -0.0165 | none |
| A | 43 | mobilenetv2 | 0.0769 | 9 | 0.9781 | 14 | early_stop | - | 0.0427 | none |
| A | 43 | resnet18 | 0.0756 | 10 | 0.9781 | 15 | early_stop | - | 0.0357 | none |
| A | 43 | vgg16 | 0.1109 | 6 | 0.9688 | 11 | early_stop | - | 0.0424 | none |
| B | 42 | mobilenetv2 | 0.0776 | 3 | 0.9729 | 8 | early_stop | 6 | 0.0067 | none |
| B | 42 | resnet18 | 0.0704 | 5 | 0.9773 | 10 | early_stop | 4 | 0.0347 | none |
| B | 42 | vgg16 | 0.0893 | 3 | 0.9656 | 8 | early_stop | 6 | -0.0165 | none |
| C | 42 | mobilenetv2 | 0.0607 | 24 | 0.9761 | 25 | epoch_cap | 12 | 0.0151 | none |
| C | 42 | resnet18 | 0.0602 | 17 | 0.9773 | 22 | early_stop | 8 | 0.0109 | none |
| C | 42 | vgg16 | 0.0709 | 22 | 0.9729 | 25 | epoch_cap | 8 | 0.0173 | none |
| C | 43 | mobilenetv2 | 0.0628 | 16 | 0.9753 | 21 | early_stop | 14 | 0.0186 | none |
| C | 43 | resnet18 | 0.0584 | 15 | 0.9769 | 20 | early_stop | 9 | 0.0057 | none |
| C | 43 | vgg16 | 0.0747 | 10 | 0.9753 | 15 | early_stop | 7 | 0.0141 | none |

## Noise band (from A seeds [42, 43] (floor 0.005))

| Model | delta |
|---|---|
| mobilenetv2 | 0.0050 |
| resnet18 | 0.0050 |
| vgg16 | 0.0216 |

## B vs A: keep A

Seeds: B [42], A [42]

| Model | Challenger | Incumbent | Difference | delta | Outcome |
|---|---|---|---|---|---|
| mobilenetv2 | 0.0776 | 0.0772 | +0.0005 | 0.0050 | tie |
| resnet18 | 0.0704 | 0.0795 | -0.0091 | 0.0050 | better |
| vgg16 | 0.0893 | 0.0893 | +0.0000 | 0.0216 | tie |

- rule1 better in 2 of 3: NO
- rule2 no model worse: yes
- rule3 gates pass: yes

## C vs A: **C wins**

Seeds: C [42, 43], A [42, 43]

| Model | Challenger | Incumbent | Difference | delta | Outcome |
|---|---|---|---|---|---|
| mobilenetv2 | 0.0618 | 0.0770 | -0.0153 | 0.0050 | better |
| resnet18 | 0.0593 | 0.0776 | -0.0183 | 0.0050 | better |
| vgg16 | 0.0728 | 0.1001 | -0.0273 | 0.0216 | better |

- rule1 better in 2 of 3: yes
- rule2 no model worse: yes
- rule3 gates pass: yes
