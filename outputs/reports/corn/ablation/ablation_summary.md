# Ablation summary: choice of the final training configuration

Generated 2026-11-29 07:53 by `python -m src.module2_training.compare_ablation`. Uses validation data only (training histories); the test set was not read.

## Decision: **config A**

## Runs

| Config | Seed | Model | Best val loss | Best epoch | Val acc @ best | Epochs | Stopped by | LR cut @ epoch | Val - train loss @ best | Failed gates |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 42 | mobilenetv2 | 0.0110 | 7 | 0.9934 | 12 | early_stop | - | 0.0066 | none |
| A | 42 | resnet18 | 0.0016 | 15 | 1.0000 | 20 | early_stop | - | 0.0015 | none |
| A | 42 | vgg16 | 0.0021 | 25 | 1.0000 | 25 | epoch_cap | - | 0.0021 | G4_not_undertrained |
| A | 43 | mobilenetv2 | 0.0057 | 4 | 1.0000 | 9 | early_stop | - | -0.0044 | none |
| A | 43 | resnet18 | 0.0049 | 6 | 0.9978 | 11 | early_stop | - | -0.0013 | none |
| A | 43 | vgg16 | 0.0118 | 7 | 0.9978 | 12 | early_stop | - | 0.0036 | none |
| B | 42 | mobilenetv2 | 0.0112 | 14 | 0.9956 | 19 | early_stop | 6 | 0.0100 | none |
| B | 42 | resnet18 | 0.0087 | 11 | 0.9978 | 16 | early_stop | 5 | 0.0065 | none |
| B | 42 | vgg16 | 0.0195 | 4 | 0.9956 | 9 | early_stop | 7 | -0.0083 | none |
| C | 42 | mobilenetv2 | 0.0025 | 24 | 1.0000 | 25 | epoch_cap | 10 | -0.0029 | none |
| C | 42 | resnet18 | 0.0026 | 22 | 1.0000 | 25 | epoch_cap | 5 | -0.0085 | none |
| C | 42 | vgg16 | 0.0012 | 15 | 1.0000 | 20 | early_stop | 5 | -0.0025 | none |
| C | 43 | mobilenetv2 | 0.0025 | 23 | 1.0000 | 25 | epoch_cap | 11 | -0.0064 | none |
| C | 43 | resnet18 | 0.0099 | 15 | 0.9978 | 20 | early_stop | 6 | -0.0004 | none |
| C | 43 | vgg16 | 0.0069 | 10 | 0.9978 | 15 | early_stop | 6 | -0.0011 | none |

## Noise band (from A seeds [42, 43] (floor 0.005))

| Model | delta |
|---|---|
| mobilenetv2 | 0.0054 |
| resnet18 | 0.0050 |
| vgg16 | 0.0097 |

## B vs A: keep A

Seeds: B [42], A [42]

| Model | Challenger | Incumbent | Difference | delta | Outcome |
|---|---|---|---|---|---|
| mobilenetv2 | 0.0112 | 0.0110 | +0.0002 | 0.0054 | tie |
| resnet18 | 0.0087 | 0.0016 | +0.0071 | 0.0050 | worse |
| vgg16 | 0.0195 | 0.0021 | +0.0174 | 0.0097 | worse |

- rule1 better in 2 of 3: NO
- rule2 no model worse: NO
- rule3 gates pass: yes

## C vs A: keep A

Seeds: C [42, 43], A [42, 43]

| Model | Challenger | Incumbent | Difference | delta | Outcome |
|---|---|---|---|---|---|
| mobilenetv2 | 0.0025 | 0.0083 | -0.0058 | 0.0054 | better (borderline) |
| resnet18 | 0.0063 | 0.0033 | +0.0030 | 0.0050 | tie |
| vgg16 | 0.0041 | 0.0069 | -0.0029 | 0.0097 | tie |

- rule1 better in 2 of 3: NO
- rule2 no model worse: yes
- rule3 gates pass: yes
