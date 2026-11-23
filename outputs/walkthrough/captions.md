# Chapter IV.C walkthrough: images and suggested captions

Figures and console screenshots are 6.5 in wide at 300 dpi: insert them at 100% (Google Docs fits them to the text width automatically).

| File | Size (in) | Suggested caption |
| --- | --- | --- |
| `01_M1-0_fig_raw_input_samples.png` | 6.5 x 5.0 | Sample test input: raw RGB leaf images of O. sativa (rice), Z. mays (corn) and C. nucifera (coconut), one healthy and one diseased per crop, taken from the test split |
| `01_M1-0_console.png` | 6.5 x 3.4 | Console output of step M1.0, Input: raw RGB leaf images from the public datasets |
| `02_M1-1_fig_duplicate_examples.png` | 6.5 x 5.0 | Module 1 deduplication: in each column the two files are byte-identical (same SHA-256 hash), so only the first copy is kept; 135 duplicates were removed, leaving 24,703 images |
| `02_M1-1_console.png` | 6.5 x 5.6 | Console output of step M1.1, Deduplication (SHA-256 content hash) |
| `03_M1-2_fig_label_mapping.png` | 6.5 x 6.0 | Module 1 binary labeling: every source label (disease, pest or severity) and the binary class it is mapped to, with the number of images |
| `03_M1-2_console_part1.png` | 6.5 x 6.6 | Console output of step M1.2, Binary labeling: every non-healthy label -> 'diseased' (part 1 of 2) |
| `03_M1-2_console_part2.png` | 6.5 x 2.2 | Console output of step M1.2, Binary labeling: every non-healthy label -> 'diseased' (part 2 of 2) |
| `04_M1-3_fig_resize.png` | 6.5 x 4.7 | Module 1 resizing: original images (top) resized to the 224 x 224 pixel input size (bottom) |
| `04_M1-3_console.png` | 6.5 x 2.5 | Console output of step M1.3, Resize to 224x224 pixels |
| `05_M1-4_fig_gaussian_blur.png` | 6.5 x 4.3 | Module 1 Gaussian blur (r = 1.5): blurred 224 x 224 images (top) and an enlarged 64 x 64 detail before and after blurring (bottom) |
| `05_M1-4_console.png` | 6.5 x 2.7 | Console output of step M1.4, Gaussian blur (r = 1.5) |
| `06_M1-5_fig_normalization.png` | 6.5 x 4.6 | Module 1 ImageNet normalization: normalized tensors (top, rescaled for display) and the colour-channel values of sample #4 before and after, (value - mean) / std per channel |
| `06_M1-5_fig_preprocessing_chain.png` | 6.5 x 5.3 | Module 1 pre-processing of three sample images: original, resized to 224 x 224 pixels, Gaussian blur (r = 1.5) and ImageNet normalization |
| `06_M1-5_console.png` | 6.5 x 3.8 | Console output of step M1.5, ImageNet normalization |
| `07_M1-6_fig_splits.png` | 6.5 x 5.2 | End of Module 1: the 80/10/10 split per crop (top) and the held-out part of each fold of the stratified 5-fold split (bottom) |
| `07_M1-6_console.png` | 6.5 x 5.4 | Console output of step M1.6, 80/10/10 split and stratified 5-fold split |
| `08_M2-1_fig_augmentation.png` | 6.5 x 3.0 | Module 2 training-only augmentation of sample #2 (rice): the input and nine random variants (flips, rotation up to ±15°, brightness, contrast and saturation jitter) |
| `08_M2-1_console.png` | 6.5 x 3.1 | Console output of step M2.1, Training-only augmentation |
| `09_M2-2_fig_demo_run_curves.png` | 6.5 x 2.4 | Module 2 fine-tuning loop, demonstration run (MobileNetV2, configuration C, 640 training and 320 validation images, 3 epochs): loss and accuracy after every epoch |
| `09_M2-2_console.png` | 6.5 x 5.9 | Console output of step M2.2, Fine-tuning loop (live, short demonstration run) |
| `10_M2-3_fig_full_runs_seed42.png` | 6.5 x 6.2 | Module 2 full fine-tuning runs (seed 42, configuration C, from the saved training logs): loss, accuracy and learning rate per epoch; the dotted line marks the lowest-validation-loss epoch whose weights were kept |
| `10_M2-3_console.png` | 6.5 x 3.8 | Console output of step M2.3, Full fine-tuning runs, seed 42 (saved logs) |
| `11_M2-4_fig_cv_folds.png` | 6.5 x 2.6 | Module 2 5-fold cross-validation: held-out accuracy of each model in each fold (model retrained per fold; mean ± SD in the legend) |
| `11_M2-4_console.png` | 6.5 x 3.1 | Console output of step M2.4, 5-fold cross-validation, model retrained per fold (saved logs) |
| `12_M2-5_console.png` | 6.5 x 3.8 | Console output of step M2.5, Sanity gates G1-G4 (recomputed now from the training histories) |
| `13_M2-6_console.png` | 6.5 x 3.4 | Console output of step M2.6, Retraining with two extra seeds (43, 44) (saved logs) |
| `14_M2-7_console.png` | 6.5 x 3.9 | Console output of step M2.7, Model profile: parameters, file size, FLOPs, CPU/GPU latency |
| `15_M2-8_fig_confusion_matrices.png` | 6.5 x 2.5 | End of Module 2: confusion matrices of the three models on the 2,471-image holdout test set, computed in this run (counts, with each true class's share in brackets) |
| `15_M2-8_fig_sample_predictions.png` | 6.5 x 5.9 | End of Module 2: the six sample test images classified by the three fine-tuned models (predicted class and confidence) |
| `15_M2-8_console_part1.png` | 6.5 x 6.6 | Console output of step M2.8, Holdout test on the 10% test set, gates G5-G6 (part 1 of 2) |
| `15_M2-8_console_part2.png` | 6.5 x 2.5 | Console output of step M2.8, Holdout test on the 10% test set, gates G5-G6 (part 2 of 2) |
| `16_M3-0_console.png` | 6.5 x 2.5 | Console output of step M3.0, Module 3 input: Module 2's results (performance_metrics.json) |
| `17_M3-1_fig_decision_paths.png` | 6.5 x 4.5 | Module 3: the path each repeated measure takes through the Shapiro-Wilk normality test, the repeated-measures ANOVA or Friedman test, and the post-hoc tests, with the values computed in this run |
| `17_M3-1_console.png` | 6.5 x 6.0 | Console output of step M3.1, Normality test -> ANOVA or Friedman -> post-hoc |
| `18_M3-2_console.png` | 6.5 x 1.9 | Console output of step M3.2, Pearson correlation (n = 3, descriptive) |
| `19_M3-3_console.png` | 6.5 x 3.1 | Console output of step M3.3, Hypothesis decisions H01 and H02 |
| `20_M3-4_console.png` | 6.5 x 2.1 | Console output of step M3.4, Exact McNemar test on the paired holdout predictions (Holm-corrected) |
| `21_OUT_console.png` | 6.5 x 3.3 | Console output of step OUT, System output: Model Comparison report |
| `22_SUMMARY_console.png` | 6.5 x 6.3 | Console output of step SUMMARY, Checks: live results vs. the saved benchmark |
