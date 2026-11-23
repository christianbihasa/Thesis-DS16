# Chapter IV.C walkthrough

Shows the system working step by step, for **Chapter IV.C, Sample System Simulation of Test Data**.
Six test images (one healthy and one diseased leaf per crop) go through Module 1, Module 2 and Module 3. Every
step saves a figure and a screenshot of its console output, ready to paste into the paper.

```powershell
.\venv\Scripts\python.exe -m src.walkthrough.trace_pipeline
```

It takes about 1.5 minutes on the RTX 4070 laptop (on a CPU-only machine it reads the saved holdout predictions
instead of re-running them; `--holdout live` forces the re-run). It needs `datasets/` (with the cache),
`saved_models/abl-C-s42/`, `abl-C-s43/`, `final-s44/` and `outputs/runs/`. It only reads them and writes only to
`outputs/walkthrough/`, which it replaces on every run.

## It runs the real code

The script calls the functions the benchmark used (`build_manifest`, `transforms`, `preprocessing`, `trainer`,
`train_all`, `gates`, `evaluate`, `run_all`); nothing is re-implemented. Each `[CHECK]` line compares a live
result with the saved one behind Chapter IV. The last screenshot lists all 36, and the script exits with an
error if any fails.

| | What happens |
| --- | --- |
| **Run now** | Deduplication of all 24,838 images (rebuilds `manifest.csv` exactly), labeling, resize, blur, normalization, both splits, augmentation, a 3-epoch training run, gates G1–G6, parameters/size/FLOPs, latency (one pass), the full holdout test with the seed-42 checkpoints (all 2,471 predictions identical), all of Module 3 (identical `results.json`) |
| **From saved logs** | The full 25-epoch training runs (seeds 42/43/44), the 15 cross-validation folds, the thesis latency numbers. These took hours; their logs, histories and plots are shown and cross-checked against Module 3's input |

## Which file goes where in IV.C

| IV.C paragraph | Files in `outputs/walkthrough/` |
| --- | --- |
| Sample test input data | `01_M1-0_*` |
| Deduplication | `02_M1-1_*` |
| Binary labeling | `03_M1-2_*` |
| Resize 224×224 | `04_M1-3_*` |
| Gaussian blur | `05_M1-4_*` |
| ImageNet normalization | `06_M1-5_*` |
| 80/10/10 and 5-fold split (end of Module 1) | `07_M1-6_*` |
| Training-only augmentation | `08_M2-1_*` |
| Fine-tuning, validation loss, LR cuts, early stopping | `09_M2-2_*` (live short run), `10_M2-3_*` (full runs) |
| 5-fold cross-validation | `11_M2-4_*` |
| Sanity gates G1–G4 | `12_M2-5_console.png` |
| Retraining with seeds 43, 44 | `13_M2-6_console.png` |
| Profile (parameters, size, FLOPs, latency) | `14_M2-7_console.png` |
| Holdout test, Wilson CI, per crop, G5–G6 (end of Module 2) | `15_M2-8_*` |
| Module 2 results as Module 3 input | `16_M3-0_console.png` |
| Shapiro-Wilk → ANOVA / Friedman → post-hoc | `17_M3-1_*` |
| Pearson correlation | `18_M3-2_console.png` |
| Hypothesis decisions | `19_M3-3_console.png` |
| McNemar test | `20_M3-4_console.png` |
| Model comparison (final output) | `21_OUT_console.png`, `module3_report/report.md` |
| All checks | `22_SUMMARY_console.png` |

`*_fig_*` files are figures drawn in this run, `*_saved_*` files are plots copied from the benchmark run, and
`*_console*.png` files are screenshots of the console output (also in `console_walkthrough.txt`).

## Suggested sentence for the paper

> The figures in this section were produced by running the system's own code on six test images (one healthy and
> one diseased leaf per crop). The training and cross-validation figures are taken from the logs of the runs that
> produced Section D, since re-training takes several hours; every other step was re-run, and its output matched
> the results reported in Section D.

## Things the panel may ask

- **Latency in M2.7 differs from Table IV.1.** It is one pass on a laptop that is doing other work; the thesis
  values average two passes (three repeats on the GPU) on an idle laptop. The ranking is the same, and is checked.
- **The 3-epoch run in M2.2 reaches about 90% validation accuracy.** It trains on 640 images for 3 epochs only to
  show the loop working. The full runs are in M2.3.
- **M1.1 notes duplicate images under conflicting labels.** 61 rice images appear in the source datasets both in a
  healthy folder and in a disease folder (mostly Tungro); deduplication keeps the first copy, which is labelled
  healthy. 5 of them are in the test set. This comes from the source datasets, not from the pipeline.
