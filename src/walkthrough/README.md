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
result with the saved one behind Chapter IV. The last screenshot lists all 35, and the script exits with an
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

`*_fig_*` files are figures and `*_console*.png` files are screenshots of the console output (also in
`console_walkthrough.txt`). A long console is split into `_part1`, `_part2` so no image is taller than a page.
`captions.md` lists every image with its size and a suggested caption.

## Putting them in the paper

Every image is drawn at its final printed size: **6.5 in wide** (an 8.5 in page with 1 in margins), 300 dpi, with
7–8 pt lettering, so text stays the same size from figure to figure.

In Google Docs: put the cursor on an empty line, **Insert → Image → Upload from computer**, and leave the size
alone. Docs fits an image to the text width automatically, which is exactly the size it was drawn at. Keep the
image *In line* (not *Wrap text*), centre the line, and type the caption as a normal paragraph under it, e.g.
"Figure IV.6: Module 1 deduplication: …". Don't drag the corners to resize.

If your text width isn't 6.5 in (in Docs: **File → Page setup**, page width minus left and right margins), run
with that width so the lettering stays 7–8 pt on paper:

```powershell
.\venv\Scripts\python.exe -m src.walkthrough.trace_pipeline --paper-width 6.0
```

`--console-theme dark` draws the console screenshots like a terminal instead (light prints better).

### Which images go in the chapter

About a dozen images in the body, one under each IV.C paragraph; the rest in an appendix ("Appendix: System
walkthrough output") with one line in IV.C pointing to it.

| IV.C paragraph | In the body |
| --- | --- |
| Sample test input | `01_M1-0_fig_raw_input_samples` |
| Deduplication | `02_M1-1_fig_duplicate_examples` |
| Binary labeling | `03_M1-2_fig_label_mapping` |
| Resize, blur, normalization (one paragraph) | `06_M1-5_fig_preprocessing_chain` |
| 80/10/10 and 5-fold split | `07_M1-6_fig_splits` |
| Training-only augmentation | `08_M2-1_fig_augmentation` |
| Fine-tuning and cross-validation | text only: refer to Figures IV.3 and IV.5 in Section D |
| Sanity gates | `12_M2-5_console` |
| Holdout test (end of Module 2) | `15_M2-8_fig_sample_predictions` (the confusion matrices are Figure IV.4) |
| Normality → ANOVA / Friedman → post-hoc | `17_M3-1_fig_decision_paths` |
| Model comparison (end of Module 3) | `21_OUT_console` |
| Proof the run matches Section D | `22_SUMMARY_console` |

Section C comes before Section D, so the new figures take numbers from IV.2 onward and Section D's figures move
up; update the references in the text.

## Suggested sentence for the paper

> The figures in this section were produced by running the system's own code on six test images (one healthy and
> one diseased leaf per crop). The training and cross-validation figures are taken from the logs of the runs that
> produced Section D, since re-training takes several hours; every other step was re-run, and its output matched
> the results reported in Section D.

## Things the panel may ask

- **Latency in M2.7 differs from Table IV.1.** It is one pass on a laptop that is doing other work; the thesis
  values average two passes (three repeats on the GPU) on an idle laptop. The CPU ranking is checked. The GPU
  ranking is only printed: at batch size 1 it moves with the GPU's clock state (Section E, scenario S16).
- **The 3-epoch run in M2.2 reaches about 90% validation accuracy.** It trains on 640 images for 3 epochs only to
  show the loop working. The full runs are in M2.3.
- **M1.1 notes duplicate images under conflicting labels.** 61 rice images appear in the source datasets both in a
  healthy folder and in a disease folder (mostly Tungro); deduplication keeps the first copy, which is labelled
  healthy. 5 of them are in the test set. This comes from the source datasets, not from the pipeline.
