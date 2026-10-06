# Plan: Final Thesis Benchmarks

**Date:** 2026-09-27 · **Builds on:** [learning_rate_comparison.md](learning_rate_comparison.md) · **Code base reviewed:** `main @ 5a74376`

This plan turns the six recommendations of the learning-rate report into concrete code changes, a run order, decision rules fixed *before* the runs, and a response for each thing that can go wrong. It is split into phases, and no phase should start until the previous phase's exit check passes.

| Phase | What | GPU time (est.) | Exit check |
|---|---|---|---|
| 0 | Team decisions + freeze the benchmark machine | none | D1–D7 answered or defaults accepted |
| 1 | Code changes | none | Unit checks in §3 pass; `git status` clean |
| 2 | Smoke tests | ~0.5 h | Every command runs end to end on 1 epoch / 2 folds |
| 3 | Ablation on the **validation set only** | ~7–8 h (+2–3 h optional) | Final configuration picked by the §5 rules |
| 4 | Final runs: holdout, 5-fold CV, latency | ~9–15 h (+4–6 h optional) | Sanity gates in §6.4 pass |
| 5 | Module 3, reporting, thesis text | none | Checklist in §9 complete |

> **Status (2026-10-06):** D1 approved by the adviser on 2026-10-03 (all four proposed changes, see
> *Learning-Rate Sweep: Findings and Proposed Changes*). Phase 1 is implemented on branch
> `feat/final-benchmark`. Differences from the text below:
> - **Image cache (new).** `build_cache.py` stores the deterministic Resize + GaussianBlur output once
>   (3.7 GB instead of ~20 GB of photos). Checked pixel-identical on 500 images, with and without
>   augmentation. Re-evaluating the sweep's lr = 1e-4 checkpoints through the new pipeline gave the
>   same prediction on all 2,471 test images for all three models.
> - **`evaluate.py` stages.** §3.5's "two passes" are explicit stages: `--holdout`, `--latency`, `--cv`
>   (with `--models` / `--fold-ids`, so folds can run in parallel on several GPUs) and `--aggregate`.
>   `--checkpoint-tag` replaces copying checkpoints into `saved_models/final/` (§6.2).
> - **Per-model run files.** `outputs/runs/<tag>/train/<model>_{history,run}.json` instead of one
>   `run_config.json`, so parallel jobs on the same tag never overwrite each other.
> - **Loader workers.** min(8, CPUs), capped at 4 on Windows (each spawned worker re-imports torch,
>   ~1.8 GB). Validation/test loaders use at most 2 when the cache is in use. Override:
>   `THESIS_NUM_WORKERS`.
> - **Decision rule automated.** `python -m src.module2_training.compare_ablation` applies §5.2 and
>   writes `outputs/reports/ablation/ablation_summary.md`. It flags a borderline result (a model within
>   25% of δ of a threshold) and names the config that needs a second seed.

---

## 1. Decisions needed before starting

Each has a default so work can go ahead if nobody objects.

| # | Decision | Default | Why it matters |
|---|---|---|---|
| D1 | Does the adviser accept adding **training augmentation** and **AdamW** (a change to the Module 1 and Module 2 methodology)? | Yes, but get it confirmed | If not, config C (§5) is dropped and the final config is A or B. The plan still works. |
| D2 | Which **one machine** runs every final training run and all latency measurements? | The RTX 4070 Laptop that ran the sweep | The sweep ran on the RTX 4070 Laptop. This repo copy is on an RTX 3070. Mixing machines makes latency meaningless and epoch times incomparable. |
| D3 | What is the **primary evidence for H01**: holdout test accuracy (what `run_all.py` uses now) or 5-fold CV mean? | Holdout point estimate, as the code does now, reported with its 95% CI and the CV mean ± std | Fixing this in advance stops us picking whichever number looks better. See scenario S10. |
| D4 | Which **post-hoc test after repeated-measures ANOVA**? | Keep Tukey HSD (it's what the thesis text names) and add paired t-tests with Holm correction as a check | `pairwise_tukeyhsd` treats groups as independent. It ignores that folds are paired across models (§3.7). |
| D5 | **Number of CV folds**: 5 or 10? | 5 | With 3 models and 5 folds, Nemenyi can only ever separate the best from the worst model (§7.2). 10 folds doubles CV time and still can't separate a consistently ordered adjacent pair. |
| D6 | **Train extra holdout seeds** (43, 44) to report test metrics as mean ± std? | Only if time allows (Should tier) | CV already gives the fold-to-fold spread that Module 3 needs. |
| D7 | Add **CPU latency** as supplementary evidence for H02? | Only if time allows (Could tier) | At batch size 1 on the GPU, MobileNetV2 isn't faster than ResNet18. The "lightweight" advantage shows up on CPU. |

## 2. Ground rules for every final run

1. **The test set stays untouched until Phase 4.** Every Phase 3 decision uses validation loss and validation accuracy from `training_history.json`. Nobody runs `evaluate.py` on an ablation checkpoint. The LR sweep already compared runs on the test set, so the thesis should state that **1e-4 was selected on validation loss**. It has the lowest best validation loss for all three models (0.0734 / 0.0768 / 0.0878). The sweep's test-set comparisons are diagnostic only.
2. **One shared configuration for all three architectures.** No per-model tuning unless scenario S1's last resort is triggered, and then it's documented as a deviation.
3. **Keep the data split identical.** Keep `random_split(..., generator=torch.Generator().manual_seed(42))` exactly as it is. The test set must stay the same 2,471 images (503 healthy / 1,968 diseased) as in the sweep. Check this with the fingerprint in §3.6.
4. **Record the seed for every run.** The training seed changes only weight init, shuffle order and augmentation draws, never the split.
5. **Record provenance for every run.** Commit hash (tree must be clean), config, seed, GPU, driver, torch version, manifest SHA-256, start/end time and per-model training seconds. This is the same information as the sweep's `settings.json`, but written automatically.
6. **Nothing overwrites anything.** Every run writes to `saved_models/<tag>/` and `outputs/runs/<tag>/`.

## 3. Phase 1 — Code changes

Line numbers refer to `main @ 5a74376`.

### 3.1 One source of truth for the training recipe (`train_all.py`)

Right now `train_all.py:123` and `evaluate.py:227` each build their own `Adam(lr=LEARNING_RATE)`. The report says CV "will pick up the new learning rate automatically". That is true for the LR, but a scheduler, AdamW or augmentation added only to `train_all.py` would silently be missing from CV. Fix: add one factory and use it in both places.

```python
# train_all.py
LEARNING_RATE = 1e-4                      # was 0.001 (train_all.py:22)
CONFIGS = {
    "A": dict(optimizer="adam",  weight_decay=0.0,  scheduler=False, augment=False),
    "B": dict(optimizer="adam",  weight_decay=0.0,  scheduler=True,  augment=False),
    "C": dict(optimizer="adamw", weight_decay=1e-2, scheduler=True,  augment=True),
}

def build_training_components(model, class_weights, cfg):
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    opt_cls = torch.optim.AdamW if cfg["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=LEARNING_RATE, weight_decay=cfg["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=1, threshold=0.0, min_lr=1e-6)
        if cfg["scheduler"] else None)
    return criterion, optimizer, scheduler
```

The values above differ from the report's suggestions in three places:

- **`patience=1`, not 2.** PyTorch cuts the LR when `num_bad_epochs > patience`. With `patience=2` and a best epoch of 4 (typical at 1e-4), the cut happens after epoch 7. The early-stopping counter is then at 3/5, which leaves only 2 epochs at 1e-5 before training stops. With `patience=1` the cut comes after epoch 6 and leaves 3 epochs. Early-stopping patience stays at 5.
- **`threshold=0.0`.** The default relative threshold (1e-4) would let the scheduler and early stopping disagree about what counts as an improvement. `ModelTrainer` uses `min_delta=0.0`, so the scheduler should match.
- **`weight_decay=1e-2`, not 1e-4.** AdamW's decoupled decay shrinks weights by `lr × wd` per step. At lr 1e-4 and wd 1e-4 that is 1e-8 per step, or about 0.006% over a whole run (618 batches × ~10 epochs), which is effectively no regularisation. 1e-2 is PyTorch's default and the usual fine-tuning value. It's still mild, so if C doesn't beat B, don't start tuning weight decay (see §5).

Configs A and B keep plain `Adam` with no weight decay. That keeps them identical to the sweep's recipe.

### 3.2 Scheduler support in `ModelTrainer` (`trainer.py`)

- Add a `scheduler=None` constructor argument.
- In `train()`, after `val_loss` is computed (`trainer.py:108`), call `if self.scheduler: self.scheduler.step(val_loss)`.
- Add `self.history["lr"].append(self.optimizer.param_groups[0]["lr"])` every epoch. This is needed to check scenario S3 (the scheduler never fired).
- Add `self.history["best_epoch"]` and `self.history["stopped_by"]` (`"early_stop"` or `"epoch_cap"`), so the sanity gates in §6.4 don't need to re-derive them.

### 3.3 Training-only augmentation (`preprocessing.py`)

Currently one `ManifestDataset` with one transform (`preprocessing.py:102`) backs all three splits. That makes train-only augmentation impossible as the code stands. Fix: use two dataset instances over the same manifest, with the split indices taken from the unchanged `random_split` call.

```python
train_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    GaussianBlur(radius=1.5),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),  # no hue: colour is a disease signal
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

full_dataset = ManifestDataset(transform=preprocessing_pipeline)          # eval transform, unchanged
train_full_dataset = ManifestDataset(transform=train_pipeline)            # same rows, augmented

_train_split, val_dataset, test_dataset = random_split(full_dataset, [...], generator=torch.Generator().manual_seed(42))  # unchanged call
train_dataset = Subset(train_full_dataset if AUGMENT else full_dataset, _train_split.indices)
```

- Choices left out on purpose: **no hue jitter** (yellowing and browning are what the model should detect) and **no `RandomResizedCrop`** (it can crop small lesions out of frame, and it would change the Module 1 resizing step the thesis describes).
- `AUGMENT` has to be set before the loaders are built, because `preprocessing.py` builds them at import time. The simplest way is an environment variable (`THESIS_AUGMENT=1`) that `train_all.py` sets from the chosen config before importing `preprocessing`, or turning the loader construction into a `build_loaders(augment)` function. The function is the cleaner option; the environment variable is the smaller diff.
- Class weights (`preprocessing.py:120-121`) don't change, because the indices don't change.

### 3.4 Seeding (`train_all.py`, `evaluate.py`)

Add `set_seed(seed)` (seeds `random`, `numpy`, `torch`, `torch.cuda`). Call it:
- in `train_all.main()` **immediately before each `build_model()`**, with the same seed for every model, so each model starts from equivalent randomness;
- in `evaluate.cross_validate()` in place of `torch.manual_seed(SEED + fold)` (`evaluate.py:213`), using `set_seed(seed + fold)`.

cuDNN is left non-deterministic (`torch.use_deterministic_algorithms` slows VGG16 noticeably). The thesis should say runs are "seeded, not bit-exact".

### 3.5 CLI, run tags and resumability

| Script | New flags |
|---|---|
| `train_all.py` | `--config {A,B,C}`, `--seed INT` (default 42), `--tag STR` (sets `saved_models/<tag>/`, `outputs/runs/<tag>/`), `--models mobilenetv2,resnet18,vgg16` (re-run one model after a crash), `--max-epochs INT` (smoke tests; scenario S2) |
| `evaluate.py` | `--tag STR` (reads checkpoints and writes outputs under the tag), `--config` (for CV), `--seed` |

Changes inside `evaluate.py`:

1. **CV data loaders get workers** (`evaluate.py:222-224`: `num_workers=8, pin_memory=True, persistent_workers=True`, the same as `preprocessing._loader_kwargs`). With `num_workers=0`, JPEG decoding, resizing and blurring run in the main process. The sweep's epochs already look data-bound (MobileNetV2 and ResNet18 both take about 105 s per epoch despite very different compute), so without this, 5-fold CV could take several times longer.
2. **CV training folds use `train_full_dataset`** (augmented when config C is chosen). The validation and held-out fold Subsets keep using `full_dataset`.
3. **Two passes instead of one mixed loop.** Right now `main()` profiles latency for model *n* right after hours of CV training for model *n−1*. On a laptop GPU that means each model is timed at a different temperature, which biases the comparison. New order: pass 1 does holdout metrics and latency for all three models back to back; pass 2 runs CV for all three.
4. **Per-fold result cache:** write `outputs/runs/<tag>/cv_folds/<model>_fold<k>.json` after each fold. On restart, skip any fold whose file exists and whose stored config/seed match. CV is the longest single job (8–14 h), and without this a crash or Windows Update reboot loses all of it (scenario S6).
5. **Per-crop breakdown on the holdout set.** Read `crop` from the manifest for each test index and report accuracy and healthy/diseased recall per crop, **with counts**. The test set has only **10 coconut-healthy images** (1,065 coconut-diseased, 191/247 corn, 302/656 rice), so coconut healthy recall must always be shown with n = 10.
6. **Wilson 95% CI for test accuracy.** At about 96% on 2,471 images, the interval is roughly ±0.8 pp. That matters for H01 (scenario S10).

### 3.6 Fingerprints and guards

- **Test-set fingerprint.** Hash `test_dataset.indices` and compare the saved `y_true` with the archived `lr_sweep/lr-0.0001/performance_metrics.json`. On a mismatch, stop (scenario S8).
- **Manifest SHA-256** goes into `run_config.json`.
- **Dirty-tree warning:** if `git status --porcelain` isn't empty, print a warning and record `"dirty": true`. Final runs must not be dirty.

### 3.7 Module 3 fixes (`src/module3_statistics/`)

- **Paired post-hoc.** In `parametric_tests.py:54`, `pairwise_tukeyhsd` treats the 5 folds per model as independent samples. Keep it (D4 default) and also report paired t-tests on the fold-matched values with Holm correction. If the two disagree, report both and treat the paired result as the correct one for the design.
- **Sphericity.** `AnovaRM` doesn't apply a correction. With 3 conditions, compute the Greenhouse–Geisser ε from the 5×3 matrix (a few lines of numpy) and report the corrected p-value next to the uncorrected one.
- **McNemar on the holdout set as a supplementary paired test.** Reuse the exact McNemar logic from `lr_sweep/compare_runs.py:75`: 3 pairwise tests on the same 2,471 predictions, Holm-corrected. This is the only high-powered paired comparison of the models. Fold-level tests at n = 5 are weak by construction (§7.2).
- **Record the branch decision.** Shapiro–Wilk at n = 5 almost never rejects normality, so expect the parametric branch for `cv_accuracy`/`cv_f1`. Say so in the report instead of presenting it as evidence of normality.

### 3.8 Ablation comparison script

Add `outputs/reports/ablation/compare_ablation.py`, modelled on `compare_runs.py`. It reads `outputs/runs/abl-*/training_history.json` **only** and produces:

- a table of best val loss, best epoch, val accuracy at the best epoch, stopped by, the epoch where the LR was cut, and the train/val loss gap at the best epoch;
- the sanity gates from §6.4;
- the decision from §5.

It must never read test-set files.

### Phase 1 exit check

- `python -m src.module1_preprocessing.preprocessing` prints the same class weights as before (`[2.4349, 0.6292]`).
- The test-index fingerprint matches the sweep.
- A test batch from `train_full_dataset` with `AUGMENT=1` differs between two draws. The same index from `full_dataset` is identical between two draws.
- `evaluate.py` and `train_all.py` build identical optimizer and scheduler objects for the same config (print `repr` of both).
- `git status` is clean, and the commit hash is noted.

## 4. Phase 2 — Smoke tests (~30 min)

Run all of these on the benchmark machine (D2):

```powershell
python -m src.module2_training.train_all --config C --seed 1 --tag smoke --max-epochs 1
python -m src.module2_training.evaluate  --config C --seed 1 --tag smoke --folds 2 --cv-epochs 1
python -m src.module3_statistics.run_all --metrics-path outputs/runs/smoke/performance_metrics.json --report-dir outputs/runs/smoke/statistical_reports
```

Check:
- the seconds per epoch for each model (feeds the budget in §8; the sweep measured ~105 s MobileNetV2/ResNet18 and ~237 s VGG16 on the RTX 4070 Laptop);
- that `cv_folds/` gets written; kill the CV run halfway and restart it to confirm finished folds are skipped;
- that `run_config.json` is complete;
- that Module 3 skips gracefully with only 2 folds (Friedman/ANOVA need at least 3 samples).

Delete `saved_models/smoke/` and `outputs/runs/smoke/` afterwards.

Pre-download the ImageNet weights on the benchmark machine (VGG16 is ~528 MB). Before any long run: set Windows **power mode to Best performance** and the laptop vendor's **performance mode**, stay on **AC power**, set **sleep to Never**, **pause Windows Update**, and pipe console output to a file (`... | Tee-Object outputs/runs/<tag>/console_train.txt`).

## 5. Phase 3 — Ablation (validation set only)

### 5.1 Runs

| Tag | Config | Seed | Purpose | Est. time |
|---|---|---|---|---|
| `abl-A-s42` | A: Adam 1e-4, constant LR, no aug | 42 | Seeded re-run of the sweep's best | ~1.5 h |
| `abl-A-s43` | A | 43 | **Seed-noise band** | ~1.5 h |
| `abl-B-s42` | B: A + ReduceLROnPlateau | 42 | Does the scheduler help? | ~1.5–2 h |
| `abl-C-s42` | C: B + train-only augmentation + AdamW(1e-2) | 42 | Does regularisation help? | ~2–3 h (augmentation delays overfitting, so more epochs) |
| *(optional)* `abl-<winner>-s43` | winner | 43 | Only if the decision is inside the noise band | ~1.5–3 h |
| *(optional)* `abl-C2-s42` | B + AdamW only (no aug) | 42 | Only if C loses and you want to know whether aug or AdamW caused it | ~1.5–2 h |

Run command: `python -m src.module2_training.train_all --config <X> --seed <s> --tag <tag>`, then `python outputs/reports/ablation/compare_ablation.py`.

### 5.2 Decision rules (fixed before the runs)

**Noise band** `δ_m` per model = |best val loss(A-s42) − best val loss(A-s43)|, with a floor of **0.005**.

Config **X** replaces the simpler config **Y** (compare B vs A, then C vs the winner) only if **all** of these hold:

1. best val loss(X) < best val loss(Y) − δ_m for **at least 2 of the 3 models**;
2. no model has best val loss(X) > best val loss(Y) + δ_m;
3. every X run passes the sanity gates (§6.4).

Otherwise **keep the simpler config**. A tie goes to the simpler recipe because it's easier to defend and describe. If the decision rests on a single model sitting right at the edge of δ, run the optional second seed and apply the rule to the 2-seed means.

Record the outcome and the table in `outputs/reports/ablation/ablation_summary.md` **before** any Phase 4 run starts.

### 5.3 Reuse

The winning config's `s42` ablation run *is* the final holdout run, because its test set was never touched. Phase 4 can skip retraining it, which saves 2–3 h. The only requirement is that the Phase 4 commit has no code changes that affect training (check with `git diff <ablation-commit> -- src/`).

## 6. Phase 4 — Final runs

### 6.1 Holdout evaluation (the first time the test set is used)

```powershell
python -m src.module2_training.evaluate --tag abl-<winner>-s42 --config <winner> --seed 42 --skip-cv
```

This produces test metrics, the per-crop table, confusion matrices, the Wilson CI and latency. It takes about 5 minutes. **Inspect it before starting CV**: if a model collapsed, you want to know now, not after 14 hours.

### 6.2 Cross-validation

```powershell
python -m src.module2_training.evaluate --tag final --config <winner> --seed 42
```

This runs 5 folds × 3 models, estimated at **8–14 h** (each fold trains on 72% of the data, a bit less than the holdout run's 80%). It resumes from `cv_folds/` if interrupted. Pass 1 of this command re-measures holdout and latency for `final` from the `abl-<winner>-s42` checkpoints, which should be copied into `saved_models/final/`.

### 6.3 Latency protocol

- Measure on the benchmark machine only, in the pass 1 of §6.2 or as its own `--skip-cv` run, with **no training running** and the GPU **idle for at least 10 minutes first**.
- Close other GPU users (browsers with hardware acceleration, games, capture tools).
- Measure **twice**, the second time in reverse model order. If any model's mean moves by more than one std between the two measurements, treat that as scenario S16.
- Always report latency together with the GPU name, driver version and power mode.
- *(D7, optional)* CPU latency: `torch.set_num_threads(4)`, same 10 warm-up + 100 timed runs.

### 6.4 Sanity gates (run automatically after every training run)

| Gate | Pass condition | Failure means |
|---|---|---|
| G1 No collapse | Validation accuracy at the best epoch isn't within ±1 pp of **81.0%** or **19.0%** (the class shares of the validation set), and best val loss isn't within 0.02 of **0.693** (ln 2) | S1 |
| G2 Learned something | best val loss < 0.20 (every working sweep run was ≤ 0.11) | S1 / investigate |
| G3 Thesis gate | reaches ≥ 95% validation accuracy at some epoch | Report it. It's a thesis outcome, not a bug. |
| G4 Not under-trained | Not (stopped by the epoch cap **and** best epoch = last epoch) | S2 |
| G5 Both classes recalled | healthy recall and diseased recall ≥ 80% on the holdout set (Phase 4 only) | S1 / S9 |
| G6 Same test set | the test-index fingerprint and `y_true` match the sweep | S8 |

### 6.5 Optional extra seeds (D6)

`train_all --config <winner> --seed 43 --tag final-s43` and the same for `--seed 44`, then `evaluate --skip-cv` on each. Report test accuracy and F1 as mean ± std over 3 seeds, next to the seed-42 confusion matrices. Estimated **4–6 h**.

## 7. Phase 5 — Statistics and reporting

### 7.1 Module 3

```powershell
python -m src.module3_statistics.run_all --metrics-path outputs/runs/final/performance_metrics.json --report-dir outputs/runs/final/statistical_reports
```

Then copy the final JSON, figures and reports into `outputs/final/` (committed; checkpoints are not committed). Mark the `BIHASA` (`bee24b0`) outputs as **superseded**, since they include the collapsed VGG16 from lr 1e-3. Don't delete them; add a one-line note in that branch or in the thesis appendix.

### 7.2 What the tests can and can't show (write this into the thesis before seeing results)

- **Friedman, k = 3, n = 5 folds.** The smallest possible p-value is ≈ 0.0067 (a perfectly consistent ranking), so significance is reachable.
- **Nemenyi, k = 3, n = 5.** Critical difference = 2.343·√(3·4/(6·5)) ≈ **1.48 mean-rank units**. Two models ranked 1st and 2nd in every fold differ by only 1.0, so **only the best-vs-worst pair can ever come out significant.** At n = 10 the critical difference is ≈ 1.05, so a consistently ordered adjacent pair *still* can't be separated. This is why the default for D5 stays at 5 folds.
- **Wilcoxon signed-rank at n = 5.** The smallest possible two-sided p is 0.0625, so it can never be significant at 0.05. That supports the thesis's choice of Nemenyi, and it also shows why McNemar (§3.7) is needed as the high-powered paired test.
- **Shapiro–Wilk at n = 5** has very little power. "Normal" here means "not detectably non-normal".
- **Pearson r across 3 models** is descriptive only. The code already says so.

## 8. Compute budget

Based on the sweep's epoch times on the RTX 4070 Laptop (update after Phase 2 if the benchmark machine differs):

| Item | Must | Should | Could |
|---|---|---|---|
| Smoke tests | 0.5 h | | |
| Ablation A×2, B, C | 7–8 h | | |
| Ablation extra seed / C2 | | 2–3 h | |
| Holdout eval + latency | 0.2 h | | |
| 5-fold CV | 8–14 h | | |
| Extra holdout seeds (D6) | | 4–6 h | |
| CPU latency (D7), near-duplicate audit (S18) | | | 0.5 h |
| **Total** | **~16–23 h** | **+6–9 h** | **+0.5 h** |

That fits in two or three overnight sessions plus a day. Suggested order: Phase 1–2 on day 1, the ablation overnight, the decision and holdout evaluation the next morning, CV overnight, then Module 3 and writing.

**If time runs out, use this fallback order.** Each tier is a complete, defensible thesis result on its own:

1. **Minimum:** config A (LR 1e-4, seeded) + the CV fixes (§3.5 items 1, 3, 4) + full 5-fold CV + Module 3. Skip the ablation and state that the configuration comes straight from the LR sweep. About 10–15 h.
2. \+ Scheduler ablation (B vs A).
3. \+ Augmentation/AdamW ablation (C).
4. \+ Extra seeds, CPU latency, near-duplicate audit.

## 9. Scenarios and responses

| # | Scenario | How you'll notice | Response |
|---|---|---|---|
| S1 | **VGG16 (or any model) collapses** as at 1e-3 | G1/G2 fail: val loss stuck at ~0.69, val accuracy flipping between 19% and 81% | (1) Re-run that model once with the next seed (`--models vgg16 --seed 43`). (2) If it collapses again under C but not under A/B, the new component is the cause: drop it **for all models**. (3) If it collapses even under A, add gradient-norm clipping (`max_norm=1.0`) for all models and re-run everything in that config. (4) Last resort: VGG16-specific LR (3e-5), documented as a deviation from the one-LR rule. |
| S2 | **A model hits the 25-epoch cap** with val loss still at its minimum (likely with augmentation) | G4 fails | Raise `EPOCHS` to 35 **for all models** before Phase 4. Expect about +40% time for the affected runs. Also apply it to CV (`--cv-epochs 35`). |
| S3 | **The scheduler never fires** before early stopping | The `lr` column never changes in the history | B is then identical to A. Choose A (simpler) and say so. Don't tune the scheduler further. |
| S4 | **Augmentation/AdamW makes val loss worse** | The §5.2 rule rejects C | Keep B (or A). Run optional C2 only if the thesis needs to explain which part hurt. Don't test other augmentation strengths; that would be tuning without end. |
| S5 | **Differences are inside the noise band** | §5.2 is borderline | Run the optional second seed. If still tied, choose the simpler config. |
| S6 | **Crash, power loss or reboot mid-run** | The console log stops | Training: re-run only the missing model with `--models`. CV: re-run the same command; finished folds are skipped. Check that `run_config.json` shows the same commit afterwards. |
| S7 | **CUDA out of memory on the 8 GB card** (VGG16) | RuntimeError | It fit on the 8 GB RTX 4070 Laptop, so close other GPU processes first (`nvidia-smi`). If it still fails, use batch 16 with 2-step gradient accumulation (effective batch 32). Note that BatchNorm statistics then use 16-image batches for MobileNetV2/ResNet18. Document this and apply it to **all** models. |
| S8 | **Test set differs** (another machine, a re-built manifest or missing images) | G6 fails | Stop. Compare the manifest SHA-256 and image count (24,703). Copy the dataset from the sweep machine instead of re-downloading. Never report numbers from a different test set alongside the sweep's. |
| S9 | **MobileNetV2 < 95% on holdout** (H01 not rejected) | The `run_all` verdict | Report it as the result. **Don't re-tune on the test set.** Use the per-class and per-crop tables to explain where the errors are. In the sweep, MobileNetV2 was only 0.7–1.2 pp above 95%, so this is plausible. |
| S10 | **Holdout ≥ 95% but CV mean < 95%, or the Wilson CI includes 95%** | Compare the numbers | Apply the D3 rule as agreed. In the discussion, state the CI and the CV mean explicitly, e.g. "95.7% [94.9, 96.4]". Don't switch the primary metric after seeing the results. |
| S11 | **The ranking changes from the old 1e-3 results** (e.g. VGG16 now the most accurate, as in the sweep at 97.1%) | Ranking table | Expected. Rewrite the results narrative: the old ranking was an artefact of the collapse. The thesis argument becomes accuracy vs cost. MobileNetV2 has ~60× fewer parameters than VGG16 and ~5× fewer than ResNet18. Is the accuracy gap significant (McNemar, CV tests)? |
| S12 | **Shapiro rejects normality** for one model's CV values | Module 3 output | The code already switches to Friedman + Nemenyi. Report the branch taken; nothing to change. |
| S13 | **The omnibus test on CV accuracy isn't significant** | Module 3 output | That's a valid result: "no detectable accuracy difference across 5 folds". It supports the lightweight argument. Report the McNemar results on holdout next to it, and don't overstate either one. |
| S14 | **The omnibus test is significant but no post-hoc pair is** | Module 3 output | Expected at n = 5 (§7.2). Report it as "models differ overall, pairwise differences unresolved at n = 5", with McNemar as the pairwise evidence. |
| S15 | **MobileNetV2 isn't faster than ResNet18 on GPU** | Latency table (already true in the sweep) | H02 is judged on parameters and file size, so its verdict is unaffected. Explain that at batch size 1, GPU time is dominated by kernel-launch overhead, and depthwise convolutions don't get faster on GPU in proportion to their lower FLOPs. Add CPU latency (D7) if the thesis claims deployment speed. |
| S16 | **Latency is unstable** (std > 50% of the mean, or the two measurement orders disagree) | §6.3 | Re-measure after a 10-minute idle period, with nothing else running. Report the median of 3 repeats per model. If the laptop throttles, record GPU clocks (`nvidia-smi -q -d CLOCK`) during the run. |
| S17 | **Coconut healthy recall looks extreme** (0% or 100%) | Per-crop table | It's based on n = 10. Report it with the count and treat it as inconclusive. A model could get most of coconut right just by predicting "diseased" (99% of coconut images are diseased), so any claim about disease detection on coconut rests on only 10 healthy test images. Mention this under limitations. |
| S18 | *(optional audit)* **Near-duplicate images across splits** (the manifest removes only byte-identical copies) | Perceptual hash (`imagehash.phash`, Hamming distance ≤ 4) between the train and test splits, ~5 min on CPU | If found, report the number and recompute test metrics on the test subset **without** them (a mask over `y_true`/`y_pred`, no retraining needed). If more than 2% of the test set is affected, list it as a limitation. Changing the split now would invalidate every comparison. |
| S19 | **No internet on the benchmark machine** | The weight download fails | Pre-cache weights in Phase 2 (§4). |
| S20 | **The adviser rejects augmentation** after Phase 3 has run | D1 | Choose between A and B only. The C results can go in an appendix as exploratory. |

## 10. Final checklist before any number goes into the thesis

- [ ] The final config was chosen by §5.2 on validation data only, and `ablation_summary.md` was committed before Phase 4.
- [ ] Every run's `run_config.json` shows the same commit, a clean tree, the same machine and the same manifest hash.
- [ ] G1–G6 pass for all three models.
- [ ] The test-set fingerprint matches the sweep (2,471 images, 503 / 1,968).
- [ ] Latency was measured twice in opposite model orders, and the two measurements agree within 1 std.
- [ ] CV has all 5 folds × 3 models present in `performance_metrics.json` → `arrays.cv_accuracy`/`cv_f1`.
- [ ] The Module 3 report includes Tukey + paired-t/Holm, the Greenhouse–Geisser-corrected p, and holdout McNemar/Holm.
- [ ] Per-crop tables show counts, with coconut healthy flagged as n = 10.
- [ ] The H01 verdict follows the D3 rule, with the Wilson CI and CV mean ± std reported.
- [ ] The `BIHASA` outputs are marked superseded, and final outputs are archived in `outputs/final/` and committed (no checkpoints).

## 11. Thesis text changes

- **Methodology, Module 1:** add the training-only augmentation (if config C wins) and say it isn't applied to validation or test.
- **Methodology, Module 2:** optimizer (Adam or AdamW + weight decay), LR 1e-4, scheduler settings (if B or C wins), early stopping 5 on val loss, max epochs, training seeds, "seeded, not bit-exact".
- **LR selection:** a short section or appendix summarising the sweep. The choice rests on **validation loss** (lowest for all three models at 1e-4), with 1e-3 shown as causing the VGG16 collapse and 1e-6 as under-training.
- **Statistical methods:** McNemar as the supplementary paired holdout test, the post-hoc choice from D4, the power limits from §7.2, and the per-crop reporting.
- **Limitations:** single dataset split for the holdout, n = 5 folds, coconut healthy n = 10, source-dataset confounding (healthy and diseased images often come from different source sub-datasets, so the model could partly learn source style), exact-only deduplication (plus the S18 result if run), latency tied to one GPU.
