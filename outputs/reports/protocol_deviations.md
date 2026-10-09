# Protocol deviations: final benchmark

Departures from [final_benchmark_plan.md](final_benchmark_plan.md) during the final runs, with the
reason and the date each was decided. Each was decided before the affected results were known.

## DEV-1: Gate G4 failures under config C do not trigger scenario S2 (epoch cap stays at 25)

**Decided:** 2026-10-08, ~21:30, by the thesis group, during step 3 (5-fold CV, `outputs/runs/final/`).
Decided after CV fold 1 of MobileNetV2 and before any other CV fold had finished.

**What the plan says.** G4 fails when a run is stopped by the epoch cap *and* its best validation loss
is on the last epoch. The pre-agreed response (S2) is to raise the cap from 25 to 35 for all models
before Phase 4 and to apply it to CV.

**What happened.** MobileNetV2, CV fold 1 (config C, seed 43) ran all 25 epochs, with its best
validation loss (0.0741) on epoch 25. `ReduceLROnPlateau` had already lowered the learning rate to its
floor of 1e-6 at epoch 9, and it stayed there for the remaining 16 epochs. Validation loss over that
period:

| Epoch | 5 | 9 | 13 | 16 | 21 | 25 |
|---|---|---|---|---|---|---|
| Val loss | 0.0799 | 0.0772 | 0.0752 | 0.0744 | 0.0743 | 0.0741 |
| LR | 1e-5 | 1e-6 | 1e-6 | 1e-6 | 1e-6 | 1e-6 |

Over the last 10 epochs the best validation loss improved from 0.0752 (epochs 13–14) to 0.0741, i.e.
by 0.0011 (about 1.5%), all of it at the 1e-6 learning-rate floor. Slow drift at the floor, not
learning at a useful rate.

*Correction (2026-10-08, ~21:50):* the figure first given when this decision was made was 0.0003; that
covered epochs 16–25 (9 epochs) only. The correct 10-epoch figure is 0.0011. Re-confirmed with the
corrected figure on 2026-10-08, ~22:25, when MobileNetV2 fold 4 (gain 0.0022) was also known.

**Decision.** Keep the 25-epoch cap for every run (holdout and CV). Do not apply S2. For every G4
failure under config C, report the epoch at which the learning rate reached its 1e-6 floor and how much
the best validation loss improved over the last 10 epochs. DEV-1 covers a G4 failure only if the
learning rate was at its floor for at least those last 10 epochs; any other G4 failure goes back to the
group.

**Why.** S2 guards against a model stopped while still learning at a useful learning rate. Here the
learning rate had been at its floor for most of the run, so ten more epochs would improve validation
loss by about 0.001 (fold 1's trend at the floor) and would not change any conclusion. Applying S2 now
would mean retraining
the holdout models, re-evaluating them on the test set a second time, and re-running CV, about
8–10 extra hours, for no expected change in results.

**Already affected (before this decision):** the ablation runs `abl-C-s42` MobileNetV2 (best epoch 24
of 25) and VGG16 (best epoch 22 of 25) also reached the cap but **passed** G4. They are unaffected.

**Methods text.** State the cap (25), that some config-C runs reached it with the learning rate at
its 1e-6 floor, the number of such runs, and the largest improvement in best validation loss over their
last 10 epochs.

## DEV-2: VGG16 CV fold 5 fails G4 outside DEV-1; sensitivity re-run with a 35-epoch cap

**Decided:** 2026-10-09, ~04:30, by Claude under the group's standing instruction to take the
recommended option at decision points (given 2026-10-08, ~22:25). Decided after the full CV had
finished and before any sensitivity result existed.

**What happened.** VGG16, CV fold 5 (config C, seed 47) ran all 25 epochs with its best validation loss
(0.0689) on epoch 25. Unlike the DEV-1 cases, it kept improving at the full learning rate until epoch
12, so the scheduler cut to 1e-5 only at epoch 15 and reached the 1e-6 floor at epoch 19. Only 7
epochs ran at the floor. Best validation loss fell by 0.0079 over the last 10 epochs, and by 0.0026
over the 7 epochs at the floor. Held-out accuracy was 97.02% (the other VGG16 folds: 96.68–97.35%).
DEV-1's condition (learning rate at the floor for the whole last 10 epochs) does not hold.

**Decision.**
1. *Primary analysis unchanged:* all runs keep the pre-specified 25-epoch cap; fold 5's G4 failure is
   reported as a failure not covered by DEV-1.
2. *Sensitivity analysis:* re-run VGG16 fold 5 alone with `--cv-epochs 35` under the separate tag
   `cv35-sens` (same seed, same split; does not use the test set and does not replace any result).
3. *Escalation rule, fixed before the sensitivity result is known:* if fold 5's held-out accuracy with
   the 35-epoch cap differs from the 25-epoch result by less than the standard deviation of VGG16's
   five CV fold accuracies under the primary run, the cap is judged immaterial and this goes in the
   limitations. Otherwise, applying S2 in full (cap 35 for every run) goes back to the group.

**Why.** Applying S2 in full costs 8–10 hours and a second use of the test set. Not reporting the
failure would hide a fold that was still learning when stopped. The sensitivity run measures directly
what the cap cost, at about 1.5–2 hours.

**Outcome (2026-10-09, 08:09).** With a 35-epoch cap (`outputs/runs/cv35-sens/`, clean at 321d4ce), the
fold reproduced the 25-epoch run exactly up to epoch 25 (best validation loss 0.0689), then improved
once more (0.0687 at epoch 26) and stopped early at epoch 31, passing G4.

| | Cap 25 (primary) | Cap 35 (sensitivity) |
|---|---|---|
| Epochs run / best epoch | 25 / 25 (epoch cap) | 31 / 26 (early stop) |
| Best validation loss | 0.0689 | 0.0687 |
| Held-out accuracy | 0.9702 | 0.9706 |
| Held-out F1 | 0.9558 | 0.9564 |

The accuracy difference is +0.0004 (0.04 percentage points), below the pre-set threshold of 0.0025
(SD of VGG16's five CV fold accuracies). **The cap is judged immaterial.** The primary results stand;
report this fold's G4 failure and the sensitivity result in the limitations. S2 is not applied.

## DEV-3: "Processing power" in H02 operationalized as FLOPs; CPU latency added

**Decided:** 2026-10-09, ~10:00, by the thesis group, after the holdout, CV and GPU-latency results were known.

**What the plan says.** H02 compares "processing power required and file size". The plan judged it on
parameter count and checkpoint size (descriptive), with batch-size-1 GPU latency tested as supporting
evidence. CPU latency was optional (D7, "Could" tier); FLOPs were not measured.

**What happened.** At batch size 1 on the GPU, MobileNetV2 (2.40 ms) is slower than ResNet18 (1.43 ms)
(scenario S15). GPU latency at batch size 1 mostly reflects per-layer overhead, not the computation a
phone has to do, so it is a poor stand-in for "processing power required".

**Decision.**
1. *Processing power* = floating-point operations per 224×224 image (FLOPs; MACs = FLOPs / 2), counted
   with `torch.utils.flop_counter`. H12 now requires MobileNetV2 to be lighter on **all three**
   measures (parameters, file size, FLOPs) against both ResNet18 and VGG16.
2. *CPU latency* (D7): batch size 1, 4 threads, 50 warm-up + 100 timed images, two passes in opposite
   model orders, abl-C-s42 checkpoints; tested with the same Shapiro–Wilk -> ANOVA/Friedman pipeline as
   GPU latency. Supporting evidence, like GPU latency; not part of the H02 criterion. If the passes
   disagree by more than 1 SD, S16 applies (3 repeats after a 10-minute idle, median reported).

**Why it is not a loosening.** Adding FLOPs makes H12 harder to reach, not easier: every criterion must
hold. FLOPs are a fixed property of each architecture (torchvision publishes 0.30 / 1.81 / 15.47 GMACs
for MobileNetV2 / ResNet18 / VGG16), so they could not have been tuned toward a result. GPU latency
stays in the report, unchanged, with the S15 explanation.
