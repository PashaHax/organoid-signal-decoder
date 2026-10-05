# KCL experiment log

Developmental age (days 6/15/22/29 after dissociation) on KCL, predicted for wells from a batch
never seen in training. **Development** = leave-one-batch-out over batches 1 and 2 (576 wells).
**Final test** = train on batches 1-2, test once on reserved batch 3; only run for the final report.
Measures were fixed on 2026-10-01 before any network results: exact-day balanced accuracy (headline,
chance 0.25), within one time point, younger (6, 15) vs older (22, 29) balanced accuracy (chance 0.50),
ordering of same-well recordings from different days (chance 0.50), mean error in days.
Each row is the mean +/- SD over seeds. Regenerate with `python scripts/summarize_kcl_results.py`.

<!-- results:begin -->
_Updated 2026-10-04 at commit 3682ba5, task: age._

## Development (batches 1-2, leave-one-batch-out)

| method | seeds | exact day | within 1 | younger/older | ordering | error (days) |
|---|---|---|---|---|---|---|
| ensemble 0.5/0.5: whole-well encoder, frozen pretrained (enc_multi_exclfold) + baseline logreg (ours) | 3 | 0.429 +/- 0.010 | 0.771 +/- 0.001 | 0.685 +/- 0.011 | 0.770 +/- 0.004 | 6.1 +/- 0.0 |
| baseline logreg (ours features) | 3 | 0.429 +/- 0.000 | 0.753 +/- 0.000 | 0.667 +/- 0.000 | 0.749 +/- 0.000 | 6.2 +/- 0.0 |
| whole-well encoder, frozen pretrained (enc_multi_exclfold) + 9 activity features | 3 | 0.417 +/- 0.014 | 0.761 +/- 0.004 | 0.674 +/- 0.005 | 0.761 +/- 0.005 | 6.1 +/- 0.0 |
| whole-well encoder, frozen pretrained (enc_multi_exclfold), augmented | 3 | 0.414 +/- 0.011 | 0.762 +/- 0.004 | 0.693 +/- 0.008 | 0.772 +/- 0.003 | 6.2 +/- 0.0 |
| baseline logreg (axion features) | 3 | 0.413 +/- 0.000 | 0.748 +/- 0.000 | 0.667 +/- 0.000 | 0.715 +/- 0.000 | 6.3 +/- 0.0 |
| whole-well encoder, pretrained (enc_multi_exclfold), encoder lr x0.1, augmented | 3 | 0.411 +/- 0.009 | 0.767 +/- 0.006 | 0.698 +/- 0.016 | 0.769 +/- 0.004 | 6.2 +/- 0.0 |
| whole-well encoder, pretrained (enc_multi_exclfold), encoder lr x0.1 | 3 | 0.411 +/- 0.009 | 0.764 +/- 0.005 | 0.693 +/- 0.012 | 0.760 +/- 0.009 | 6.2 +/- 0.0 |
| whole-well encoder, frozen pretrained (enc_multi_exclfold) | 3 | 0.409 +/- 0.005 | 0.758 +/- 0.002 | 0.696 +/- 0.017 | 0.767 +/- 0.003 | 6.2 +/- 0.0 |
| whole-well encoder, frozen pretrained (spike_encoder) | 3 | 0.400 +/- 0.009 | 0.747 +/- 0.004 | 0.689 +/- 0.015 | 0.768 +/- 0.007 | 6.3 +/- 0.0 |
| whole-well encoder, pretrained (enc_multi_exclfold) | 3 | 0.392 +/- 0.017 | 0.758 +/- 0.005 | 0.674 +/- 0.009 | 0.733 +/- 0.004 | 6.3 +/- 0.0 |
| baseline gb (ours features) | 3 | 0.389 +/- 0.000 | 0.733 +/- 0.000 | 0.648 +/- 0.000 | 0.659 +/- 0.000 | 6.8 +/- 0.0 |
| baseline rf (ours features) | 3 | 0.388 +/- 0.003 | 0.735 +/- 0.003 | 0.652 +/- 0.003 | 0.683 +/- 0.003 | 6.6 +/- 0.0 |
| whole-well encoder, pretrained (spike_encoder) | 3 | 0.388 +/- 0.006 | 0.727 +/- 0.008 | 0.651 +/- 0.010 | 0.702 +/- 0.012 | 6.4 +/- 0.1 |
| baseline rf (axion features) | 3 | 0.385 +/- 0.005 | 0.757 +/- 0.003 | 0.662 +/- 0.001 | 0.700 +/- 0.001 | 6.4 +/- 0.0 |
| whole-well encoder, scratch | 3 | 0.374 +/- 0.007 | 0.715 +/- 0.043 | 0.646 +/- 0.011 | 0.709 +/- 0.039 | 6.4 +/- 0.1 |
| spike encoder, pretrained (enc_multi_exclfold) | 3 | 0.370 +/- 0.006 | 0.701 +/- 0.006 | 0.638 +/- 0.006 | 0.676 +/- 0.010 | 6.8 +/- 0.1 |
| whole-well encoder, frozen pretrained (enc_multi_exclfold), ordinal head | 3 | 0.368 +/- 0.003 | 0.670 +/- 0.006 | 0.670 +/- 0.006 | 0.755 +/- 0.002 | 6.2 +/- 0.0 |
| spike encoder, scratch | 3 | 0.363 +/- 0.012 | 0.691 +/- 0.013 | 0.633 +/- 0.011 | 0.653 +/- 0.002 | 6.9 +/- 0.1 |
| baseline gb (axion features) | 3 | 0.363 +/- 0.000 | 0.745 +/- 0.000 | 0.630 +/- 0.000 | 0.630 +/- 0.000 | 7.3 +/- 0.0 |
| spike encoder, frozen pretrained (enc_multi_exclfold) | 3 | 0.342 +/- 0.002 | 0.663 +/- 0.002 | 0.611 +/- 0.006 | 0.662 +/- 0.012 | 7.1 +/- 0.0 |
| spike encoder, pretrained (spike_encoder) | 3 | 0.336 +/- 0.007 | 0.674 +/- 0.005 | 0.610 +/- 0.003 | 0.593 +/- 0.008 | 7.2 +/- 0.1 |
| spike encoder, frozen pretrained (spike_encoder) | 3 | 0.336 +/- 0.007 | 0.668 +/- 0.012 | 0.600 +/- 0.008 | 0.656 +/- 0.006 | 7.1 +/- 0.0 |
| CNN (fixed channels) | 3 | 0.317 +/- 0.002 | 0.663 +/- 0.005 | 0.590 +/- 0.002 | 0.649 +/- 0.004 | 7.0 +/- 0.0 |

## Final test (batch 3)

_No results yet._

<!-- results:end -->

## Notes
- 2026-10-02: baselines on development batches. **Strongest is logistic regression on our 9 activity features: 0.429 exact day, 0.75 ordering, 6.2-day error. That is the bar for the network.** Random forest and gradient boosting score 0.36-0.39; the authors' 83 published features do no better than our 9.
- 2026-10-03 (RTX 4070 laptop, 2000 steps, seeds 0-2): **no network beats the baseline.** Best is the spike encoder from scratch, 0.363 exact day vs 0.429 for logistic regression, below every baseline except gradient boosting on Axion features. **Pretraining on 001603 (`spike_encoder.pt`) does not help:** pretrained full fine-tune and frozen both score 0.336, below scratch on every measure, and fine-tuning from pretrained gives the worst ordering of any method (0.593). CNN 0.317.
- Every network gets day 6 right (76-83% of wells) and is at or below chance on days 15, 22 and 29 (14-23%): it separates the quiet day-6 wells from the rest and little else.
- Training loss: pretrained full fine-tune falls to ~0.8 (scratch ~1.0) while scoring lower on the held-out batch, so pretrained weights fit the training plates faster without transferring. Frozen stays near chance per window (1.34-1.38, ln 4 = 1.39); its well scores come only from averaging ~60 windows. Candidate cause, untested: 5 s windows of quiet wells hold too few spikes, while the baseline sees the whole 5 min recording.
- Baselines rerun on the Windows laptop match the Mac except logistic regression ordering 0.750 -> 0.749 and random forest within 0.002.
- Still to run: per-fold encoders pretrained on all data (`--ckpt "checkpoints/enc_multi_excl{batch}.pt"`). (Done 2026-10-04, see below.)
- 2026-10-03, diagnostic (`python scripts/kcl_window_diagnostic.py`, logistic regression, no network): the baseline limited to 5 s windows scores 0.347 (30 s: 0.422, whole recording: 0.429), and 45-77% of 5 s windows have no spikes. Rate features alone give 0.347; timing features alone (ISI CV, bursts, population Fano, network bursts, synchrony) give 0.434. The networks match the 5 s / rates-only level, so they are limited by seeing 5 s at a time.
- 2026-10-03, planned before running: whole-well model (`--model well`: encoder per 5 s window, attention across all of a well's windows; 8 wells x 8 random windows per step, all windows at test). Variants `well_scratch`, `well_pretrained`, `well_frozen`, 3 seeds, 2000 steps. Expectation: better on days 15-29 than the window-level encoder; beating 0.429 is the real test. Full plan and rules: `docs/TASKS.md`, "Model plan".
- 2026-10-03, planned before running: score the per-fold multi-dataset encoders (`--ckpt "checkpoints/enc_multi_excl{batch}.pt"`; checked that each never saw its test batch, batch 3 or 001872) with `pretrained`, `frozen`, `well_pretrained`, `well_frozen`, 3 seeds. Expectation: less overfitting than `spike_encoder.pt`, so pretrained should at least match scratch; whether it beats 0.429 is open.
- 2026-10-04 results (RTX laptop, overnight queue, 3 seeds each; thermal guard paused once for 20 s at 84 C). **Still no network beats 0.429 on exact day, but the gap shrank from 0.066 to 0.020.** Best: whole-well model with the per-fold multi-dataset encoder, frozen: 0.409 +/- 0.005 exact day, and on the other measures it matches or edges the baseline: within one 0.758 (0.753), younger/older 0.696 (0.667), ordering 0.767 (0.749), error 6.2 days (6.2). Gaps of 0.005-0.03 on two folds are within noise; treat as "level with the baseline", not "better".
- **Whole-well design is the main gain.** From scratch: whole-well 0.374 vs window 0.363 (small); with pretrained encoders the difference is large: frozen old encoder 0.400 vs 0.336, frozen new encoder 0.409 vs 0.342. The window-level frozen encoder can't use what pretraining learned; attention across the whole well can.
- **Multi-dataset pretraining helps a little, not much.** Whole-well frozen: new 0.409 vs old 0.400 (old seeds 0.392 / 0.394 / 0.413), within noise. Window fine-tuned: new 0.370 vs old 0.336, a real gain, mostly because the old encoder overfit (new matches scratch 0.363 rather than falling below it).
- **Fine-tuning still hurts the whole-well model:** fine-tuned 0.392 +/- 0.017 (new) and 0.388 (old) vs frozen 0.409 / 0.400, and less stable across seeds. Next: gentler fine-tuning (lower encoder learning rate) and augmentation (tasks 10).
- Per day (exact, mean over seeds): whole-well frozen new 0.68 / 0.24 / 0.22 / 0.50 for days 6 / 15 / 22 / 29; baseline 0.83 / 0.26 / 0.26 / 0.36; window encoders ~0.8 / 0.2 / 0.2 / 0.22. The whole-well model trades some day-6 accuracy for much better day 29; days 15 and 22 stay near chance for every method, including the baseline.
- Variants tried on the development folds so far (for the final report): 11 network configurations x 3 seeds, plus 6 baseline configurations.
- 2026-10-04, planned before running (two experiments, both whole-well with the per-fold multi-dataset encoders, 3 seeds, 2000 steps, nothing else changed):
  1. **Gentler fine-tuning** (`well_gentle`, `--encoder-lr-scale 0.1`): encoder weights learn at 0.1x the learning rate; its attention pooling (never trained by pretraining), the cross-window layer and the head keep the full rate. Expectation: at least the frozen score (0.409) and more stable across seeds than full fine-tuning (0.392 +/- 0.017).
  2. **Network + features** (`well_frozen_features`, `--freeze --features`): the 9 whole-recording activity features of the baseline, standardized on each fold's training wells, enter the head as a linear term next to the network's embedding (the head is linear in [embedding, features]); their weights get 10x the learning rate so 2000 steps can reach logistic-regression-sized weights. Expectation: if the network carries information the features miss, above 0.429; if not, about 0.429. Either way it's reported; it is not a substitute for the network alone beating the baseline.
  These are variants 12 and 13.
- 2026-10-04 results (3 seeds each, no thermal pauses, max 82 C). **Neither beats 0.429 on exact day.**
  1. Gentler fine-tuning: 0.411 +/- 0.009 (seeds 0.398 / 0.417 / 0.418), within one 0.764, younger/older 0.693, ordering 0.760, error 6.2. **As expected:** at least the frozen score (0.409 +/- 0.005) and far more stable than full fine-tuning (0.392 +/- 0.017), but no better than frozen. With 288 training wells per fold, adapting the encoder to the task adds nothing yet.
  2. Network + features: 0.417 +/- 0.014 (seeds 0.406 / 0.408 / 0.438), within one 0.761, younger/older 0.674, ordering 0.761, error 6.1 days. **Not as hoped: below the 9 features alone in logistic regression (0.429)**, so there is no evidence yet that the network adds information the features miss (only error in days, 6.1 vs 6.2, and within one, 0.761 vs 0.753, edge the baseline, within noise). Per day it moves toward the baseline's pattern: 0.73 / 0.29 / 0.27 / 0.39 vs baseline 0.83 / 0.26 / 0.26 / 0.36. Likely reason, untested: the linear feature term is fitted by 2000 SGD steps next to a frozen network term, not by logistic regression's exact regularized fit, so it may never reach the baseline's own fit. A fairer combination to try: stack the network's out-of-fold predicted age with the 9 features in one logistic regression.
- Variants tried on the development folds so far: 13 network configurations x 3 seeds, plus 6 baseline configurations.
- 2026-10-04 evening, planned before running (correction first: the earlier note's "stack the network's out-of-fold predicted age" needs nested training runs, because result files hold only scores; replaced by experiment 1):
  1. **Ensemble, fixed 50/50** (`scripts/kcl_ensemble.py`): average the class probabilities of the whole-well frozen model (per-fold multi-dataset encoders) and of logistic regression on our 9 features, per test well, same folds. Nothing is fitted or tuned on top, so it can't overfit the development folds. Needs per-well probabilities, which `finetune_kcl` now saves; the frozen model is re-run (same seeds) to get them, and its old result files are kept in `results/full_archive_20261004/` to check the re-run reproduces them. Expectation: above 0.429 if the network's errors differ from the baseline's; about 0.42 if they mostly coincide.
  2. **Ordinal head** (`well_frozen_ordinal`, `--loss ordinal`): proportional-odds head (one age score per well plus 3 ordered thresholds; class probabilities from cumulative logistic curves, trained by likelihood), whole-well frozen, per-fold encoders, 3 seeds. Expectation: better within one, ordering and error in days than the plain head (0.758 / 0.767 / 6.2); exact day similar.
  These are variants 14 and 15.
- 2026-10-04 evening, planned before the results of variants 14-15 were seen: **augmentation** (`--augment`, the other half of task 10). Each training step alters every sampled well: (a) **electrode dropout**, each electrode hidden with probability 0.2, the same electrodes across all of that well's windows, never all of them; (b) **spike thinning**, every spike kept with probability q ~ U(0.7, 1.0) drawn per well, with the unit rates given to the model scaled by q to match (our detector finds 70-90% of Axion's spikes, and sensitivity varies between plates and labs). Test wells are never altered. Run as `well_frozen_aug` and `well_gentle_aug` (per-fold encoders, 3 seeds, 2000 steps). Expectation: helps the fine-tuned model most (gentle 0.411 -> higher), little change for frozen (0.409). These are variants 16 and 17.
- 2026-10-04 evening results for variants 14-15 (3 seeds, no thermal pauses, max 81 C):
  - The frozen whole-well re-run (to save per-well probabilities) **reproduced the earlier results exactly** (to 4 decimals on all three seeds), so these results are reproducible on this machine.
  1. **Ensemble 50/50: 0.429 +/- 0.010 exact day (seeds 0.415 / 0.436 / 0.438, mean 0.4294), equal to the baseline (0.429)**, and slightly better on the other measures: within one 0.771 (0.753), younger/older 0.685 (0.667), ordering 0.770 (0.749), error 6.1 days (6.2). Per day 0.75 / 0.26 / 0.23 / 0.47 vs baseline 0.83 / 0.26 / 0.26 / 0.36: the network moves day 29 up and day 6 down. Against the expectation: neither clearly above 0.429 nor at 0.42, a tie on exact day with small gains elsewhere (gaps of 0.02, within noise for two folds). So the network's errors differ somewhat from the baseline's, but not enough yet to beat it.
  2. **Ordinal head: 0.368 +/- 0.003 exact day**, within one 0.670, ordering 0.755, error 6.2. **Worse than the plain head (0.409), against the expectation.** Per day 0.82 / 0.00 / 0.00 / 0.65: it never predicts day 15 or 22. With one age score and ordered cut points, it placed the two middle cut points so close together that the middle classes never win, which matches every method finding days 15 and 22 near chance. Its ordering and error in days are no better than the plain head's, so it doesn't help even on the measures it was meant for.
- 2026-10-04 night results for variants 16-17 (3 seeds, no thermal pauses, max 82 C). **Augmentation makes no meaningful difference**, against the expectation that it would help the fine-tuned model:
  - Frozen + augmentation: 0.414 +/- 0.011 (seeds 0.399 / 0.425 / 0.417) vs 0.409 +/- 0.005 without; within one 0.762, younger/older 0.693, ordering 0.772, error 6.2.
  - Gentle fine-tuning + augmentation: 0.411 +/- 0.009 (seeds 0.405 / 0.406 / 0.424) vs 0.411 +/- 0.009 without; within one 0.767, younger/older 0.698, ordering 0.769, error 6.2.
  - Per day: 0.68 / 0.25 / 0.23 / 0.50 (frozen) and 0.70 / 0.27 / 0.23 / 0.45 (gentle), the same pattern as without augmentation. Neither the frozen nor the gently fine-tuned model was overfitting much anymore, so there was little for augmentation to fix.
- Summary after 2026-10-04: the whole-well model sits at 0.41 (any of frozen, gentle, augmented), the 50/50 ensemble ties the baseline at 0.429, and every method, the baseline included, is near chance on days 15 and 22. The remaining gap looks like a limit of what these recordings say about days 15 vs 22, not of training tricks; the next step is to look at what distinguishes those days (and whether anything does) before trying more model variants.
- Variants tried on the development folds so far: 17 configurations x 3 seeds (16 networks and 1 ensemble), plus 6 baseline configurations.

