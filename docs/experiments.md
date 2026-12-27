# KCL experiment log

Developmental age (days 6/15/22/29 after dissociation) on KCL, predicted for wells from a batch
never seen in training. **Development** = leave-one-batch-out over batches 1 and 2 (576 wells).
**Final test** = train on batches 1-2, test once on reserved batch 3; only run for the final report.
Measures were fixed on 2026-10-01 before any network results: exact-day balanced accuracy (headline,
chance 0.25), within one time point, younger (6, 15) vs older (22, 29) balanced accuracy (chance 0.50),
ordering of same-well recordings from different days (chance 0.50), mean error in days.
Each row is the mean +/- SD over seeds. Regenerate with `python scripts/summarize_kcl_results.py`.

<!-- results:begin -->
_Updated 2026-10-22 at commit 544ffbc, task: age._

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

| method | seeds | exact day | within 1 | younger/older | ordering | error (days) |
|---|---|---|---|---|---|---|
| baseline rf (axion features) | 3 | 0.442 +/- 0.004 | 0.855 +/- 0.005 | 0.658 +/- 0.003 | 0.798 +/- 0.011 | 5.8 +/- 0.0 |
| baseline gb (axion features) | 3 | 0.439 +/- 0.000 | 0.826 +/- 0.000 | 0.614 +/- 0.000 | 0.692 +/- 0.000 | 5.7 +/- 0.0 |
| baseline rf (ours features) | 3 | 0.428 +/- 0.006 | 0.851 +/- 0.005 | 0.677 +/- 0.008 | 0.697 +/- 0.002 | 6.1 +/- 0.0 |
| ensemble 0.5/0.5: whole-well encoder, frozen pretrained (enc_multi_exclfold) + baseline logreg (ours) | 3 | 0.413 +/- 0.001 | 0.842 +/- 0.006 | 0.686 +/- 0.007 | 0.759 +/- 0.015 | 6.2 +/- 0.1 |
| baseline gb (ours features) | 3 | 0.408 +/- 0.000 | 0.841 +/- 0.000 | 0.683 +/- 0.000 | 0.667 +/- 0.000 | 6.5 +/- 0.0 |
| whole-well encoder, frozen pretrained (enc_multi_exclfold) | 3 | 0.405 +/- 0.016 | 0.831 +/- 0.028 | 0.709 +/- 0.023 | 0.761 +/- 0.008 | 6.3 +/- 0.1 |
| baseline logreg (axion features) | 3 | 0.401 +/- 0.000 | 0.822 +/- 0.000 | 0.613 +/- 0.000 | 0.711 +/- 0.000 | 5.9 +/- 0.0 |
| baseline logreg (ours features) | 3 | 0.399 +/- 0.000 | 0.811 +/- 0.000 | 0.637 +/- 0.000 | 0.678 +/- 0.000 | 6.3 +/- 0.0 |

<!-- results:end -->

## Notes
- 2026-10-02: baselines on development batches. **Strongest is logistic regression on our 9 activity features: 0.429 exact day, 0.75 ordering, 6.2-day error. That is the bar for the network.** Random forest and gradient boosting score 0.36-0.39; the authors' 83 published features do no better than our 9.
- 2026-10-03 (RTX 4070 laptop, 2000 steps, seeds 0-2): **no network beats the baseline.** Best is the spike encoder from scratch, 0.363 exact day vs 0.429 for logistic regression, below every baseline except gradient boosting on Axion features. **Pretraining on 001603 (`spike_encoder.pt`) does not help:** pretrained full fine-tune and frozen both score 0.336, below scratch on exact day and most other measures (frozen edges it on ordering, 0.656 vs 0.653), and fine-tuning from pretrained gives the worst ordering of any method (0.593). CNN 0.317.
- Every network gets day 6 right (76-83% of wells) and is at or below chance on days 15, 22 and 29 (14-23%): it separates the quiet day-6 wells from the rest and little else.
- Training loss: pretrained full fine-tune falls to ~0.8 (scratch ~1.0) while scoring lower on the held-out batch, so pretrained weights fit the training plates faster without transferring. Frozen stays near chance per window (1.34-1.38, ln 4 = 1.39); its well scores come only from averaging ~60 windows. Candidate cause, untested: 5 s windows of quiet wells hold too few spikes, while the baseline sees the whole 5 min recording.
- Baselines rerun on the Windows laptop match the Mac except logistic regression ordering 0.750 -> 0.749 and random forest within 0.002.
- Still to run: per-fold encoders pretrained on all data (`--ckpt "checkpoints/enc_multi_excl{batch}.pt"`). (Done 2026-10-04, see below.)
- 2026-10-03, diagnostic (`python scripts/kcl_window_diagnostic.py`, logistic regression, no network): the baseline limited to 5 s windows scores 0.347 (30 s: 0.422, whole recording: 0.429), and 45-77% of 5 s windows have no spikes. Rate features alone give 0.347; timing features alone (ISI CV, bursts, population Fano, network bursts, synchrony) give 0.434. The networks match the 5 s / rates-only level, so they are limited by seeing 5 s at a time.
- 2026-10-03, planned before running: whole-well model (`--model well`: encoder per 5 s window, attention across all of a well's windows; 8 wells x 8 random windows per step, all windows at test). Variants `well_scratch`, `well_pretrained`, `well_frozen`, 3 seeds, 2000 steps. Expectation: better on days 15-29 than the window-level encoder; beating 0.429 is the real test. Full plan and rules: `docs/TASKS.md`, "Model plan".
- 2026-10-03, planned before running: score the per-fold multi-dataset encoders (`--ckpt "checkpoints/enc_multi_excl{batch}.pt"`; checked that each never saw its test batch, batch 3 or 001872) with `pretrained`, `frozen`, `well_pretrained`, `well_frozen`, 3 seeds. Expectation: less overfitting than `spike_encoder.pt`, so pretrained should at least match scratch; whether it beats 0.429 is open.
- 2026-10-04 results (RTX laptop, overnight queue, 3 seeds each; thermal guard paused once for 20 s at 84 C). **Still no network beats 0.429 on exact day, but the gap shrank from 0.065 to 0.020.** Best: whole-well model with the per-fold multi-dataset encoder, frozen: 0.409 +/- 0.005 exact day, and on the other measures it matches or edges the baseline: within one 0.758 (0.753), younger/older 0.696 (0.667), ordering 0.767 (0.749), error 6.2 days (6.2). Gaps of 0.005-0.03 on two folds are within noise; treat as "level with the baseline", not "better".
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
  2. Network + features: 0.417 +/- 0.014 (seeds 0.406 / 0.408 / 0.438), within one 0.761, younger/older 0.674, ordering 0.761, error 6.1 days. **Not as hoped: below the 9 features alone in logistic regression (0.429)**, so there is no evidence yet that the network adds information the features miss (it edges the baseline only on secondary measures, all within noise: error in days 6.1 vs 6.2, within one 0.761 vs 0.753, ordering 0.761 vs 0.749, younger/older 0.674 vs 0.667). Per day it moves toward the baseline's pattern: 0.73 / 0.29 / 0.27 / 0.39 vs baseline 0.83 / 0.26 / 0.26 / 0.36. Likely reason, untested: the linear feature term is fitted by 2000 SGD steps next to a frozen network term, not by logistic regression's exact regularized fit, so it may never reach the baseline's own fit. A fairer combination to try: stack the network's out-of-fold predicted age with the 9 features in one logistic regression.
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
- 2026-10-06, analysis, no training (`python scripts/kcl_age_signal.py`, batches 1-2 only): **where is the day-15 vs day-22 signal?**
  - **Many recordings are silent.** No active electrode at all in 74% / 42% / 37% / 31% of recordings on days 6 / 15 / 22 / 29; no network bursts in 97% / 82% / 60% / 60%; median active electrodes 0 / 1 / 1.5 / 2 of 16. Silent recordings can't be told apart by any method, which caps exact-day accuracy for every model and the baseline.
  - **Between wells the days barely differ:** single features separate day-15 from day-22 recordings with AUC 0.56-0.62; logistic regression on all 9, trained on one batch and tested on the other, AUC 0.580.
  - **Within the same well the change is consistent:** from day 15 to 22 every feature rises on average (Wilcoxon p <= 0.003; mean change +0.2 to +0.5 between-well SDs). In the 63 of 144 wells with >= 3 active electrodes on either day, rate rises in 84%, population Fano 86%, network bursts 81%, synchrony 83%. Not uniform by line: network bursts rise in 79% of KOLF wells but 4% of H1 and 17% of SCT (mostly silent).
  - **So the signal is relative, not absolute.** Given two recordings of the same well, which is older? Logistic regression on feature differences, trained on one batch and tested on the other (ties 0.5): days 6 vs 15 0.778, **15 vs 22 0.674** (vs 0.580 for a single recording), 22 vs 29 0.569, 6 vs 29 0.875. One-feature rules ("burstier = older": 0.75 / 0.72 / 0.66) were chosen after looking, so they are descriptive only; the logistic regression is the fair comparison.
  - Consequences: exact-day accuracy in the low 0.4s is near what these recordings support (a reportable finding, not only a model limit); a model that compares two recordings of the same culture uses the information that exists. Plan: `docs/TASKS.md` task 15. 17 configurations tried so far; this analysis adds none (no model was fitted for selection).
- 2026-10-06, task 15 bar (`python -m src.training.pairs_kcl --methods logreg`, deterministic, one run): logistic regression on the 9 feature differences, one linear score per recording, trained on one batch's within-well pairs and tested on the other's: **pair accuracy 0.775** (6/15 0.778, 15/22 0.729, 22/29 0.674; pairs where a recording has >= 3 active electrodes 0.914). Higher than the per-day-pair models of `kcl_age_signal.py` (15/22 0.674) because one model is fitted on all pairs. This is the bar for variants 18 and 19 (not yet run).
- 2026-10-06, **evaluation plan, written before running** (analyses that explain results; none of them picks a model or changes task 15's success rule):
  1. Variants 18 and 19 (task 15), 3 seeds, exactly as pre-registered, run on the Mac (M1 Pro, MPS) instead of the GPU laptop, with `--report-train --save-models`. The logistic-regression bar is re-run to save per-recording scores (deterministic; must reproduce 0.775).
  2. Throughput on this Mac: parameters, training steps/s and windows/s, inference time per 5-minute recording, data preparation time per recording.
  3. Data efficiency: (a) learning curve, training on 12.5/25/50/100% of the training batch's wells (logistic regression: 10 random subsets per fraction; variant 18: one seed, one subset, at 25% and 50%); (b) recording length: models trained on full recordings, test recordings cut to their first 30 s, 1 min, 2.5 min, 5 min.
  4. Where it fails: pair accuracy by day pair, test batch, cell line and activity (both recordings silent / one silent / both active); training vs test pair accuracy (over- or underfitting, which decides whether augmentation could help).
  5. Age task, logistic-regression baseline: confusion between days, accuracy by batch and cell line.
- 2026-10-07, **variant 20 declared** (Guri's OK): ensemble of the paired models from saved scores, no training (`src/training/pairs_ensemble.py`). Variant 18's three seeds, each standardized within each test batch (test scores only, no labels), averaged and standardized again, then 0.5 x that + 0.5 x the standardized logistic-regression score. Success: counts as "network + features" (like variant 19), never as the network alone; beats the bar only if its pair accuracy minus the bar's has a 95% interval above 0 from resampling wells (10,000 draws, seed 0). **Timing, for honesty:** declared after seeing the bar (0.775) and variant 18 seed 0 (0.773), before seeds 1-2 and before variant 19. 20 configurations tried so far.
- 2026-10-08 to 10-17, **task 15 results** (development, full write-up in `docs/eval_report.md`): pair accuracy, unseen batch, ties 0.5. Logistic regression (bar) 0.775; **variant 18** (network) 0.774 +/- 0.002, **fails** its success rule; **variant 19** (network + features) 0.779 +/- 0.002, above the bar in all 3 seeds but each seed's gain has a 95% well-resampling interval that includes 0 (e.g. -0.011 to +0.020); **variant 20** (ensemble) 0.777, +0.002 (95% -0.013 to +0.017), a tie. Pairs where both recordings are silent (30%) are at 0.60, all others 0.85-0.86. Recording length: 30 s 0.690-0.709 (network best), 5 min 0.774-0.779. No meaningful overfitting (training vs test gap <= +0.022), so augmentation isn't needed at this data size. 20 configurations tried in total.
- 2026-10-22, **confidence measures declared before computing them** (secondary, from saved scores; no model, setting or success rule changes; `src/training/pairs_ensemble.py`): (1) accuracy vs coverage: pairs ranked by |score difference| (test scores only, no labels), accuracy on the most confident 100/90/70/50/30%; (2) calibration for logistic regression and variants 18-19, whose training makes sigmoid(score difference) a probability: stated confidence vs observed accuracy in bins 0.5-0.6 ... 0.9-1.0, and the weighted gap (ECE). Networks: per seed, then the mean. Also reported in the final tests (KCL batch 3 and DANDI:001872; for 001872 they were not computed at the time, only on 2026-11-23 from the saved scores, see "Review, 2026-11-23"). **Results (development):** accuracy when answering the most confident 50% of pairs: variant 19 0.930, variant 18 0.926, variant 20 0.928, logistic regression 0.905; variant 19 minus logistic regression +0.019 to +0.030 across seeds, 95% well-resampling intervals above 0 (resampling check added after seeing the table). Calibration gap (ECE): networks 0.024-0.029, logistic regression 0.056. See `docs/eval_report.md` 6b.
- 2026-10-22, **encoder cache (speed-up), declared before running it on the full data** (`src/training/embed_cache.py`, `pairs_kcl --cache`): the frozen encoder's per-unit output is computed once per window and reused, so a training run takes seconds instead of ~14 minutes. Without `--cache` training is unchanged (fingerprint identical to the 6th decimal). The one difference with `--cache`: training samples windows on a 1 s grid (offsets 0-4 s) instead of any 10 ms offset, so cached runs are configuration 21, a **check of the speed-up, not a candidate for selection**. Check: variants 18 and 19 with `--cache`, 3 seeds, results in `results/analysis/`; expected within about +/-0.005 of the uncached 0.774 and 0.779. If they match, later experiments (new lab data) may use the cache. **Result (2026-10-22, RTX 4070 laptop, commit 026cd3b): check passed.** Pair accuracy, 3 seeds, cached vs uncached: variant 18 0.772 +/- 0.004 (0.769 / 0.778 / 0.770) vs 0.774 +/- 0.002 (-0.002); variant 19 0.778 +/- 0.001 (0.778 / 0.777 / 0.780) vs 0.779 +/- 0.002 (-0.001). Day pairs agree within 0.005 (e.g. variant 19 6/15 0.787 / 0.787, 22/29 0.663 / 0.659); training-pair accuracy 0.79-0.80 as before. Timings: cache 191-196 s per fold encoder (170,496 windows), one training run 25-30 s (uncached ~14 min, about 30x faster), whole check 13 min. Configuration 21 = this check (not a candidate model); 21 configurations tried in total. Later experiments may use `--cache`.
- 2026-10-22, **final test: step 6 results invalid, re-run once after a scoring fix.** Step 6 of the final-test run (KCL batch 3, baseline age models: `scripts/kcl_baseline.py --final-test`, seeds 0-2) computed every measure over all 840 recordings although only the 264 batch-3 recordings were predicted; the 576 training recordings kept empty probabilities, which count as "day 6" with expected day 0. The printed numbers (exact day ~0.29-0.31, error ~14.3 days, every model) are therefore invalid; the 18 files are kept in `results/final_invalid_step6/`, not used. Found by the GPU-laptop session, which stopped before steps 8-15. Fix: commit 4d44716 (`fold_predictions` / `fold_metrics`: measures over the predicted rows only, with an assert that they are all from batch 3; `tests/test_kcl_baseline.py`). Development results are unaffected (every row is a test row of some fold; the logged dev result reproduces exactly, 0.4288 on 576 wells). Other final-test paths audited (`finetune_kcl.py`, `pairs_kcl.py`, `kcl_ensemble.py`, `kcl_eval_report.py`): they score predicted rows only. Step 6 is re-run once after the fix with identical models and settings, so the batch-3 predictions are the same and only the scoring changes; nothing was chosen or tuned on the invalid numbers.
- 2026-10-22, **final test results** (each run once, RTX 4070 laptop; logs `results/final_step4.log` ... `final_step12.log`, all files in `final_results.zip`). No configuration was added or changed (20 candidate configurations tried on development data, plus the cache check, configuration 21).
  1. **KCL batch 3, which of two recordings is older (task 15; 360 pairs, 72 wells).** Variant 19 (network + features, the main model) **0.690 +/- 0.011**, variant 18 (network) 0.666 +/- 0.020, variant 20 (ensemble) 0.658, logistic regression (bar) 0.636. **Variant 19 beats the bar in all 3 seeds**: minus logistic regression +0.044 [+0.018, +0.074], +0.047 [+0.017, +0.080], +0.069 [+0.039, +0.102] (95% intervals from resampling wells, 10,000 draws, seed 0; on development every seed's interval included 0). Variant 18: +0.025 [-0.020, +0.072], +0.008 [-0.038, +0.056], +0.056 [+0.005, +0.108], so 1 of 3 seeds; variant 20: +0.022 [-0.014, +0.058], a tie. The per-seed comparisons for variants 18 and 19 were computed after the run from the saved per-recording scores with the declared `well_bootstrap_diff` (`results/final_vs_bar.json`); the report script printed only variant 20's.
     - Batch 3 is harder than development for every method (bar 0.775 -> 0.636, variant 19 0.779 -> 0.690), and the training-test gap grows from <= +0.022 to +0.10-0.14. By cell line: KOLF (216 of 360 pairs) is near chance for all methods (0.51-0.58), 59XY 0.91-0.94, 272XX 0.72-0.80. By activity: both recordings active 0.70 / 0.69 / 0.78 (logistic regression / variant 18 / variant 19), one silent 0.56-0.64, both silent (15 pairs) 0.53-0.60. Day pairs, variant 19: 6/15 0.787, 15/22 0.553, 22/29 0.597.
     - Confidence: on the most confident 50% of pairs variant 19 is right 0.822, variant 18 0.833, logistic regression 0.761 (30%: 0.92 vs 0.89). Calibration gap (ECE): variant 19 0.070, variant 18 0.113, logistic regression 0.116, worse than on development (networks 0.024-0.029): on an unseen batch stated confidence runs high.
  2. **KCL batch 3, single-recording age (264 recordings; table above).** The networks don't beat the baselines on exact day: whole-well model 0.405 +/- 0.016, ensemble 0.413, logistic regression (ours) 0.399, random forest 0.428 (ours) and 0.442 (Axion features, best). On younger vs older the whole-well model is best (0.709); on ordering it is second (0.761, random forest on Axion features 0.798). Error in days 5.7-6.5 for every method. Batch 3 differs from batches 1-2: 48 day-29 recordings (72 for other days) and more active young cultures (median log1p well rate, day 6: 0.38 vs 0.00).
  3. **DANDI:001872 cross-lab (144 pairs, 24 organoids, 6 SD spikes, 4 x 4 grid at 20 placements; rules frozen 2026-10-22; one deviation found on 2026-11-23: 5 of the 96 recordings were scored on 20 pieces instead of 40, see "Review, 2026-11-23").** **No method transfers** (every 95% interval's lower end is at or below 0.5) and **no network beats the bar**. Headline: logistic regression 0.465 [0.368, 0.569], age model 0.458 [0.333, 0.583], variant 19 0.458 [0.354, 0.569] (minus bar -0.007 [-0.069, +0.056]), variant 18 0.424 [0.299, 0.556], rule "more spikes per second = older" 0.389 [0.285, 0.500]. Post-peak pairs (days 57-75, where activity falls): the rule 0.306, logistic regression 0.417, variant 19 0.403, variant 18 0.389, age model 0.528: the activity rule reverses as predicted, and the learned models mostly reverse with it. Secondary (not the headline): variant 18 on all recorded electrodes 0.569 [0.472, 0.674], +0.104 [-0.028, +0.236] vs the bar, the only score above 0.5, not significant. Per rule 7 the result is: KCL's maturation markers don't carry over to another lab's organoids at days 52-75.
  - **In one sentence:** within KCL the network + features model is the best "which is older" model on a batch it never saw (0.690 vs 0.636, consistent across seeds), but nothing learned on KCL, network or features, tells older from younger organoids in another lab.

## Mossink et al. 2021: disease classification (new task, 2026-11-18)

- 2026-11-18, **planned before running** (Guri's OK; the "classifying activity patterns" part of the project description). Code: `src/training/mossink_disease.py`.
  - **Task:** given the wells of a donor line never seen in training, is it control, Kleefstra syndrome (KS, EHMT1) or MELAS (m.3243A>G)? Ngn2-induced human iPSC neurons (2D), Multi Channel Systems 24-well MEAs, 12 electrodes per well, recorded at DIV 27-35.
  - **Data:** 17 lines, 390 wells. The 9 wells stored byte-identically under both Control2 and MELAS1 are dropped (all 18 copies), because their labels contradict.
  - **Reserved final test, chosen before any result (Guri, 2026-11-18): lines Control10, KS4 and MELAS3** (17 + 12 + 7 = 36 wells). Never loaded during development; scored once at the end.
  - **Development:** leave-one-line-out over the other 14 lines (Control1-9, KS1-3, MELAS1-2; 336 wells): each line is the test set once, trained on the other 13.
  - **Encoder:** `checkpoints/spike_encoder.pt` (pretrained on DANDI:001603 only, so it has never seen a Mossink recording), frozen. Not the multi-dataset encoders: they were pretrained on Mossink wells, MELAS3 included.
  - **Methods:** (1) **bar: logistic regression on the 9 activity features** (same features and settings as `scripts/kcl_baseline.py`; deterministic); (2) random forest on the 9 features (secondary, 3 seeds); (3) **network**: whole-well model with the frozen encoder, every class sampled equally, 2000 steps, 8 wells x 8 windows of 5 s per step; (4) **network + 9 features** (linear feature term, as `--features`). Networks: 3 seeds, trained from the encoder cache (windows on a 1 s grid, as configuration 21).
  - **Measures:** headline **well-level balanced accuracy over the 3 classes** (chance 0.333); also lines whose majority vote is right (of 14), and control-vs-disease ROC AUC.
  - **Success:** a network beats the bar if its balanced accuracy minus logistic regression's has a 95% interval above 0, from resampling lines within each class (10,000 draws, seed 0), judged per seed.
  - **Final test, fixed now:** logistic regression and whichever network variant has the higher mean development balanced accuracy, trained on all 14 development lines, scored once on the 3 reserved lines, reported per line. Run only after Guri has seen the development results.
  - **Known confound:** KS1-3 were recorded on plates with no control wells (MEA43-49), so plate or recording period may contribute to KS predictions. KS4 shares plate MEA30 with Control10, so the final test checks this in part. MELAS lines share plates with controls.
  - **Expectation:** the features alone should separate the groups to some degree (earlier descriptive check: median electrode rate 1.67 Hz control, 1.09 KS, 0.65 MELAS); whether the network adds anything is open. Development configurations for this task: 4 (counted separately from the 20 KCL configurations).
- 2026-11-18, **development results** (leave-one-line-out, 14 lines, 336 wells; RTX laptop, 55 min, max 73 C; log `data/processed/mossink/dev_run.log`, results `data/processed/mossink/results/`). Well-level balanced accuracy, chance 0.333:
  - **Logistic regression (bar): 0.644**; 8 of 14 lines right by majority vote; control-vs-disease AUC 0.685.
  - **Network (frozen 001603 encoder): 0.628 +/- 0.006** (0.636 / 0.624 / 0.624); 10-11 of 14 lines right; AUC 0.711-0.726. **Does not beat the bar**: minus logistic regression -0.008 [-0.126, +0.144], -0.020 [-0.092, +0.057], -0.020 [-0.086, +0.055] (resampling lines within class). A tie on the headline; more lines right and a higher AUC are secondary and not tested.
  - **Network + 9 features: 0.564 +/- 0.027** (0.584 / 0.527 / 0.582), below both; does not beat the bar in any seed.
  - **Random forest: 0.347 +/- 0.005**, near chance: it labels almost every well "control" (control-vs-disease AUC 0.38), despite class weights.
  - **By line** (corrected 2026-11-23): logistic regression and the network get KS2 and MELAS1 right in every seed (network + features misses MELAS1 in seed 1), and every method gets KS3 and MELAS2 wrong; the random forest calls nearly every well control, so it misses all four disease lines KS1-3 and MELAS1-2. The network also gets Control5 (every seed), KS1 (every seed, 0.53-0.80 of its wells) and Control7 (2 of 3 seeds, exactly half its wells) right, where logistic regression votes KS. MELAS2 has 8 wells, and when it is held out the only MELAS training line is MELAS1. **Control2 is called MELAS or KS by logistic regression and the network in every seed** (network + features in 2 of 3; the random forest calls it control); it shares its plates with MELAS1 and is the line whose 9 wells also appear under MELAS1 (possibly MELAS1's mutation-corrected isogenic control, unconfirmed), so a near-identical genetic background is plausible.
  - Final test, per the rule fixed before running: logistic regression and **the network** (higher mean development balanced accuracy than network + features), trained on all 14 lines, scored once on Control10, KS4 and MELAS3, after Guri has seen these results. Development configurations for this task: 4.

## DANDI:001336: detecting responses to stimulation (2026-11-18)

- 2026-11-18, **planned before running** (Guri's OK; the "detecting responses to stimulation" part of the project description). Code: `src/analysis/stim_response.py`, `scripts/stim_benchmark.py`.
  - **What gets built:** an analysis the web app can run on any recording with stimulation pulses. Per pulse: spikes in the evoked window (50-500 ms after the pulse, the part verified as real evoked activity, after the 50 ms artifact blank), compared with matched spontaneous windows from the same recording (`src/data/windows.py`: 5 per pulse, never within 1 s before or 3 s after any pulse); latency to the first spike after the blank; which electrodes respond. Per recording: share of pulses with a response, and evoked spikes by stimulation current.
  - **Response rule, fixed now:** a pulse "responded" if its evoked spike count is improbably high under a Poisson model with the mean of its matched spontaneous windows: P(X >= count) < 0.01.
  - **Data:** development = BO2 (7 sessions, 3 electrodes, 21 pulses) and BO14 (now all 7 sessions, 5-60 uA, 16 electrodes; 6 sessions added today with `stream_dandi.py`). Held out: organoid **SO1**, converted into a separate cache (`data/processed/spikes_heldout/`, never in the manifest), scored once, at the end.
  - **Benchmark:** evoked vs matched spontaneous windows. Labels mean "followed a pulse", not "responded" (some pulses evoke nothing, see 2026-10-01 notes), so the achievable score is below 1. ROC AUC, leave-organoid-out (train BO2, test BO14, and the reverse), for: (A) total spike count in the window (standard); (B) the Poisson score of the response rule (-log10 p, needs no training); (C) the network: embedding of each window by the final pretrained encoder (`enc_multi_exclfinal.pt`, never pretrained on 001336), frozen, plus logistic regression with its regularization picked by leave-one-session-out on the training organoid only (as `scripts/probe_evoked.py`). Also, for the response rule: hit rate on evoked windows and false-alarm rate on spontaneous ones.
  - **Success:** the network adds something only if its AUC is above both count-based methods on both directions of the leave-organoid-out test. **Expectation:** it won't: evoked windows carry many more spikes (2026-10-01 probe: spike count 0.91, network 0.91-0.94 on BO2), so the value of this part is the analysis feature and an honest benchmark, not a deep-learning gain.
  - **Final check on SO1, once:** every method trained on BO2 + BO14, scored on every SO1 session that contains stimulation pulses (which sessions have pulses isn't known until they are converted; if none do, that is reported). Nothing in this task is chosen after seeing development results (the rule and windows are fixed now, the network's regularization is picked inside the training data), so SO1 is scored in the same session, after the development results are committed.
- 2026-11-18, **final test** (reserved lines Control10, KS4, MELAS3; 36 wells; run once; log `data/processed/mossink/final_run.log`). **Telling the three classes apart does not carry over to unseen lines; telling disease from control does.**
  - **Logistic regression: balanced accuracy 0.271** (chance 0.333), 1 of 3 lines right, **control-vs-disease AUC 0.916**.
  - **Network: 0.368 +/- 0.013** (0.377 / 0.350 / 0.377), 1 of 3 lines right, **control-vs-disease AUC 0.957** (0.938 / 0.981 / 0.950).
  - By line, every run: **Control10 voted control** (network 88% of wells, logistic regression 65%), **KS4 voted MELAS** (7-9 of its 12 wells), **MELAS3 voted Kleefstra** (6 of 7). Both disease lines are recognised as not-control, but their diseases are swapped.
  - **Plate check (from the confound noted in the plan):** KS4 and Control10 share plate MEA30, and every method puts Control10 on the control side and KS4 on the disease side, so the control-vs-disease signal is not only a plate effect.
  - **Correction to the success rule's report:** with one line per class, resampling lines within class always draws the same three lines, so the 95% interval collapses to the point estimate. The summary first printed "beats the bar" for the network (+0.078 to +0.106) on that collapsed interval; that verdict is invalid and `line_bootstrap_diff` now returns no interval in this case (fixed after seeing the result; reporting only, no result changed). The final test therefore can't show the network beats the bar; on the headline both methods are near or below chance.
  - **In one sentence:** across unseen donor lines, activity separates patient lines from controls (AUC 0.92-0.96 on the 3 reserved lines, only one of them a control; over the 14 development lines 0.69-0.73, the better estimate), but not Kleefstra syndrome from MELAS, which the models swap; with 2-3 patient lines per disease in training, telling the two diseases apart is the limit.
- 2026-11-18, **development results** (BO2: 7 sessions, 21 pulses, 3 electrodes; BO14: 7 sessions, 35 pulses, 16 electrodes; 336 windows, 56 evoked; `scripts/stim_benchmark.py`, log `data/processed/stim/benchmark_dev.log`). ROC AUC, evoked vs matched spontaneous windows:
  - **Train BO2, test BO14:** spike count 0.943, Poisson score 0.941, network 0.955.
  - **Train BO14, test BO2:** spike count 0.983, Poisson score 0.967, network 0.939.
  - **The network adds nothing**, as expected: it is above both count-based scores in one direction only, so by the rule fixed before running it does not. Detecting evoked activity is solved by counting spikes, and that is what the app uses.
  - **Response rule** (Poisson, p < 0.01): hits 0.89 (BO14) and 0.90 (BO2) of evoked windows; false alarms 0.08 and 0.07 of spontaneous windows, **well above the nominal 0.01**: spontaneous activity comes in bursts (more variable than Poisson), so the rule's p-values are too small. The app reports the rule as stated; treat single "responded" calls as approximate.
  - **By current** (evoked spikes per pulse, 50-500 ms; pulses responded): BO14 5 uA 60 (2 of 5), 10-60 uA 75-131 (4-5 of 5 each, no steady trend); BO2 18 at 5 uA (1 of 3), 190 at 10 uA, 192, 157, 121, 80, 44 at 60 uA (3 of 3 each; current and time are confounded, see 2026-10-01 notes). Median latency 50-51 ms at every current except BO14 5 uA (77 ms): the first spike comes right after the 50 ms artifact blank, so latency is bounded by the blank and doesn't measure response speed.
  - Next, as planned: the final check on SO1, once.
- 2026-11-18, **final check on SO1: not possible.** All 18 SO1 sessions were converted into the separate held-out cache (`data/processed/spikes_heldout/001336/sub-SO1/`, not in the manifest; log `data/processed/stream_001336_so1.log`) and the benchmark run once (`--final-test`, log `data/processed/stim/benchmark_final.log`): **none of them has a stimulus channel** (no `ES_STIM` or other stimulus series in any file), so no pulse can be located and nothing can be scored. The sessions are named PreStim / PostStim / Full: recordings before and after stimulation, not of it. As the plan allowed, this is reported, and the stimulation part has no held-out test. Only file metadata was inspected to establish this; no SO1 activity was analyzed. For anyone using SO1 later: 3 files (230622-Full, 230705-PreStim, 230705-PostStim) have no voltage series and convert with durations of 3.6e7-5.5e7 s, so their spike times are in another unit or absolute time.
  - **Summary of this part:** the app now reports responses to stimulation (`/analyze`, `docs/api.md`); detecting evoked activity needs no deep learning (development only, leave-one-organoid-out on BO2/BO14: spike count AUC 0.94-0.98, network 0.94-0.95); the response rule's false alarms (7-8%) are higher than its nominal 1% because spontaneous activity is bursty.

## Review, 2026-11-23

Three read-only checks of the whole project (reports in `docs/review/`): a data-leakage and correctness audit
(`leakage_audit.md`), every reported number against the saved result files (`numbers_check.md`), and a search for
new public datasets (`dataset_search.md`). **No model was trained or re-run and no held-out data was re-scored.**
Numbers below marked *post hoc* re-tabulate saved predictions and scores (`python scripts/review_posthoc.py`,
output `docs/review/posthoc.json`); the headline results stay as reported.

- **No leakage changes a reported result.** Every final test trained on development data only and scored only the
  reserved data; the final numbers recompute exactly from saved scores. Checked: each encoder's saved
  pretraining subjects (none saw KCL batch 3, DANDI:001872 or DANDI:001336), one batch label per KCL well (all of
  a well's recordings stay in one fold), day and batch labels against the authors' table (840 of 840), scalers and
  class weights fitted inside training folds, the in-memory encoder cache, and duplicate recordings (none crosses a
  split in KCL).
- **Documents:** about 1,050 numbers checked, 20 problems, none in a headline. Corrected today: Mossink has 17 lines
  (not 18); the by-line Mossink summary (2026-11-18, development) overstated what every method got right; the best
  window-level network was 0.370 (not 0.363); BO2 responded to 19 of 21 pulses under the fixed rule (not all);
  two rounding slips; stale status lines in `cross_lab_test.md`, `eval_report.md`, `api.md`, `NOTES.md`; the glossary
  has 32 terms. Not checkable on this laptop: the paired model's development files (made on the Mac).
- **Mossink, KS4 grown two ways.** 6 of the reserved KS4 line's 12 wells (MEA31, `_noBDNF`) were cultured
  without BDNF; no development line has such wells and the plan didn't mention it. Logistic regression calls all 6
  MELAS, the network 4-5. *Post hoc*, without them: logistic regression 0.271 -> 0.327 (AUC 0.916 -> 0.891), network
  0.377 / 0.350 / 0.377 -> 0.405 each (AUC 0.938 / 0.981 / 0.950 -> 0.928 / 0.982 / 0.946). "KS4 is called MELAS"
  still holds on the 6 standard wells (3 MELAS, 2 KS, 1 control), less strongly.
- **Mossink, 11 duplicated wells, not 9.** Two more Control2/MELAS1 pairs (MEA3 B6, MEA5 D2) are the same recording
  with one electrode re-detected (11 of 12 identical), so the byte-identical check missed them. They sat in
  development with opposite labels and the network copied the training copy's label, which *lowered* its score.
  *Post hoc*, scoring without these 4 wells (training still had them): logistic regression 0.644 -> 0.640, network
  0.636 / 0.624 / 0.624 -> 0.652 / 0.641 / 0.628. Still a tie with the bar. `load_wells` now also drops near-identical
  wells at the same plate position under two lines (development 336 -> 332 wells); the reported runs used the hash
  check only.
- **Mossink final AUC is one control line against two disease lines.** It can't separate a disease effect from line
  quirks; the development AUC over 14 lines (0.685 logistic regression, 0.711-0.726 network) is the better estimate.
  README, TASKS and the figure caption now give both.
- **Reserved lines and encoders.** The multi-dataset encoders (`enc_multi_excl1/2/final.pt`) were pretrained on
  MELAS3 and picked their checkpoint on Control10 and KS4. The disease task used `spike_encoder.pt` (DANDI:001603
  only, confirmed in all 14 result files), so no number is affected; `mossink_disease.py` now refuses any encoder
  whose recorded pretraining or validation includes a reserved line (`load_clean_encoder`, tested).
- **KCL batch 3 before it was reserved.** On 2026-10-01 the first random-forest baselines used all 3 batches, and the
  switch to age as the main task followed them; batch 3 was reserved the same afternoon, before any network. The 9
  features were fixed the day before and never changed. "Never used before" now reads "reserved before any network
  result".
- **Paired-model success rule.** Pre-registered on 2026-10-06: "variant 18 beats the bar by more than its own spread
  across seeds". Reported: per-seed 95% well-resampling intervals (declared for variant 20 on 10-07, then used for
  all). On batch 3 variant 18 is +0.030 over the bar with a seed SD of 0.020, so under the original rule it might
  count as beating it; under the reported rule only 1 of 3 seeds does. **The reported verdict is the conservative
  one.**
- **What the KCL batch-3 intervals cover.** They resample wells, so they describe these 3 plates, not a new batch.
  *Post hoc*, variant 19 vs logistic regression, which is older, seeds 0 / 1 / 2: plate AP41 0.556 / 0.535 / 0.590 vs
  0.493; AP42 0.583 / 0.611 / 0.653 vs 0.542; AP8 0.854 / 0.868 / 0.847 vs 0.826; line KOLF 0.565 / 0.560 / 0.611 vs
  0.509; 272XX 0.778 / 0.792 / 0.764 vs 0.722; 59XY 0.931 / 0.944 / 0.931 vs 0.931. The gain is not one plate's or one
  line's, and it is never negative.
- **DANDI:001872, one undisclosed deviation.** 5 of the 96 recordings (day 52, wells 018, 020, 021, 022, 023) last
  599.98 s, so `cut` kept one 300 s half and they were scored on 20 pieces instead of the rule's 40. Not re-run.
- **DANDI:001872 confidence (declared 2026-10-22, computed only now, from the saved scores).** Accuracy on the most
  confident 100 / 90 / 70 / 50 / 30% of pairs: logistic regression 0.465 / 0.431 / 0.366 / 0.333 / 0.116; variant 18
  (mean of 3 seeds) 0.431 / 0.415 / 0.393 / 0.356 / 0.256; variant 19 0.458 / 0.454 / 0.393 / 0.319 / 0.155. Calibration
  gap (ECE): 0.232, 0.168, 0.190 (KCL batch 3: 0.070-0.116). **In another lab the models are confidently wrong:** the
  surer they are, the more often the older recording is the quieter one. A confidence figure from these models
  can't be trusted outside KCL, which matters for the web app.
- **Smaller points.** How C = 0.1 was chosen for every logistic regression isn't recorded (it was fixed before every
  final test; if it was tuned on the development folds, that favours the bar, not the networks). The stimulation
  AUCs are development-only, on the two organoids that shaped the preprocessing (now said wherever they appear).
  Mossink plate MEA38 lists wells A5, A6, B6 under both Control1 and Control7 with different content (probably a
  folder or plate-number quirk; both are controls). Deterministic baselines appear as "3 seeds +/- 0.000".
- **What the literature says about Kleefstra vs MELAS** (`docs/review/kleefstra_melas_notes.md`, from Mossink 2021,
  its supplement, Frega 2019 and Klein Gunnewiek 2021; check a claim against its source before citing it):
  - **Same-person lines.** 5 of the 7 patient lines have a clone of the same donor among the controls (KS3/Control9,
    KS4/Control10, MELAS1/Control2, MELAS2/Control4, MELAS3/Control5); KS4 is Control10 with a CRISPR-made EHMT1
    mutation. So the final test holds one same-person pair (Control10 vs KS4, also on the same plate), and
    leave-one-*line*-out development sometimes trains on the tested line's own donor. A line's matched clone in
    training carries the *opposite* label, so this tends to lower development scores, not raise them; a
    leave-one-*donor*-out split would be the cleaner design.
  - **The two diseases differ in opposite directions on burst duration** (Kleefstra longer than control, MELAS
    shorter) **and on the share of spikes outside bursts** (lower in Kleefstra, much higher in MELAS); network burst
    rate falls in both. Mossink et al. separate the three groups with exactly these. Our 9 features are mostly
    activity and synchrony measures, which separate patient from control but rank KS and MELAS on one
    "less active" axis, a likely reason the two get swapped. KS4 is the least active Kleefstra line in the paper
    (0.50 network bursts per minute, near the MELAS lines' 0.15-0.41), which fits it being called MELAS.
  - **noBDNF** is not mentioned in the paper, its supplement or the data page; Mossink report KS4 with 12 wells,
    the same as the data, so the published KS4 numbers probably include them. All 6 are on one plate (MEA31).
  - MELAS heteroplasmy: MELAS1 66%, MELAS2 80%, MELAS3 70%. Nothing in the papers predicts MELAS3 looking
    Kleefstra-like.
- **Accuracy ideas** (`docs/review/accuracy_ideas.md`; code reading and descriptive checks on development data, no
  model fitted):
  - **Where KCL pair errors are:** of 864 development pairs, activity rose in 557 (networks right 0.94-0.96), tied
    in 114 (110 have no spikes in either recording: always 0.5, so no method can exceed 0.936), and fell in 193
    (right only 0.42-0.45; 57% of the remaining errors, 41% of them from 3 plate-days). Realistic KCL gains are
    within the development error bar.
  - **Mossink: `log_network_bursts` (`src/data/kcl.py`, 100 ms bins on >= 25% of active electrodes) counts mostly
    chance coincidences** in these busy cultures: 11.5 / 7.2 / 9.3 per minute for control / KS / MELAS against
    the paper's 3.18 / 1.54 / 0.29, and on shuffled trains MELAS gets the same count. The literature's measures
    (spikes outside bursts, burst duration, network bursts from ISI-based detection) are the most promising
    change for Kleefstra vs MELAS; suggested after seeing the final-test swap, so any test is exploratory.
  - **Fine-tuning ran with dropout off:** `finetune_kcl.train_fold` never calls `model.train()`, and
    `load_encoder` returns the encoder in eval mode, so pretrained runs that fine-tuned the encoder (full and
    gentle) trained without its dropout, while scratch encoders had 0.1. Frozen runs (the main ones) are as
    intended. A setting difference between configurations, not a leak; not re-run.
  - The encoder floors each electrode's rate input at 0.1 Hz, and 88.9% of KCL electrode recordings are below
    it, so the network can't see differences between very quiet electrodes.
- **New data for a fresh test** (`dataset_search.md`): Trujillo et al. 2019 cortical organoids (UCSD, Zenodo,
  Axion, the same 8 wells recorded weekly about 37 times) is the best fit for age; MEA-NAP NGN2 neurons
  (Harvard Dataverse, 15 wells x 4 ages) second. No open dataset has enough patient lines for another disease test.
  Plan for the Trujillo test below, written before any model runs on it.

## New-lab age test: Trujillo et al. 2019 cortical organoids (plan, 2026-11-23)

- 2026-11-23, **planned before running, before any recording was opened** (Guri's OK: "keep working on everything";
  found by the dataset search above). Code: `scripts/convert_trujillo.py`, `src/training/new_lab.py`.
  - **Why:** every reserved test set has been used. This is a second lab (UCSD; Trujillo, Gao, ..., Voytek, Muotri,
    *Cell Stem Cell* 2019) with **the same MEA maker as KCL (Axion)**, 3D cortical organoids plated on the array, and
    many more ages than any data we have. It asks the same question as the DANDI:001872 test: given two recordings
    of the same culture, which is older?
  - **Data** (Zenodo 10.5281/zenodo.4751759, CC-BY 4.0, open): one 12-well Axion plate, 64 electrodes per well (8 x 8),
    12.5 kHz; the authors' spike times (300-3000 Hz, threshold 5.5 SD, not sorted). Wells 1-4 are empty (authors), so
    **wells 5-12** (8 wells, 2-3 organoids each) at **39 recording dates** from 2016-07-31 to 2017-03-16 (days 0-228
    of the series, mostly weekly). The 3 drug sessions (`_Drugs`) are not downloaded. Age = days since the first
    recording (from the file date); only order within a well matters, so where age is counted from doesn't.
  - **What we know already (disclosed):** only the paper's summary: activity and network oscillations grow over
    months in culture. We have not looked at any recording. So "more spikes = older" (method A) is expected to do
    well here, unlike in 001872; the question is whether anything learned on KCL does **better than the bar**.
  - **Making it KCL-shaped (fixed now):** KCL is a 4 x 4 grid at 350 um, 300 s. Each Trujillo well is split into the
    **4 interleaved 4 x 4 sub-grids** of its 8 x 8 array (every other row and column: 400 um pitch if the array is
    200 um, the closest match to KCL), so all 64 electrodes are used once, and into 300 s pieces (a shorter recording
    is one piece). Assumption, stated now: channels 0-63 are stored in grid order (row-major or column-major; the
    sub-grids are the same either way). A recording's score = mean over its pieces, as in 001872 (rule 2).
  - **Methods (each once), exactly as in the 001872 test** (`docs/cross_lab_test.md`, rule 6; same code, settings and
    seeds, trained on KCL batches 1-2 only, so results compare directly): A rule "more spikes per second = older";
    B logistic regression on the 9 feature differences (**the bar**); C age model (whole-well, frozen
    `enc_multi_exclfinal.pt`), expected day; D variant 18 (paired network); E variant 19 (network + features).
    C-E: mean score over seeds 0-2 for the headline, each seed also reported. Secondary: D on all 64 electrodes.
  - **Headline:** pair accuracy over **all pairs of a well's recordings at least 7 days apart** (723 per well,
    5,784 in all; ties 0.5, chance 0.5). 95% intervals from **resampling wells** (10,000 draws, seed 0; only 8
    wells, so intervals are wide); method differences use the same draws (paired).
  - **Secondary (never used to pick a method):** pair accuracy by age gap: **7-27 days (KCL's range)**, 28-90, over 90;
    per well; pairs where at least one recording has >= 12 active electrodes of 64 (KCL's secondary threshold,
    >= 3 of 16, scaled); and the confidence measures declared on 2026-10-22 (accuracy on the most confident
    100/90/70/50/30% of pairs; calibration gap, ECE, for B, D, E), computed in the same run this time.
  - **Success (fixed now):** a method **transfers** if its 95% interval's lower end is above 0.5; a network **beats
    the bar** if its accuracy minus B's has a 95% paired interval above 0. A score below 0.5 is reported as it is;
    no sign flips after seeing results.
  - **Procedure (scores before ages, as for 001872):** the converter writes recordings under neutral ids
    (`rec` + hash) and keeps dates and ages in a separate file that only step 2 reads. Step 1 (`--score`) trains
    the methods, scores every recording and writes `docs/new_lab_trujillo_scores.json` (refuses to overwrite);
    commit it; step 2 (`--evaluate`) refuses to run until that file is committed unchanged, then reads the ages and
    writes `docs/new_lab_trujillo_results.json`. Results go here, whatever they are.
  - **Limits, stated now:** one cell line, one plate, one lab protocol; threshold 5.5 SD vs KCL's 6 (no raw voltage
    to redo it); organoids are about two months older at the first recording than KCL's oldest cultures (**wrong,
    corrected 2026-12-27**: about 7 weeks old at the first recording, younger than KCL's 51-76 days, and about 40
    weeks at the last); the 8
    wells share one plate, so plate effects can't be separated from age.
  - **Changes before any model output (2026-11-23, after opening the first file's structure only):** the Zenodo
    files are MATLAB v7.3 (HDF5), read with h5py; cells are stored as [channel, well]; wells 1-4 are empty as the
    authors say. Each recording is **240 s** (corrected 2026-12-27: that was the first file; they are 240-301 s, 16 of 39
    dates 5 s or more over 240), so it is one piece per sub-grid with its true length (`cut` would
    otherwise have labelled it 300 s and understated every rate by 20%). Sample numbers run 33 to 3,003,033 of
    3,003,125, consistent with the timestamps.
  - **Compute:** the training is the 001872 run's (no encoder cache, about 1.5-2 h on the GPU); Guri is asked
    before the GPU is used.

## Mossink: burst measures from the literature (exploratory, plan 2026-11-23)

- 2026-11-23, **planned before running** (Guri's OK: "Disease burst features"; idea from `docs/review/accuracy_ideas.md`
  M1 and `kleefstra_melas_notes.md`). **Exploratory and disclosed as such:** suggested *after* seeing the final test
  swap KS4 and MELAS3, and judged on development lines only; the reserved lines are not scored again.
  Code: `src/analysis/bursts.py`, `scripts/mossink_burst_features.py`.
  - **Why:** our `log_network_bursts` counts chance coincidences in these cultures (review), and the measures that move
    in opposite directions in Kleefstra and MELAS (burst duration; share of spikes outside network bursts) aren't in
    the 9 features.
  - **Detector, fixed now:** single-electrode bursts by **MaxInterval** (Cotterill et al. 2016 defaults: a burst starts
    with an ISI <= 170 ms, continues while ISIs <= 300 ms, at least 3 spikes, at least 10 ms long; bursts less than
    200 ms apart are merged), on active electrodes (>= 5 spikes per minute). **Network burst:** the electrode bursts
    are merged where they overlap in time, and a merged event counts if **more than 80% of active electrodes** have a
    burst in it (Frega et al. 2019's rule); needs >= 3 active electrodes.
  - **5 new features:** percentage of spikes outside network bursts (PRS), mean electrode burst duration, network
    bursts per minute, mean network burst duration, and the coefficient of variation of the intervals between network
    bursts (no value if fewer than 3 network bursts; the median is imputed, as for the other features).
  - **Detector check, reported whatever it shows:** network bursts per minute on the real wells vs the same wells with
    each electrode's train circularly shifted by a random amount (real synchrony destroyed), per class. A detector
    that counts as many bursts on shifted trains is measuring chance.
  - **Primary comparison (one, fixed now):** logistic regression (same settings as the bar) on **9 + 5 features** vs
    the **9 features**, leave-one-line-out over the 14 development lines, on the same wells (332: duplicates and
    near-duplicates dropped, so the bar is re-run on them; deterministic). Gain if balanced accuracy minus the bar
    has a 95% interval above 0 from resampling lines within class (10,000 draws, seed 0).
  - **Secondary (reported, never used to choose):** lines right, control-vs-disease AUC, Kleefstra-vs-MELAS accuracy
    among disease wells, per-line calls, the 5 features alone, and both feature sets under **leave-one-donor-out**
    (KS3 with Control9, MELAS1 with Control2, MELAS2 with Control4 held out together; from the literature notes).
  - **Expectation:** a visible gain only if KS3 or MELAS2, which every method gets wrong, flips; with 3 Kleefstra and
    2 MELAS development lines, anything smaller is noise. Configurations for this task: 4 tried so far, +1 (9 + 5).
- 2026-11-23, **results** (CPU, a few minutes; log `data/processed/mossink/burst_features_dev.log`, results
  `data/processed/mossink/results_bursts/burst_features_dev.json`; 332 development wells, 14 lines).
  - **The new detector measures real network bursts:** median network bursts per minute 2.30 / 1.60 / 0.00 (control /
    Kleefstra / MELAS) on the real wells vs 0.00 for every class on shifted trains, close to the paper's 3.18 / 1.54 /
    0.29 (the old feature gave 11.5 / 7.2 / 9.3, mostly chance). **The measures move as the literature says:**
    Kleefstra electrode bursts are longer than control (median 1.37 vs 0.85 s) and MELAS shorter (0.59 s); the share
    of spikes outside network bursts is lower in Kleefstra (10.6% vs 15.7%) and 100% in most MELAS wells (no network
    bursts at all).
  - **Primary comparison: no gain.** 9 + 5 features 0.639 vs the 9 features 0.646 balanced accuracy, minus the bar
    -0.007 [-0.112, +0.089]. Secondary: 10 vs 8 lines right; the 5 burst measures alone 0.680 (+0.034 [-0.125,
    +0.226], 11 of 14 lines), not a gain by the rule. Leave-one-donor-out gives the same picture (bar 0.642, 9 + 5
    0.645, 5 alone 0.681), so training on a tested line's own donor wasn't changing the development scores.
  - **What it shows:** in development, Kleefstra vs MELAS among disease wells was already mostly right with the 9
    features (0.918 of disease wells get the right disease over the other); the lines that fail, **KS3 and MELAS2, are
    called control** by every feature set, old and new. So the development failures are "patient looks like a
    control", not "Kleefstra looks like MELAS", and the burst measures don't fix them. The final test's swap (KS4,
    MELAS3) can't be re-checked without reusing the reserved lines.
  - **Count:** 1 configuration added for this task (9 + 5); 5 in total. Not adopted: the 9 features stay the bar.
- 2026-11-24, **results** (each method run once; RTX 4070, 51 min, max 82 C, no thermal pauses; scores committed
  before reading ages, 15c6685; log `data/processed/trujillo_score.log`, `trujillo_evaluate.log`; results
  `docs/new_lab_trujillo_results.json`). 312 recordings, 8 wells, 5,784 pairs at least 7 days apart; every
  pair has a recording with >= 12 active electrodes, so the "active" secondary equals the headline.
  - **The features transfer; the networks reverse.** Pair accuracy [95% interval from resampling wells]:
    rule "more spikes = older" **0.903** [0.879, 0.927]; logistic regression (bar) **0.893** [0.875, 0.910];
    variant 19 (network + features) **0.888** [0.871, 0.905]; age model **0.350** [0.275, 0.451]; variant 18 (network)
    **0.253** [0.207, 0.304]; variant 18 on all 64 electrodes 0.276 [0.230, 0.327]. A, B and E transfer; C and D
    order this lab's organoids **backwards**, in every well (variant 18: 0.16-0.38 per well; the bar 0.85-0.93).
  - **No network beats the bar.** Variant 19 minus logistic regression -0.005 [-0.009, -0.001] (seeds -0.007, -0.002,
    -0.007): slightly *below* the bar; its feature term carries it, and its network term pulls the wrong way.
    The rule edges the bar (+0.010 [-0.017, +0.035], not significant).
  - **By age gap:** 7-27 days (KCL's range) 0.684-0.704 for A, B, E (KCL batch 3: 0.636-0.690); 28-90 days 0.875-0.909;
    over 90 days 0.988-0.995. Variant 18: 0.42, 0.28, 0.15: the further apart, the more surely wrong.
  - **Confidence:** feature models are trustworthy here: on their most confident 30% of pairs logistic regression is
    right 0.996 and variant 19 0.994; ECE 0.089 and 0.079-0.084. Variant 18 is confidently wrong (most confident 30%:
    0.16-0.23; ECE 0.45-0.52).
  - **Reading it with DANDI:001872:** in both other labs the network's own age signal fails, reversing strongly here
    (0.25) and weakly there (0.42); in this lab activity rises with age, as in KCL, so the activity features transfer,
    while in 001872 it falls after day 57 and they reverse too. **What carries across labs is "activity rises with
    age" while it holds.** (*Corrected 2026-12-27:* this note went on to say that what the network learned beyond that
    doesn't carry over, reason unknown. The reason is now known: Trujillo's recordings are far busier than anything in
    the training data, see "Second review".)
  - **For the app:** order recordings with the 9-feature model (or variant 19), never the network alone, and say
    that it assumes activity is still rising.

## Second review, 2026-12-27

- 2026-12-27, **response rule, planned before running** (found by re-reading the code). `src/analysis/stim_response.py`,
  `python scripts/stim_benchmark.py --compare-rules`.
  - **Problem 1:** the 2026-11-18 rule treats the mean of 5 baseline windows as exact. If they are silent, one spike
    gives p = 0.001 and counts as a response. **Problem 2:** a pulse with no baseline window at all (pulse trains faster
    than one every ~4.5 s) was scored against a baseline of zero: on made-up background firing with a pulse every
    2 s, 10 of 25 pulses "responded". Neither touched a reported number: every development pulse has a baseline, and no
    reported response rests on 3 spikes or fewer. Uploads to the app could hit both.
  - **New rule:** same test, but the count is compared with a prediction that allows for the unknown mean (Poisson
    counts, Jeffreys prior: negative binomial with total + 1/2 and n / (n + 1)); p < 0.01 as before. Pulses without a
    baseline window aren't scored.
  - **Adopted in the app if**, on the development organoids (BO2 and BO14, same windows as before), false alarms
    fall on both and hits fall by at most 0.05 on both. Otherwise the old rule stays, with only problem 2 fixed.
    No held-out organoid is left to confirm it (SO1 has no pulses).
  - **Detector:** a trace still below threshold when the 50 ms artifact blank ends was counted as a spike at that
    exact sample. In the 001336 cache that is at most 14 of 5,543 evoked spikes (median latency 50.5 -> 50.8 ms without
    them); fixed in `detect_spikes` for new conversions, the cache isn't rebuilt.
  - **Results (same day, `data/processed/stim/response_rules_dev.json`): adopted.** BO2: hits 0.905 -> 0.905, false alarms
    0.067 -> 0.038. BO14: hits 0.886 -> 0.886, false alarms 0.080 -> 0.040. Still above the nominal 0.01, because
    spontaneous activity comes in bursts. The numbers reported on 2026-11-18 used the old rule (`rule="poisson"`
    reproduces them).
- 2026-12-27, **why the network alone reverses on Trujillo: plan, before running the check.** Code:
  `scripts/network_range_check.py`. Exploratory: Trujillo was scored on 2026-11-24, so this explains that result and
  can't select or improve anything.
  - **Seen already (saved scores only, no model run):** KCL training recordings have a median of 0.19 spikes/s on 16
    electrodes and a maximum of 15.7; Trujillo's have a median of 88 and 89% are above that maximum. Pairs with both
    recordings inside KCL's range: variant 18 is right 0.867 (98 pairs, 7 wells); one above: 0.560; both above: 0.169.
    But the recordings inside the range are also the youngest, so this alone can't separate activity level from age.
  - **Check:** keep every spike of every recording with the same probability (KCL's busiest training recording divided
    by Trujillo's busiest piece), so activity keeps its order but moves into KCL's range; score with the saved KCL
    final-test networks (3 seeds), every third date, all 8 wells. The unthinned recordings are scored too and should
    give about 0.25.
  - **Reading, fixed now:** variant 18's interval above 0.5 after thinning = the reversal comes from activity levels it
    never saw; still below 0.5 = it learned something that points the wrong way here.
  - **Results (CPU, `docs/review/network_range_check.json`; 104 recordings, 624 pairs; 2.0% of spikes kept): the reversal
    comes from the activity level.** Variant 18 goes from 0.268 [0.192, 0.349] to **0.732 [0.681, 0.776]** (seeds 0.737 /
    0.740 / 0.708). "More spikes = older" stays at 0.904, as it must. So the network didn't learn a backwards rule;
    its score climbs with activity, levels off at about 10-100 spikes/s and falls above that
    (`docs/figures/network_activity_range.png`). The 9-feature model is linear, so it keeps rising. Even inside the
    familiar range the network doesn't beat the simple rule here.
  - **Two different failures, then:** in DANDI:001872 activity levels are familiar (median 0.6 spikes/s) but activity falls
    with age; in Trujillo activity rises but its level is unfamiliar. **For the app:** warn when a recording is busier
    than about 16 spikes/s on 16 electrodes (1 spike/s per electrode), the busiest training recording.
- 2026-12-27, **other findings of the second review.**
  - **"More spikes = older" on KCL itself** was never reported next to the models: 0.711 on development and **0.499, pure
    chance, on batch 3** (post hoc, no model). So logistic regression (0.636) and variant 19 (0.690) do use more than
    the amount of activity there.
  - **KCL's days and 001872's days count from different starts.** KCL counts from dissociation, when its organoids were
    45-47 days old (it's in the file names, `AP2_47plusDIV22`). Counted from the start of the organoid, KCL's
    recordings are at 51-76 days, almost the same ages as 001872's 52-75 (if 001872 counts that way, which isn't
    stated). "One lab is younger" is therefore not a safe explanation for the failed transfer; dissociating and
    replating the cells, which KCL did and 001872 didn't, is a better candidate. Untested.
  - Wrong statements of mine from November, corrected where they stood: Trujillo's organoids are not older than KCL's at
    the first recording (about 7 weeks), its recordings last 240-301 s (not all 240), and one recording has fewer than 12
    active electrodes. No score depends on them.
  - GitHub's history was rewritten after 2026-11-24, so quoted commit IDs changed: `docs/commit_ids.md` translates them.
    Exact package versions are now in `requirements-lock.txt`.
