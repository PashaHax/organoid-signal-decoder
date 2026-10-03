# KCL experiment log

Developmental age (days 6/15/22/29 after dissociation) on KCL, predicted for wells from a batch
never seen in training. **Development** = leave-one-batch-out over batches 1 and 2 (576 wells).
**Final test** = train on batches 1-2, test once on reserved batch 3; only run for the final report.
Measures were fixed on 2026-10-01 before any network results: exact-day balanced accuracy (headline,
chance 0.25), within one time point, younger (6, 15) vs older (22, 29) balanced accuracy (chance 0.50),
ordering of same-well recordings from different days (chance 0.50), mean error in days.
Each row is the mean +/- SD over seeds. Regenerate with `python scripts/summarize_kcl_results.py`.

<!-- results:begin -->
_Updated 2026-10-03 at commit 5ab8bf8, task: age._

## Development (batches 1-2, leave-one-batch-out)

| method | seeds | exact day | within 1 | younger/older | ordering | error (days) |
|---|---|---|---|---|---|---|
| baseline logreg (ours features) | 3 | 0.429 +/- 0.000 | 0.753 +/- 0.000 | 0.667 +/- 0.000 | 0.749 +/- 0.000 | 6.2 +/- 0.0 |
| baseline logreg (axion features) | 3 | 0.413 +/- 0.000 | 0.748 +/- 0.000 | 0.667 +/- 0.000 | 0.715 +/- 0.000 | 6.3 +/- 0.0 |
| baseline gb (ours features) | 3 | 0.389 +/- 0.000 | 0.733 +/- 0.000 | 0.648 +/- 0.000 | 0.659 +/- 0.000 | 6.8 +/- 0.0 |
| baseline rf (ours features) | 3 | 0.388 +/- 0.003 | 0.735 +/- 0.003 | 0.652 +/- 0.003 | 0.683 +/- 0.003 | 6.6 +/- 0.0 |
| baseline rf (axion features) | 3 | 0.385 +/- 0.005 | 0.757 +/- 0.003 | 0.662 +/- 0.001 | 0.700 +/- 0.001 | 6.4 +/- 0.0 |
| spike encoder, scratch | 3 | 0.363 +/- 0.012 | 0.691 +/- 0.013 | 0.633 +/- 0.011 | 0.653 +/- 0.002 | 6.9 +/- 0.1 |
| baseline gb (axion features) | 3 | 0.363 +/- 0.000 | 0.745 +/- 0.000 | 0.630 +/- 0.000 | 0.630 +/- 0.000 | 7.3 +/- 0.0 |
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
- Still to run: per-fold encoders pretrained on all data (`--ckpt "checkpoints/enc_multi_excl{batch}.pt"`).
- 2026-10-03, diagnostic (`python scripts/kcl_window_diagnostic.py`, logistic regression, no network): the baseline limited to 5 s windows scores 0.347 (30 s: 0.422, whole recording: 0.429), and 45-77% of 5 s windows have no spikes. Rate features alone give 0.347; timing features alone (ISI CV, bursts, population Fano, network bursts, synchrony) give 0.434. The networks match the 5 s / rates-only level, so they are limited by seeing 5 s at a time.
- 2026-10-03, planned before running: whole-well model (`--model well`: encoder per 5 s window, attention across all of a well's windows; 8 wells x 8 random windows per step, all windows at test). Variants `well_scratch`, `well_pretrained`, `well_frozen`, 3 seeds, 2000 steps. Expectation: better on days 15-29 than the window-level encoder; beating 0.429 is the real test. Full plan and rules: `docs/TASKS.md`, "Model plan".

