# KCL experiment log

Developmental age (days 6/15/22/29 after dissociation) on KCL, predicted for wells from a batch
never seen in training. **Development** = leave-one-batch-out over batches 1 and 2 (576 wells).
**Final test** = train on batches 1-2, test once on reserved batch 3; only run for the final report.
Measures were fixed on 2026-10-01 before any network results: exact-day balanced accuracy (headline,
chance 0.25), within one time point, younger (6, 15) vs older (22, 29) balanced accuracy (chance 0.50),
ordering of same-well recordings from different days (chance 0.50), mean error in days.
Each row is the mean +/- SD over seeds. Regenerate with `python scripts/summarize_kcl_results.py`.

<!-- results:begin -->
_Updated 2026-10-02 at commit bb8b1f7, task: age._

## Development (batches 1-2, leave-one-batch-out)

| method | seeds | exact day | within 1 | younger/older | ordering | error (days) |
|---|---|---|---|---|---|---|
| baseline logreg (ours features) | 3 | 0.429 +/- 0.000 | 0.753 +/- 0.000 | 0.667 +/- 0.000 | 0.750 +/- 0.000 | 6.2 +/- 0.0 |
| baseline logreg (axion features) | 3 | 0.413 +/- 0.000 | 0.748 +/- 0.000 | 0.667 +/- 0.000 | 0.715 +/- 0.000 | 6.3 +/- 0.0 |
| baseline gb (ours features) | 3 | 0.389 +/- 0.000 | 0.733 +/- 0.000 | 0.648 +/- 0.000 | 0.659 +/- 0.000 | 6.8 +/- 0.0 |
| baseline rf (axion features) | 3 | 0.387 +/- 0.008 | 0.757 +/- 0.000 | 0.662 +/- 0.005 | 0.699 +/- 0.001 | 6.4 +/- 0.0 |
| baseline rf (ours features) | 3 | 0.387 +/- 0.004 | 0.734 +/- 0.003 | 0.652 +/- 0.004 | 0.685 +/- 0.004 | 6.6 +/- 0.0 |
| baseline gb (axion features) | 3 | 0.363 +/- 0.000 | 0.745 +/- 0.000 | 0.630 +/- 0.000 | 0.630 +/- 0.000 | 7.3 +/- 0.0 |

## Final test (batch 3)

_No results yet._

<!-- results:end -->

## Notes
- 2026-10-02: baselines on development batches. **Strongest is logistic regression on our 9 activity features: 0.429 exact day, 0.75 ordering, 6.2-day error. That is the bar for the network.** Random forest and gradient boosting score 0.36-0.39; the authors' 83 published features do no better than our 9.
- Competitors still to run on a GPU: CNN (fixed channels) and the spike encoder (pretrained on 001603 / on all data per fold / from scratch / frozen).

