# Evaluation report: paired KCL model

_2026-10-17 (runs 2026-10-06 to 10-17). Plan fixed before running: `docs/experiments.md` (evaluation plan, 2026-10-06; variant 20, 2026-10-07).
Development data only (KCL batches 1-2, leave-one-batch-out). When this was written the final tests hadn't run; they ran once on 2026-10-22 (section 6b and `docs/experiments.md`). Numbers come from `scripts/kcl_eval_report.py` and `src/training/pairs_kcl.py`;
raw output in `data/processed/kcl/results/eval_report.json` (written on the Mac, not on the RTX laptop; the batch 3 results are in `eval_report_final.json`)._

## Summary

- **Task:** given two recordings of the same culture, which one is older? Every method gives each recording a
  maturity score; chance is 0.50. Tested on a batch never seen in training.
- **Accuracy:** all methods land at 0.77-0.78. The network alone (variant 18) ties the 9-feature logistic
  regression (0.774 vs 0.775) and **fails** its pre-registered success rule. Network + features (variant 19,
  0.779) is above the bar in all 3 seeds, but the gain is within the uncertainty from which wells were tested.
- **Where it fails:** silent recordings. Pairs where both recordings have no active electrode (30% of pairs) are
  at 0.60; every other pair is at 0.85-0.86. Cell lines range from 0.58 (H1, 77% silent) to 0.96 (KOLF, 6% silent).
- **Data efficiency:** 8x fewer training wells costs logistic regression only 0.03; the network reaches its
  full-data level with half the wells and overfits below a quarter. Which wells are in the training set moves
  results by about +/-0.01, more than any method difference. Recording length matters more than the model:
  30 s -> 5 min adds 0.08, still rising at 5 min. The network handles short recordings better (0.709 vs 0.690 at 30 s).
- **Confidence (added 2026-10-22):** the network knows better when it's right. Answering only its most confident
  half of pairs, variant 19 is right 93.0% of the time vs 90.5% for logistic regression (+1.9 to +3.0 points
  across seeds, 95% intervals above 0), and its stated confidence is better calibrated (gap 0.03 vs 0.06).
- **Speed (M1 Pro GPU):** 0.21 s to score a 5-minute recording; 13.6 min per training run. Logistic regression
  needs about 1 ms per recording.
- **Augmentation: not needed now.** There is almost no overfitting (training vs test gap +0.02), the learning curve
  is nearly flat, and the earlier augmentation test on the age task changed nothing. The limit is missing
  activity, which augmentation can't create.

## 1. What was evaluated

| | |
|---|---|
| Data | KCL, development batches 1-2: 576 recordings, 144 wells, each recorded at days 6, 15, 22, 29 |
| Protocol | train on one batch, test on the other, both ways; 864 test pairs (6 per well) |
| Headline (fixed 2026-10-06) | pair accuracy over all test pairs, ties 0.5 |
| Logistic regression (the bar) | linear score on the 9 activity features, fitted on feature differences of training pairs |
| Variant 18 | whole-well encoder (frozen, multi-dataset pretrained) -> one score per recording; 3 seeds |
| Variant 19 | variant 18 + a linear term on the 9 features; 3 seeds |
| Variant 20 | variant 18's seeds averaged, 50/50 with logistic regression (from saved scores) |

Settings were fixed in advance (2,000 steps, lr 3e-4, 8 pairs x 2 recordings x 8 windows of 5 s per step); no
hyperparameter search. 20 configurations have been tried on this data in total.

## 2. Accuracy

| method | pair accuracy | 6/15 | 15/22 | 22/29 | pairs with an active recording |
|---|---|---|---|---|---|
| Variant 19: network + features (3 seeds) | **0.779 +/- 0.002** | **0.787** | 0.725 | 0.659 | 0.913 |
| Variant 20: ensemble | 0.777 | 0.771 | 0.736 | 0.656 | - |
| Logistic regression (bar) | 0.775 | 0.778 | 0.729 | **0.674** | **0.914** |
| Variant 18: network alone (3 seeds) | 0.774 +/- 0.002 | 0.766 | **0.741** | 0.635 | 0.911 |

Against the rules fixed in advance:
- **Variant 18 fails** (needed to beat 0.775 by more than its seed spread).
- **Variant 19** is +0.004 above the bar, more than its seed spread (0.002), and counts only as "network +
  features". Resampling wells, each seed's gain has a 95% interval that includes 0 (seed 0: -0.011 to +0.020;
  seed 1: -0.005 to +0.021; seed 2: -0.012 to +0.016). **A small, consistent improvement that isn't
  statistically distinguishable from the features alone.**
- **Variant 20** is +0.002 (95% interval -0.013 to +0.017): a tie.

Reading: on KCL, almost everything that tells two recordings' ages apart is captured by the 9 activity features.
The network learns the same thing from raw spikes without being told what to look for, but finds little extra.

## 3. Where it fails

Training vs test pair accuracy (a big gap would mean overfitting):

| method | training pairs | test pairs | gap |
|---|---|---|---|
| Logistic regression | 0.770 | 0.775 | -0.005 |
| Variant 18 | 0.796 | 0.774 | +0.022 |
| Variant 19 | 0.795 | 0.779 | +0.016 |

By activity (a recording is silent when no electrode reaches 5 spikes per minute):

| pair | pairs | logistic regression | variant 18 | variant 19 |
|---|---|---|---|---|
| both active | 330 | 0.845 | 0.855 | **0.863** |
| one silent | 273 | **0.857** | 0.845 | 0.852 |
| both silent | 261 | 0.600 | 0.596 | 0.598 |

By cell line (share of silent recordings in brackets):

| cell line | logistic regression | variant 18 | variant 19 |
|---|---|---|---|
| KOLF (6%) | 0.944 | 0.949 | 0.961 |
| H9 (31%) | 0.906 | 0.909 | 0.904 |
| 59XY (58%) | 0.792 | 0.755 | 0.773 |
| 272XX (57%) | 0.715 | 0.728 | 0.733 |
| SCT (46%) | 0.708 | 0.711 | 0.706 |
| H1 (77%) | 0.583 | 0.590 | 0.600 |

By day pair: the hardest is 22 vs 29 (0.635-0.674; cultures change least late on). Far-apart pairs are easy
(6 vs 29: 0.87-0.88). The network is best on 15/22 (0.741), logistic regression on 22/29 (0.674). By test batch:
0.77 (batch 1) and 0.78 (batch 2) for every method.

_Breakdown tables are computed from saved per-recording scores. The network runs made before 2026-10-07 (variant 18
seeds 0-2, variant 19 seeds 0-1) stored them to 6 decimals, which can turn a near-tie into a tie and move a network's
day-pair or cell-line figure by up to about 0.004. Logistic regression was re-run at full precision and its column
matches the headline exactly; all headline numbers are exact._

## 4. Data efficiency

**Training data** (share of the training batch's wells; logistic regression: mean of 10 random subsets):

| training wells | wells per fold | logistic regression (test) | logistic regression (training) | variant 18 (test, 1 seed) |
|---|---|---|---|---|
| 12.5% | 9 | 0.744 +/- 0.021 | 0.784 | - |
| 25% | 18 | 0.757 +/- 0.007 | 0.780 | 0.748 (training 0.852) |
| 50% | 36 | 0.760 +/- 0.003 | 0.774 | 0.786 (training 0.762) |
| 100% | 72 | 0.775 | 0.770 | 0.774 +/- 0.002 (3 seeds) |

The network points are one seed on one random subset each (as planned). At 25% it overfits clearly (training
0.852 vs test 0.748). The 50% point is above the full-data result, which fewer wells can't genuinely cause: that
random half was an easy draw for the test (its own training accuracy, 0.762, is below its test accuracy). So the
choice of training wells moves results by about +/-0.01, much more than the seed spread (+/-0.002); the
resampling intervals in section 2 (about +/-0.015) are the realistic error bars. Reading: the network gains more
from data than logistic regression below half the wells, and roughly reaches its full-data level at half.

**Recording length** (models trained on full 5-minute recordings, test recordings cut to their first part):

| test recording | logistic regression | variant 18 | variant 19 |
|---|---|---|---|
| first 30 s | 0.690 | **0.709 +/- 0.002** | 0.702 +/- 0.006 |
| first 1 min | 0.731 | 0.729 +/- 0.004 | **0.736 +/- 0.002** |
| first 2.5 min | 0.756 | 0.756 +/- 0.001 | **0.759 +/- 0.002** |
| full 5 min | 0.775 | 0.774 +/- 0.002 | **0.779 +/- 0.002** |

Longer recordings help more than any model choice, and the curve hasn't flattened at 5 minutes. The network's
clearest advantage is on short recordings: activity features like burst rate and synchrony need minutes of data,
the network still finds signal in 30 s.

## 5. Throughput

Measured on the M1 Pro GPU (Apple Metal) with no other training running:

| measure | value |
|---|---|
| model size | 468,231 parameters, 50,306 trained (the encoder is frozen; variant 19 adds 9) |
| training | 0.41 s per step (128 windows of 5 s), 315 windows/s; one 2,000-step run = 13.6 min |
| scoring, network | 0.21 s per 5-minute recording (284 windows/s) |
| data preparation | 1.3 ms per recording (load, bin, features) |
| logistic regression | 1.0 ms per recording for its features, 3 ms to fit on all training pairs |

The frozen encoder dominates the cost of training: its output for a given window never changes. **Encoder cache
(added 2026-10-22, `pairs_kcl --cache`):** computed once per window (about 3 minutes per encoder on the RTX 4070
laptop), a training run takes 25-30 s instead of ~14 minutes, with the same results (variant 18 0.772 vs 0.774,
variant 19 0.778 vs 0.779; `docs/experiments.md`, configuration 21). For the web app, scoring is fast enough to
run per upload.

## 6. Single-recording age (the original task)

Logistic-regression baseline, exact day out of 4 (chance 0.25): balanced accuracy 0.429, within one time point
0.753. Confusion (rows: true day, columns: predicted):

| true \ predicted | 6 | 15 | 22 | 29 | recall |
|---|---|---|---|---|---|
| day 6 | 120 | 20 | 3 | 1 | 0.83 |
| day 15 | 70 | 38 | 24 | 12 | 0.26 |
| day 22 | 57 | 26 | 37 | 24 | 0.26 |
| day 29 | 51 | 18 | 23 | 52 | 0.36 |

Silent recordings look like day 6, so most errors are older silent recordings called "day 6": silent recordings
are at chance (0.250), active ones at 0.440. By cell line: KOLF 0.531, H9 0.500, 59XY 0.458, 272XX 0.427,
SCT 0.406, H1 0.250.

## 6b. Confidence (added 2026-10-22)

Declared before computing (`docs/experiments.md`, 2026-10-22): rank pairs by how far apart the two scores are
(no labels used), and measure accuracy on the most confident share; and compare each model's stated confidence,
sigmoid(score difference), with how often it was right.

| method | 100% answered | 90% | 70% | 50% | 30% | calibration gap (ECE) |
|---|---|---|---|---|---|---|
| Variant 19 (3 seeds) | 0.779 | 0.810 | **0.879** | **0.930** | **0.970** | 0.029 |
| Variant 20 | 0.777 | 0.807 | 0.873 | 0.928 | 0.961 | - |
| Variant 18 (3 seeds) | 0.774 | 0.804 | 0.868 | 0.926 | 0.960 | **0.024** |
| Logistic regression | 0.775 | 0.805 | 0.855 | 0.905 | 0.950 | 0.056 |

All methods are right about equally often overall, but **the network ranks its own confidence better**: its most
confident answers are more reliable. Variant 19 minus logistic regression, resampling wells (an uncertainty check
added after seeing the table above): at 50% answered +0.030, +0.025, +0.019 for the three seeds, 95% intervals
all above 0 (e.g. +0.007 to +0.053); at 70% answered +0.021 to +0.028, intervals touching 0. Calibration: when
logistic regression says 64% sure it is right 77% of the time (underconfident); variant 19 says 64% and is right
60%, 85% and right 89%, 97% and right 94%. This is the network's second consistent advantage after short
recordings, and the most useful one for the web app. It is a development result; the final tests report it too.

## 7. What this means in use

- **Tracking one culture over time:** with at least one active recording in a pair, the older one is picked 85%
  of the time. If the app answers "not enough activity" for pairs of silent recordings, it still answers 70% of
  questions, at 85%. For a culture recorded 4 times, all 4 are put in exactly the right order for 64-67% of
  cultures active on every day (31% of all cultures); mean rank correlation with true age 0.61.
- **Answering only when confident:** answering the most confident half of pairs, variant 19 is right 93% of the
  time; the most confident 30%, 97%. The app can show this as a confidence level next to each answer.
- **Age of a single recording:** a rough estimate only (exact day 43%, within one time point 75%); show a range.
- **Comparing groups** (e.g. a drug vs control across many cultures): errors average out, so group-level
  differences are far more reliable than any single call. This is the strongest use.
- **Recordings should be at least 5 minutes long.**

## 8. Do we need augmentation?

**No, not now.** Augmentation helps a model that overfits: it learns its training data too well and fails on new
data. The evidence says the limit is elsewhere:

1. Training and test accuracy are almost the same (gap -0.005 for logistic regression, +0.02 for the networks).
2. More of the same data barely helps: 8x fewer training wells costs logistic regression only 0.03, and the network
   reaches its full-data level with half the wells.
3. It was tested on the age task (task 10: electrode dropout + spike thinning): 0.414 vs 0.409, no meaningful change.
4. The failures are silent recordings. No augmentation can create activity that isn't there.

The one place augmentation would matter: training on much less data. With a quarter of the wells the network
overfits (training 0.852 vs test 0.748). If the web app lets labs fine-tune on a handful of their own cultures,
augmentation should be revisited there.

What would help instead: longer recordings, more active cultures, and other labs' data (which also tests
whether the model transfers).

## 9. Other findings from these runs

- **Spike threshold for DANDI:001872:** re-detected at KCL's threshold (6x noise), the first recording has half
  the spikes of the earlier 5x version (75,786 vs 152,593; active electrodes 27% vs 52%). The mismatch was large,
  so re-detecting before the cross-lab test (decision D1) was worth it.

## 10. Next (as of 2026-10-17; all three done on 2026-10-22)

1. Pick what goes into the final tests (recommended: all main methods once, variant 19 reported as the main model).
2. Pretrain the final encoder (all data except KCL batch 3) on the GPU laptop.
3. Run, once each: KCL batch 3, and the 001872 cross-lab test under `docs/cross_lab_test.md`.
