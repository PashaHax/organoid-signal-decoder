# Cross-lab age test on DANDI:001872 (rules)

**Status: DRAFT 2026-10-06, needs the team's agreement (`docs/TASKS.md` task 14). No model has been
run on 001872.** Once agreed, these rules are frozen: any later change is written below under
"Changes" with its date and reason, and is made before any model output on 001872 exists.

## Why this test

Everything so far is tested within one lab (KCL: a batch never seen in training). The project's
goal is a model that works on recordings from other labs. DANDI:001872 is a different lab, a
different MEA (MaxTwo HD-MEA, ~1,000 recorded electrodes at 17.5 um vs KCL's 16 at 350 um), and
3D organoids instead of 2D cultures, at ages 41-75 days instead of 6-29. Exact-day classes can't
transfer (no shared ages), so the test is **ordering**: given two recordings of the same organoid,
which one is older? That is the paired task the KCL models are trained on (task 15).

## What we already know about 001872 (disclosed so nobody can say we tuned to it)

We have looked at descriptive activity statistics, no model outputs (`NOTES.md`, 2026-10-03):
activity rises from day 52 to 57 and then **falls**: from day 57 to 75 the rate per electrode drops
in 19 of 20 active organoids. In KCL activity rises with age. So a model that only learned "more
activity = older" should get the post-57 pairs wrong. We designed the test knowing this, and that
is the point: it separates "learned maturation" from "learned more spikes".

## Rules

### 1. Which recordings count

- **Headline:** the 96 recordings of the 24 organoids `sub-sample-well000..023`, each recorded at
  days 52, 57, 71 and 75. All 6 day pairs per organoid: **144 pairs**. All 24 organoids count,
  including the 4 that are silent at every age (wells 004, 013, 017, 023). Excluding them would be
  a choice made after looking at the data.
- **Not used:** the 24 day-41 recordings (`sub-sample2-well000..023`). They are different
  organoids, recorded once, so they can't form pairs.
- **Secondary (not the headline):** pairs where at least one of the two recordings has >= 20 active
  electrodes (>= 5 spikes per minute, Axion's definition, as in `src/data/kcl.py`). The same
  idea as the KCL secondary analysis, with the threshold scaled to ~1,000 electrodes.

### 2. Making 001872 look like the KCL input (same for every method)

All models were trained on 16-electrode, 300 s KCL recordings, so each 001872 recording is turned
into KCL-shaped pieces before any method sees it:

- **Electrodes:** 16 electrodes picked by greedy farthest-point sampling over the recorded
  electrode positions (spread out like a grid), from 20 random starting electrodes (seeds 0-19),
  giving 20 subsets per recording. Positions are shifted so each subset's lowest x and y are 0
  (KCL positions start at 0).
- **Length:** each 600 s recording is split into two 300 s halves (KCL recordings are 300 s).
- A recording's score for any method is the **mean over its 40 pieces** (20 subsets x 2 halves).
- The 9 activity features use the same function as KCL (`well_features`) on each piece.
- **Secondary:** the networks also score each half with all recorded electrodes (up to 256, picked
  at random with seed 0 if there are more). The encoder was pretrained partly on HD-MEA data
  (001603), so this is a fair question, but it isn't the headline.

### 3. Spike detection (decision needed, see D1)

KCL spikes were detected at 6x the noise level (Axion's standard, `src/data/axion.py`); 001872
spikes at 5x (`src/data/spike_format.py` default). Same 300-3000 Hz filter, same detector code.
5x picks up more small spikes and noise, so activity features aren't on the same scale. Spike
amplitudes weren't saved, so this can't be fixed afterwards.

### 4. Headline measure

**Pair accuracy over the 144 pairs**: the share where the older recording gets the higher score,
ties count 0.5, chance 0.5. Every pair is judged in both orders (the score difference flips sign),
so "always say the second one" scores 0.5.

Also reported for every method, never used to pick one:
- accuracy per day pair: 52/57 (activity rises), 57/71, 57/75, 71/75 (activity falls), 52/71, 52/75;
- **post-peak accuracy** over the 72 pairs that start at or after day 57 (57/71, 57/75, 71/75),
  where activity falls with age: the part a "more spikes = older" model should get wrong (D5);
- the secondary analyses from rules 1 and 2.

### 5. Uncertainty

Pairs from the same organoid aren't independent, so uncertainty comes from **resampling
organoids**: 10,000 bootstrap draws of the 24 organoids (seed 0) give a 95% interval for pair
accuracy. Differences between two methods use the same draws (paired bootstrap).

### 6. Methods tested (each exactly once)

All trained only on KCL development batches 1-2 (never batch 3, never 001872), with the settings
picked on batches 1-2 in task 15. Nothing is tuned on 001872.

| # | method | training |
|---|---|---|
| A | rule: "the recording with more spikes per second is older" | none (reference for the activity hypothesis) |
| B | logistic regression on the 9 feature differences (the KCL bar) | all within-well pairs of batches 1-2 |
| C | age model (whole-well, frozen multi-dataset encoder): expected day | batches 1-2 |
| D | paired network, variant 18 (embedding only) | all within-well pairs of batches 1-2, 3 seeds |
| E | paired network, variant 19 (embedding + 9 features) | same |

For the networks the headline uses the **mean score over the 3 seeds** (one prediction per
recording); each seed is also reported. They use the multi-dataset encoder pretrained with only
KCL batch 3 excluded (`checkpoints/enc_multi_exclfinal.pt`, see open checks).

### 7. What counts as success (fixed now)

- A method **transfers** if the lower end of its 95% interval for pair accuracy is above 0.5.
- A network **beats the bar** if its pair accuracy minus method B's has a 95% paired-bootstrap
  interval above 0.
- A result **below 0.5** means the method learned something that reverses in this lab. It's
  reported as it is. Flipping the sign of a score after seeing 001872 is not allowed.
- If nothing transfers, that is the result: KCL's maturation markers don't carry over to
  another lab's organoids at days 52-75. It gets written up as a finding, not hidden.

### 8. Procedure (scores first, ages second)

1. Write the test script and test it on synthetic data; run it on 001872 only after task 15
   has picked its model on batches 1-2. Run it together with the KCL batch 3 final test.
2. **Step 1** computes and saves every method's score per 001872 recording **without reading the
   ages**. The scores file is committed before step 2.
3. **Step 2** reads the ages and computes all measures from the committed scores.
4. Everything goes into `docs/experiments.md` (Final test section) as it comes out, every method
   included.

## Decisions for the team (my recommendation first)

- **D1. Spike threshold.** (a) Re-stream 001872 with the 6x threshold before the test, the same as
  KCL (recommended: about 18 h unattended on any machine, no work for us, removes a known
  mismatch); (b) keep 5x and list it as a limitation.
- **D2. Making 001872 KCL-shaped** (rule 2). Recommended as written. The alternative, all
  electrodes with features rescaled to "per 16 electrodes", changes the feature definitions.
- **D3. Silent organoids** (rule 1). Recommended: keep all 24 in the headline.
- **D4. Ensemble of seeds** for the networks' headline (rule 6). Recommended: yes, one
  prediction per recording, like the other methods.
- **D5. Post-peak measure** (rule 4). 52/75 is unclear: activity at 75 is below 57 but maybe not
  below 52. Recommended: post-peak = only the three pairs that start at or after day 57
  (57/71, 57/75, 71/75; 72 pairs), decided now before checking 52 vs 75.

## Open checks (facts, not results; do before running)

- The paper behind 001872: confirm that `sample-wellNNN` at days 52-75 is the **same physical
  organoid** at each age. The NWB session start times all fall on 2026-06-22, a few hours apart,
  so they aren't recording dates and can't confirm this.
- Confirm the ages (P41D-P75D in the NWB metadata) are counted from the same start (e.g. days
  since organoid formation) for every recording.
- Check whether `checkpoints/enc_multi_exclfinal.pt` exists on the GPU laptop. If not, pretrain
  it with the per-fold encoders' settings, excluding only batch 3.

## Changes

_None yet._
