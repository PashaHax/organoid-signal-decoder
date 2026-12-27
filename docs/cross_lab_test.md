# Cross-lab age test on DANDI:001872 (rules)

**Status: FROZEN 2026-10-22. Decisions D1-D5 made by Guri (project lead), all as recommended; see
"Decisions" below. The test was run once on 2026-10-22 (results: `docs/experiments.md`, `docs/cross_lab_results.json`).** Any later change is written below under "Changes"
with its date and reason, and is made before any model output on 001872 exists.

## Why this test

Everything so far is tested within one lab (KCL: a batch never seen in training). The project's
goal is a model that works on recordings from other labs. DANDI:001872 is a different lab, a
different MEA (MaxTwo HD-MEA, ~1,000 recorded electrodes at 17.5 um vs KCL's 16 at 350 um), and
3D organoids instead of 2D cultures, at ages 41-75 days instead of 6-29 (*added 2026-12-27:* KCL counts from
dissociation, when its organoids were 45-47 days old, so they were 51-76 days old in all). Exact-day classes can't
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

- **Electrodes:** KCL's layout, a 4 x 4 grid with 350 um pitch, placed at a random spot within
  the recorded area; for each grid point the nearest recorded electrode is used. 20 placements
  (seeds 0-19) give 20 subsets per recording. Positions are shifted so each subset's lowest x and
  y are 0 (KCL positions start at 0). Geometry check on all 96 recordings (positions only):
  pieces span ~1.19 x 1.17 mm (KCL 1.05 x 1.05 mm); the chosen electrode is a median 75 um from
  its grid point (90% within 168 um). The recorded electrodes cover the whole MaxTwo array
  (~3.8 x 2.0 mm), so a placement may land partly off the organoid; KCL wells also have silent
  electrodes, and averaging over 20 placements smooths this.
- **Length:** each 600 s recording is split into two 300 s halves (KCL recordings are 300 s).
- A recording's score for any method is the **mean over its 40 pieces** (20 subsets x 2 halves).
  *Deviation (found 2026-11-23):* 5 day-52 recordings (wells 018, 020-023) last 599.98 s, so the code cut one
  half and they were scored on 20 pieces. Not re-run; the effect on the headline is probably small.
- The 9 activity features use the same function as KCL (`well_features`) on each piece.
- **Secondary:** variant 18 (D) also scores each half with all recorded electrodes (up to 256,
  picked at random with seed 0 if there are more). The encoder was pretrained partly on HD-MEA
  data (001603), so this is a fair question, but it isn't the headline. Not variant 19: its
  feature term assumes 16 electrodes.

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

For C, D and E the headline uses the **mean score over 3 seeds** (one prediction per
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

1. The script is `src/training/cross_lab.py` (tests on synthetic data: `tests/test_cross_lab.py`).
   Run it on 001872 only after task 15 has picked its model on batches 1-2, together with the
   KCL batch 3 final test.
2. **Step 1** (`python -m src.training.cross_lab --score`) trains every method on batches 1-2 and
   saves one score per 001872 recording per method to `docs/cross_lab_scores.json` **without
   reading the ages** (they are stripped from the recordings as they load). It refuses to run if
   that file already exists. Commit the file before step 2.
3. **Step 2** (`--evaluate`) refuses to run until the scores file is committed unchanged; then it
   reads the ages and writes every measure to `docs/cross_lab_results.json`.
4. Everything goes into `docs/experiments.md` (Final test section) as it comes out, every method
   included.

## Decisions (made 2026-10-22 by Guri: all recommendations accepted)

- **D1. Spike threshold: (a) chosen.** (a) Re-stream 001872 with the 6x threshold before the test, the same as
  KCL (recommended: about 18 h unattended on any machine, no work for us, removes a known
  mismatch); (b) keep 5x and list it as a limitation. The re-detection is in `data/processed/spikes_k6/` (first file: half the
  spikes of the 5x version); the script reads it by default (`--spikes-root`) and records the threshold
  in the scores file.
- **D2. Making 001872 KCL-shaped: (a) chosen** (rule 2). (a) KCL's 4 x 4, 350 um grid at 20 random places
  (recommended, `--layout grid`: the same geometry the models were trained on); (b) 16 electrodes
  spread over the whole recorded area by farthest-point sampling (`--layout spread`; ~700 um
  apart, twice KCL's spacing, which changes synchrony and burst measures); (c) all electrodes
  with features rescaled to "per 16 electrodes" (changes the feature definitions). I first
  proposed (b) and switched to (a) after measuring the electrode geometry (positions only).
- **D3. Silent organoids: keep all 24 in the headline (chosen)** (rule 1).
- **D4. Ensemble of seeds: yes (chosen)** for the headline of C, D and E (rule 6): one prediction per
  recording, like the other methods; each seed also reported.
- **D5. Post-peak measure: the three pairs from day 57 on (chosen)** (rule 4). 52/75 is unclear: activity at 75 is below 57 but maybe not
  below 52. Recommended: post-peak = only the three pairs that start at or after day 57
  (57/71, 57/75, 71/75; 72 pairs), decided now before checking 52 vs 75.

## Open checks (facts, not results; do before running)

- **Same organoid at every age? Checked 2026-10-06: yes, as far as the data can show.** No paper
  is linked on DANDI yet (the dataset belongs to a review manuscript, "The Statistical Analysis
  of Brain Organoid MEA Data"; it describes the data as one 24-well MaxTwo chip). Evidence:
  (1) each organoid has one DANDI participant ID (`sample_well000`) at all four ages; (2) from
  electrode positions only (no activity, no model): on MaxTwo each well's electrodes are chosen
  over where the organoid sits, and for 95 of 96 recordings the closest-matching recording from
  another age is the same well (recorded-electrode overlap, Jaccard, median 0.07 same well vs 0.02
  different wells; electrode centres 182 vs 309 um apart). The lowest-overlap wells include the
  silent ones (004, 017, 023), where electrode choice has nothing to lock onto.
- **Session times aren't recording dates.** Every well of an age has the same start time to the
  microsecond, and the ~2 h gaps between ages equal the time taken to write that age's 24 files,
  so these are file-conversion times.
- **What the ages count from:** not stated (DANDI's default "since birth"; for organoids usually
  days since formation). It doesn't matter for this test: only recordings of the same organoid
  are compared, so any consistent start gives the same order.
- Check whether `checkpoints/enc_multi_exclfinal.pt` exists on the GPU laptop. If not, pretrain
  it with the per-fold encoders' settings, excluding only batch 3.

## Changes

- 2026-10-22: rules frozen; D1-D5 decided as recommended (Guri). Final-test plan (also for KCL batch 3): every
  method in rule 6 is tested once; variant 19 (E) is reported as the main model, chosen on development data
  (`docs/eval_report.md`). The final tests use the same training as on development data (no encoder cache),
  so they score exactly the configurations that were evaluated.

- 2026-10-22, before any model output on 001872 exists: added secondary measures (not the headline, not for
  success): accuracy vs coverage (pairs ranked by |score difference|, most confident 100/90/70/50/30%) and
  calibration of methods B-E's stated confidence (bins 0.5-0.6 ... 0.9-1.0, ECE). Defined in
  `docs/experiments.md` (2026-10-22). Reason: the web app should say when it is unsure; this measures whether
  its confidence can be trusted. *Not computed in the 2026-10-22 run; computed 2026-11-23 from the saved scores
  (`scripts/review_posthoc.py`; results in `docs/experiments.md`, "Review, 2026-11-23").*
