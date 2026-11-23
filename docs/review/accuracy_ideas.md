# How to make the models more accurate: calculation review and ranked ideas

Date: 2026-11-23, at commit 3255f38. Research and code reading only.
- No model was trained or fitted.
- No experiment, benchmark or final-test script was run.
- No reserved data was read: not KCL batch 3, the reserved Mossink lines, DANDI:001872, SO1 or Trujillo.
- No project file was changed except this report.

I did run a few small descriptive checks on CPU. They used development data only (KCL batches 1-2 and the Mossink development lines) and saved result files. They are listed in section 1b.

Reading guide: "pair" = two recordings of the same KCL well from different days. "Bar" = logistic regression on the 9 activity features. "Fell pairs" = pairs where the older recording has *fewer* spikes than the younger one.

---

## 1. Summary

**Bottom line.** On KCL, the models are close to what their inputs allow. On development pairs:
- **Activity rose (64% of pairs):** when the older recording has more spikes, the networks are already right 94-96% of the time.
- **Tied (13%):** these pairs can't be called. Mostly both recordings have zero spikes.
- **Activity fell (22%):** when activity drops with age, the networks are right only 42-45% of the time.

Fell pairs hold about 57% of all remaining errors. So any KCL idea has to win on fell pairs. The realistic gain is +0.00 to +0.02 pair accuracy, about the size of the development error bar (about ±0.015).

The clearest calculation problem is in the Mossink features. There, the network-burst count is at chance level. So the disease models never see the burst measures the literature uses to tell Kleefstra from MELAS.

**The 5 most promising changes:**

1. **Mossink: fix network-burst detection and add the literature's burst measures.** These are percentage of random spikes, burst duration, network burst rate, network burst duration, and the CV of the interval between network bursts (section 2, C1).
   - Expected effect: the only idea with a real chance of a large change in Kleefstra (KS) vs MELAS, perhaps +0.05 to +0.15 development balanced accuracy.
   - Caveat: development has only 3 KS and 2 MELAS lines, so only a large change can be seen at all.
2. **Mossink: three changes together.**
   - A two-stage model: control vs disease first, then KS vs MELAS on the measures that move in opposite directions.
   - Training weights balanced by line, not by well.
   - Leave-one-donor-out as a second development split.
   - Expected effect: small to moderate. The main gain is a cleaner, more honest development estimate.
3. **KCL pairs: go after the fell pairs with features less tied to firing rate.** Candidates: STTC synchrony, adaptive burst detection, a log-count transform, and the number of electrodes with any spike. Report every idea on rose, fell and tied pairs.
   - Expected effect: +0.00 to +0.02, so noise level.
   - Worth doing anyway: the same failure ("less activity = younger" when activity actually fell) is what breaks KCL batch 3 (the KOLF line) and DANDI:001872.
4. **Network: stop hiding low activity from the encoder.** 89% of KCL electrode recordings fall below the encoder's 0.1 Hz rate floor. Pass an activity summary with no floor to the whole-well head; this needs no re-pretraining.
   - Expected effect: a small gain for variant 18 (network alone). Variant 19 already gets this information through the 9 features.
5. **Free hygiene fixes.**
   - Choose C, and a calibration temperature, inside each training fold.
   - Turn encoder dropout back on when fine-tuning.
   - Train the whole-well model on all of a recording's windows, as it is scored at test.
   - Expected effect: no accuracy change beyond noise. Calibration on KCL improves, and comparisons become cleaner.

**Not worth trying** (reasons in section 4): plate or batch normalization for pairs, domain adaptation for the other lab, re-detecting spikes at a lower threshold, averaging over electrode subsets at test time, and more model capacity.

## 1b. New checks done for this review (development data only, descriptive, CPU)

| check | result |
|---|---|
| KCL electrode rates (576 recordings x 16 electrodes) | 75.3% of electrode recordings have **0 spikes**. 12.8% have 1-24 spikes, below Axion's "active" threshold of 5 per minute. 0.7% are active but below 0.1 Hz. So **88.9% are below the encoder's 0.1 Hz rate floor**. The most spikes in one 10 ms bin is 6, so the uint8 cap of 255 never binds. |
| KCL recordings with zero spikes | 143 of 576. By day 6/15/22/29: 46%, 24%, 16%, 14%. |
| KCL development pairs (864) | **110 pairs (12.7%) have zero spikes in both recordings.** Every method ties them, so pair accuracy can't exceed **0.936**. The rule "more spikes = older" (nothing fitted) scores 0.711 overall. On pairs where both recordings are silent it scores 0.602, the same as logistic regression (0.600) and the networks (0.596-0.598). |
| Saved development scores of variants 18 and 19 (configuration 21, `results/analysis/`), split by whether the spike count rose or fell | Rose (557 pairs): 0.944-0.957. **Fell (193 pairs): 0.420-0.451.** Equal (114 pairs): 0.500. All 6 seed files agree. |
| The 193 fell pairs | **41% come from 3 plate-days**: AP4 day 29 (35 pairs), AP7 day 29 (24), AP2 day 22 (20). SCT and H1 are over-represented: 37% and 35% of their differing pairs fell, vs 17-19% for KOLF and 59XY. Median spike ratio, older/younger: 0.36. Rate features fall, as expected. isi_cv, burst_fraction and pop_fano are coin flips (mean sign of the change: -0.10, +0.05, +0.05). **Only synchrony still leans the right way (+0.27).** |
| Axion's published spike counts on our 110 zero-spike pairs | Axion's counts differ in 86 of the 110 pairs. But "more Axion spikes = older" is right in only **0.48** of those 86. Over all 864 pairs, the Axion count rule scores 0.683 against 0.711 for ours. |
| Mossink development wells (332; reserved lines excluded): our `log_network_bursts` | Median network bursts per minute: control 11.5, KS 7.2, MELAS 9.3. The paper reports 3.18, 1.54 and 0.29. Then each electrode's train was circularly shifted, which destroys real synchrony. **The same rule on these shuffled trains gives 22.4, 17.3 and 8.7.** For MELAS our count equals chance. |
| KCL development: the same feature against the same shuffle | Days 22 and 29: 3.4 and 2.6 per minute, vs 0.5 and 0.2 shuffled. The feature is meaningful there. Days 6 and 15: 0.2 and 0.6, vs 0.22 and 0.12 shuffled. In 51-88% of those wells the shuffled count is at least half the real one. |

Two caveats:
- The rose/fell split uses the labels to define subsets. It is a diagnostic, not a model.
- Looking at features inside fell pairs is a look at development data. Any feature chosen because of it must still be judged with selection done inside the training folds (section 3.0).

---

## 2. Calculation and logic findings (most important first)

### C1. The network-burst count measures chance coincidences in dense cultures

- **Where:** `src/data/kcl.py:208-212` (and the fixed-ISI `burst_fraction`, `kcl.py:178-185`).
- **What:**
  - A 100 ms bin counts as "network burst" when at least max(3, 25% of active electrodes) electrodes spike in it. Onsets of such bins are counted.
  - There is no comparison with chance, no merging of nearby bins, and no minimum duration.
  - Mossink wells have 12 electrodes, all active at 1-3 Hz. So 3 coincident electrodes per 100 ms happen by chance. At 2 Hz each, about 37% of bins would qualify under independence.
- **Evidence:** section 1b. In MELAS our count equals the shuffled count (9.3 vs 8.7 per minute), while the paper reports 0.29 per minute.
- **Likely effect:**
  - Mossink's largest MELAS effect, a network burst rate about 11x lower, is almost flat in our feature.
  - The measures that separate KS from MELAS in opposite directions can't be computed at all: percentage of random spikes (PRS), network-burst duration, and the irregularity of the interval between network bursts (`kleefstra_melas_notes.md`, section 2).
  - `burst_fraction` is a per-electrode burst share (fixed 100 ms ISI, at least 5 spikes). It is not PRS, which counts spikes outside network bursts.
  - KCL is affected only at days 6-15.
- **Fix:** detect network bursts against chance, with parameters taken from the literature and fixed before running. Either of:
  - (a) Detect single-channel bursts with logISI (Pasquale 2010, the method Frega 2019 used) or MaxInterval (best with logISI in Cotterill 2016). Then a network burst is a burst on more than 80% of active channels (Frega 2019).
  - (b) Use Bakkum's ISI_N on the pooled train (MEA-NAP's default, N = 10).

  Then derive PRS, single-channel burst duration, network burst rate, network burst duration and NIBI CV. Check the detector against circular-shift surrogates, as done here.
- **Confidence:** high that the feature is at chance in Mossink. Medium on how much accuracy this costs.

### C2. The encoder's rate floor hides almost all KCL activity from its rate input

- **Where:** `src/data/pretrain.py:29, 51-52` (`RATE_FLOOR = 1e-3` counts per 10 ms bin = 0.1 Hz). Used at `src/models/spike_encoder.py:69` (`log1p(counts / rate)`) and `:78` (`rate_mlp(rate_decades(rate))`).
- **What:** 88.9% of KCL development electrode recordings are below 0.1 Hz.
  - The rate input is identical for an electrode with 0 spikes and one with 24 spikes in 5 minutes.
  - The count input scales a single spike on a floored electrode to log1p(1000) = 6.9, against 4.6 for a 1 Hz electrode, so rare spikes are amplified.
  - The floor suits DANDI:001603 (median 0.25 Hz) and Mossink (about 1-2 Hz), not KCL.
- **Likely effect:** the network sees low activity only through the few windows that contain a spike.
  - Window attention is a weighted mean (`finetune_kcl.py:163-165`), so it can't count those windows.
  - This fits variant 18 on both-silent pairs (0.596) failing to beat the plain spike-count rule (0.602).
  - Variant 19 recovers the information through `log_well_rate`.
  - Expected cost: small for variant 18, near zero for variant 19.
- **Fix, without re-pretraining:** give the whole-well head an activity summary with no floor, for example log10(spikes + 1) per electrode, sorted, or its mean and max. It can be added after the cached per-unit vectors, so the existing encoder cache still works.
- **Full fix:** a floor of about 1/duration and re-pretraining, which costs GPU hours.
- **Confidence:** high on the fact. Low to medium on the size of the effect.

### C3. The rate features compress quiet recordings to almost nothing

- **Where:** `src/data/kcl.py:194-197` (log1p of spikes per second).
- **What:** below about 0.5 spikes per second, log1p(x) is roughly x.
  - The median day-6 recording has 1 spike per 5 minutes (feature value 0.003). The median day-15 recording has 62 spikes (0.19). An active well at 10 spikes per second scores 2.4.
  - After standardization, every quiet recording sits within a fraction of one SD.
  - For pairs, differences are not fold changes at low activity. 0.01 → 0.1 Hz adds 0.09; 1 → 2 Hz adds 0.41.
  - Also, 12.8% of electrode recordings have 1-24 spikes and are invisible to `n_active`.
- **Likely effect:** mostly on single-recording age, where a linear model can't separate 1 spike from 60. Small on pairs, because a monotone transform doesn't change one feature's ranking, only how features mix.
- **Fix:**
  - Use log10(spikes + 1), or log10(rate + 1/T), for the rate features. Fix the choice in advance.
  - Add "electrodes with at least 1 spike" as a 10th feature.
- **Confidence:** high on the fact. Small, uncertain gain.

### C4. Undefined features are filled with 0

- **Where:** `src/data/kcl.py:192` and `196-218`.
- **What:** `isi_cv` (1 for a Poisson train), `burst_fraction`, `synchrony` and `pop_fano` are 0 when undefined.
  - `pop_fano` jumps from 0 (no spikes) to about 1 with a single spike, so it acts as a hidden "any spike" flag.
  - A linear model can't tell "undefined" from "low".
- **Fix:** add an "active recording" flag (or missing-value indicators) and fill undefined values with the training-fold mean. Alternatively, fit separate weights for silent and active recordings.
- **Effect:** small. **Confidence:** medium.

### C5. Pretrained encoders are fine-tuned without dropout; scratch encoders get dropout 0.1

- **Where:**
  - `src/training/pretrain.py:180`: `load_encoder` returns the encoder in eval mode.
  - `src/training/finetune_kcl.py:285-332`: `train_fold` never calls `model.train()`.
  - `finetune_kcl.py:210` resets train mode only after the model has been scored.
- **What:** fine-tuned pretrained encoders train with encoder dropout off, while `SpikeEncoder(**config)` from scratch trains with it on. So "pretrained vs scratch", and the gentle and augmented fine-tuning variants, differ in dropout as well as in starting weights.
  - The main frozen models are not affected: dropout off is intended there, as `PairScorer.train` makes explicit (`pairs_kcl.py:103-107`).
- **Effect:** small. It may explain part of the overfit of full fine-tuning (training loss 0.8 vs 1.0), but only for variants that were already rejected.
- **Fix:** call `model.train()` at the start of `train_fold`, then `encoder.eval()` only when the encoder is frozen.
- **Confidence:** high (code path).

### C6. The whole-well model trains on 40 s of each recording but is scored on 300 s

- **Where:** `finetune_kcl.py:311-312`, `pairs_kcl.py:148-156`, `mossink_disease.py:229-231` (8 random 5 s windows per recording per step). Scoring uses all 60 windows (`predict_wells`, `score_recordings`, `grid_picks`).
- **What:** each training example is a 40 s view. Accuracy rises with recording length (eval report: 30 s → 5 min adds +0.08). So training targets come from views much noisier than the test views.
  - Softmax attention over windows is a weighted mean. It keeps the *share* of active windows only if the weights stay even, and never their number.
- **Fix:**
  - With the encoder cache, use all offset-0 windows of each recording per step (or at least 30). This is cheap, because only the pooling runs.
  - Add mean pooling and log(1 + number of non-empty windows) next to attention pooling.
- **Effect:** small (+0.00 to +0.01). **Confidence:** medium.

### C7. C = 0.1 everywhere, with no recorded choice; the logistic regressions are underconfident

- **Where:** `scripts/kcl_baseline.py:71`, `src/training/pairs_kcl.py:199`, `src/training/mossink_disease.py:192` (see also `leakage_audit.md` F8).
- **What:**
  - The pair model adds each difference twice (both orders, no intercept), which doubles the data term. So C = 0.1 there is half as strong a penalty as C = 0.1 in the age model.
  - On development, logistic regression says 64% and is right 77% of the time (`eval_report.md`, 6b). That fits heavy shrinkage.
- **Fix:**
  - Pick C from a small grid, set in advance, by inner leave-one-plate-out inside the training batch (Mossink: leave-one-line-out inside the training lines).
  - Fit a temperature on inner out-of-fold pairs.
- **Effect:** accuracy about 0 (the learning curve is nearly flat). Calibration on KCL improves. Temperature scaling doesn't change which pairs are most confident, so the coverage curves stay the same.
- **Confidence:** medium.

### C8. Mossink training weights balance classes by well, not by line

- **Where:** `mossink_disease.py:190-192` (`class_weight="balanced"`) and `224-229` (class-balanced sampling).
- **What:**
  - Control5 (55 wells) and Control6 (58) make up about 43% of control wells.
  - MELAS1 has 21 of the 29 MELAS wells. When MELAS1 is held out, MELAS is learned from MELAS2's 8 wells.
  - The test unit is a new line, but the loss rewards learning the quirks of large lines.
- **Fix:** weight each well by 1 / (wells in its line), then balance classes.
- **Effect:** small, and below the noise level of 14 lines. **Confidence:** medium.

### C9. Synchrony is a correlation of 100 ms counts, which depends on rate

- **Where:** `kcl.py:213-218`.
- **What:** correlations of binned counts depend on firing rate and bin width. The spike time tiling coefficient (STTC; Cutts & Eglen 2014) was built to reduce that confound. MEA-NAP uses it for its edges.
  - In fell pairs, synchrony is the only one of the 9 features that still leans the right way (+0.27). So a less rate-bound version is the natural candidate for fell pairs and for other labs.
- **Fix:** add a mean STTC over active-electrode pairs, with Δt fixed in advance (Elephant has an implementation).
- **Effect:** unknown, probably small. **Confidence:** medium.

### Checked and fine

- **Binning:** 10 ms bins and the 255 cap never bind (at most 6 spikes per bin).
- **Burst runs:** `burst_fraction` run indexing is correct (start and end spike indices).
- **Pair loss and labels:** the loss is BCE on the score difference, with random order and the label "second is older".
  - Zero-spike pairs give identical embeddings, so their loss is constant (log 2, zero gradient). That is harmless.
- **Sigmoid(score difference) as a probability:** valid for both the BCE-trained networks and logistic regression, because the margin is the logit they were trained on. The ECE code is correct (`pairs_ensemble.py:334-345`).
- **Ties:** counted as 0.5 everywhere. Exact ties happen only for identical inputs. The resulting ceiling is 0.936 on development.
- **Window and piece averaging:**
  - The whole-well models score all offset-0 windows.
  - The cross-lab score is the mean of per-piece scores, which is fine for linear and score-based methods.
  - Positions are centred per window, so 001872's shifted grids don't matter.
- **No leakage paths:** feature scaling and class weights are fitted inside folds, and frozen encoders stay in eval mode in `pairs_kcl` and `mossink_disease` (as the leakage audit found).
- **Mossink recording length:** recordings last 300, 600 or 1200 s. The rate and network-burst features are per second or per minute, so length doesn't bias them.

---

## 3. Ranked ideas per task

### 3.0 How to test any of these honestly (read first)

- **Every reserved test set is spent.** KCL batch 3, Mossink Control10/KS4/MELAS3 and DANDI:001872 have each been used once.
  - Every new idea is judged on development data only and labelled **exploratory**.
  - Re-scoring a spent test set is allowed only as a clearly labelled post-hoc look. It is never evidence that an idea works.
- **The project's rules apply:** write the plan in `docs/experiments.md` before running, use 3 seeds for networks, compare with the bar on the same wells and pairs, and count configurations. KCL has 21 so far, Mossink 4.
  - Keep it to **at most 3 new configurations per task**, with one primary declared in advance. With many tries, one wins by luck (Cawley & Talbot 2010).
- **Choose every setting inside the training fold only.** This covers C, temperature, burst-detector thresholds, the ε in a log transform, and Δt for STTC.
  - KCL: inner leave-one-plate-out within the training batch, which mimics the outer "unseen plate".
  - Mossink: inner leave-one-line-out.
  - Or fix the setting from the literature before running.
- **Error bars to beat:**
  - KCL pairs: paired well bootstrap, about ±0.015.
  - KCL exact day: about ±0.03.
  - Mossink balanced accuracy: about ±0.1. The 2 MELAS development lines allow only 3 distinct MELAS resamples.
  - Varoquaux (2018): with about 100 samples, cross-validated accuracy is uncertain by about ±10%.
  - Gains smaller than these are noise. Say so.
- **KCL pairs: always report rose, fell and tied pairs, and per plate.** A real gain must come from the fell pairs without losing the rose pairs.
- **Trujillo is fixed** (`docs/experiments.md`, 2026-11-23).
  - No new idea may be scored on it before its pre-registered run. After that, any new method on Trujillo is post hoc.
  - For an honest new-lab check of a new idea, freeze the idea, then declare a test on a fresh set before opening it. The best candidate is MEA-NAP NGN2 neurons (Harvard Dataverse, 15 Axion wells at DIV 14/21/28/35; `dataset_search.md`).
- **GPU:** the feature ideas run on CPU in minutes. Ask Guri before any GPU use.

### 3.1 KCL paired ("which recording is older?")

| # | Idea | Why (evidence) | Expected gain (honest) | Effort | How to test on development data |
|---|---|---|---|---|---|
| P1 | **Features less tied to rate:** mean STTC (C9); adaptive burst measures (logISI or MaxInterval, C1); log-count rate features and "electrodes with ≥ 1 spike" (C3); an active flag (C4) | Fell pairs hold about 57% of remaining errors, and the networks score 0.42-0.45 on them. Among the 9 features, only synchrony leans right there (+0.27). The same failure explains batch-3 KOLF and 001872's post-peak reversal. | +0.00 to +0.02 overall; the target is fell pairs above 0.45 with rose pairs held. Probably noise level. | CPU; about 150-200 lines plus tests; features for 576 recordings in minutes; each fit takes seconds | Pair logistic regression on the 9 features vs the new set (one primary set, declared in advance). Same leave-one-batch-out folds. Paired well bootstrap. Rose/fell/tied and per-plate tables. |
| P2 | **Activity input with no floor for the network** (C2) | 89% of electrode recordings sit at the floor. Variant 18 on both-silent pairs (0.596) is no better than counting spikes (0.602). | Variant 18: +0.00 to +0.01. Variant 19: about 0. | Small code change at the head level, so the cache is reused; about 30 s per cached run on GPU, CPU time unknown | Variant 18 vs 18 + input, 3 seeds, cached, against the cached configuration-21 runs (same 1 s window grid) |
| P3 | **Train on all windows per recording, plus mean and count pooling** (C6) | Training sees 40 s, test sees 300 s. Length is worth +0.08 at test. | +0.00 to +0.01 | Small; cached | As P2 |
| P4 | **Electrode-matched pair features:** share of electrodes whose count rose; electrodes that became active | Each well is the same 16 electrodes on every day, but the features ignore which electrode is which. | Unknown, probably ≤ +0.01. It also breaks the "one score per recording" design used by the cross-lab protocols and the app. | CPU, small | Pair logistic regression with these added to the 9 feature differences; rose/fell/tied tables |
| P5 | **Stacking:** out-of-fold network score plus the 9 features in one logistic regression (nested cross-fitting inside the training batch) | Suggested in the log (2026-10-04). Variant 19 is +0.004 over the bar and variant 20 +0.002, so the two carry little separate information. | ≤ +0.005, noise | 2 inner runs × 2 folds × 3 seeds, cached; minutes on GPU | Same folds; the stacker's C chosen inside the training batch |
| P6 | **Inner-CV C and temperature** (C7) | C is undocumented; logistic regression is underconfident (64% stated vs 77% right) | Accuracy ±0. ECE on development likely improves from 0.056. | CPU, seconds | Report pair accuracy and ECE together |
| P7 | **Extra training pairs from day-37 vehicle wells**, if present | Day pair 22/29 is the hardest (0.64-0.67). This adds late-stage pairs. | Noise (the learning curve is flat) | CPU, small. First check that vehicle wells exist with no drug. | Train with them; test on the usual day 6-29 pairs only |

### 3.2 KCL single-recording age (days 6/15/22/29)

Ceiling first:
- Between wells, day 15 vs 22 separates with an AUC of only 0.58.
- 37-42% of day-15/22 recordings are silent.
- Plate-day drops (section 1b) affect single recordings too.

My advice is to **stop investing here** beyond the cheap feature fixes.

| # | Idea | Why | Expected gain | Effort | Test |
|---|---|---|---|---|---|
| A1 | Log-count rate features, "electrodes with ≥ 1 spike", and an active flag (C3, C4) | Day 6 (median 1 spike) and day 15 (median 62) look almost the same under log1p(Hz) | +0.00 to +0.02 exact day | CPU, seconds | `kcl_baseline.py` logistic regression on the 9 features vs the new set; same folds; per-day recall |
| A2 | Inner-CV C | Hygiene | Noise | CPU | Same |
| A3 | Activity input with no floor for the whole-well model (C2) | As P2 | Noise to +0.01 | Cached, small | 3 seeds against `well_frozen` |

Not a single-recording gain: assigning days by ranking a well's own 4 recordings would score far higher. But it answers a different question, and has to be reported separately, never as single-recording accuracy.

### 3.3 Cross-lab transfer (another lab's organoids)

Honest framing: the failure on DANDI:001872 is a **concept shift**. After about day 57, activity falls with age, so "more activity = older" reverses there. No development data contains a culture past its activity peak, so **no cross-lab idea can be shown to work on development data.** The closest stand-in is the KCL fell pairs: the same failure, though they may be recording-day drops rather than post-peak biology.

| # | Idea | Why | Expected gain | Effort | Test |
|---|---|---|---|---|---|
| X1 | **Use KCL fell pairs as a development stand-in for robustness:** any method meant for other labs must at least not sit below 0.5 there | Every KCL model scores 0.42-0.45 there, the same failure as 001872's post-peak pairs (bar 0.417, variant 19 0.403) | None on its own; it is a screening test | Free (analysis) | Report it for every new method |
| X2 | **Features less tied to rate** (P1) | The only family with any development evidence of holding when activity falls (synchrony +0.27) | Unknown for other labs | As P1 | X1 on development; then a fresh, pre-declared new-lab test (MEA-NAP NGN2). Not Trujillo before its own run. |
| X3 | **Train on a second lab whose cultures span the activity peak**, e.g. 001872 as training data, and test on a fresh lab | The only route that addresses a concept shift: the model sees both directions | Possibly real, but unknown | Large: new rules, retraining, a fresh test set | Rules frozen before opening the fresh set (MEA-NAP NGN2 or the rodent G2C set) |
| X4 | **Abstain on recordings outside KCL's range** (feature distance, or a well's activity falling over time) | On 001872 the most confident 30% of pairs are right only 0.12-0.26, so confidence-based abstention backfires there | Raises accuracy on the pairs it answers only if the out-of-range check is good; answers fewer pairs | CPU, small | Fit the out-of-range rule on KCL development only; for its effect on another lab, see X2's fresh test |

### 3.4 Mossink disease (control / KS / MELAS, unseen lines)

| # | Idea | Why | Expected gain | Effort | Test |
|---|---|---|---|---|---|
| M1 | **Proper network-burst detection plus the literature's measures** (C1): PRS, single-channel burst duration, network burst rate, network burst duration, NIBI CV | Our network-burst count is at chance (MELAS 9.3/min vs 8.7 shuffled; paper 0.29). Mossink et al. separate the three groups with PRS, burst duration and network burst rate. Burst duration and PRS move in opposite directions in KS and MELAS, while our 9 features sit on one "less active" axis. | Plausibly +0.05 to +0.15 development balanced accuracy. Visible only if KS3 or MELAS2, which every method gets wrong, flips. | CPU; about 200 lines plus tests on synthetic trains; minutes to run | Logistic regression: 9 features vs 9 + 5 (declare the primary). Leave-one-line-out over 14 lines; line-within-class bootstrap; per-line calls; KS vs MELAS accuracy among disease wells as a secondary. **Disclose that the idea came after seeing the final-test swap.** |
| M2 | **Two-stage model:** control vs disease on the current features, then KS vs MELAS on the M1 measures; **line-balanced weights** (C8) | Control vs disease already transfers (development AUC 0.69-0.73); KS vs MELAS is the weak part | Small to moderate, on top of M1 | CPU, small | As M1; declare one primary combination |
| M3 | **Leave-one-donor-out** as a second development split: KS3 with Control9, MELAS1 with Control2, MELAS2 with Control4 held out together | 5 of 7 patient lines have a clone of the same person among the controls, with the opposite label (`kleefstra_melas_notes.md`) | Not an accuracy gain. It removes a known bias; scores may move either way. | Tiny | Report next to leave-one-line-out for every method |
| M4 | **A network for this task: only after M1** | The network ties logistic regression (0.628 vs 0.644); network + features was worse (0.564). A clean encoder would need re-pretraining without any reserved line in training *or* validation. | Low | GPU hours | Not recommended now |

### 3.5 Stimulation

Detection is already solved by counting spikes (AUC 0.94-0.98, development only). One small, real improvement: the response rule's false alarms (7-8% against a nominal 1%) come from the Poisson null, because spontaneous activity is burstier than Poisson.

Fix: test each pulse against an **empirical null**, the recording's own spontaneous windows, or a negative binomial fitted to them. This is a new rule, so it is a new configuration. Test it on BO2/BO14: the false-alarm rate should approach the nominal level, with the hit rate reported next to it. CPU only; AUC doesn't change.

---

## 4. Ideas considered and rejected

- **Lower spike threshold or re-detection on KCL:** Axion's detector finds extra spikes in 86 of our 110 zero-spike pairs, but they predict age at 0.48 (chance). The raw KCL files are deleted (138 GB to re-download).
- **Plate or batch normalization for pairs:** within-well differences already remove additive plate offsets. Normalizing per plate-day removes age itself, because all wells on a plate-day share the age.
- **Per-plate normalization across days for single-recording age:** it works only when a plate is recorded at every age, so it changes the task. Report it separately if at all.
- **Domain adaptation (DANN, CORAL) for 001872:** the age-activity relation reverses there. Matching feature distributions can't flip a sign and can hurt when the label distributions differ (Zhao et al. 2019).
- **Per-recording or per-organoid z-scoring for another lab:** each feature keeps its direction, so a reversed trend stays reversed.
- **Test-time averaging over electrode subsets on KCL:** the median well has 0-2 active electrodes, so dropping electrodes removes signal. Electrode-dropout augmentation already changed nothing.
- **Listwise ranking loss over a well's 4 recordings:** per-recording scores are already transitive, there is no overfitting, and the learning curve is nearly flat. Noise level.
- **More capacity, full fine-tuning, ordinal head, augmentation:** already tried; worse or no change (`experiments.md`).
- **Random forest or gradient boosting on the features:** already 0.36-0.39 vs 0.43 for single-recording age, and 0.35 on Mossink.
- **Temperature scaling as an accuracy fix:** it changes the stated confidence only. In another lab the ordering itself is wrong.
- **A cell-line-aware single-recording model:** silent recordings stay at chance whatever the line, and it can't transfer to new lines or labs.
- **An isogenic paired disease model (patient minus own control):** only 3 such pairs in development, so it can't be tested.
- **Normalizing Mossink wells to same-plate controls:** the KS1-3 plates have no control wells.
- **Using KCL batch 3, Mossink's reserved lines or 001872 to choose between new ideas:** all three are spent.

---

## 5. Sources

Project files read: `README.md`, `NOTES.md`, `docs/experiments.md`, `docs/eval_report.md`, `docs/TASKS.md`, `docs/review/leakage_audit.md`, `docs/review/kleefstra_melas_notes.md`, `docs/review/dataset_search.md`, and the code listed in each finding.

1. Mossink B, et al. Human neuronal networks on micro-electrode arrays are a highly robust tool to study disease-specific genotype-phenotype correlations in vitro. *Stem Cell Reports* 2021;16:2182-2196. [doi:10.1016/j.stemcr.2021.07.001](https://doi.org/10.1016/j.stemcr.2021.07.001) ([PMC8452490](https://pmc.ncbi.nlm.nih.gov/articles/PMC8452490/)).
   - PRS, BD and NBR are used for the 3D group plot.
   - MEA batch explains 69% of the variance; astrocyte batch explains 32%.
   - The exact detector settings are in the supplement.
2. Frega M, et al. Neuronal network dysfunction in a model for Kleefstra syndrome mediated by enhanced NMDAR signaling. *Nat Commun* 2019;10:4928. [doi:10.1038/s41467-019-12947-3](https://doi.org/10.1038/s41467-019-12947-3) ([PMC6821803](https://pmc.ncbi.nlm.nih.gov/articles/PMC6821803/)). Single-channel bursts come from a log-ISI histogram; a network burst is "a burst that occurs in >80% of the network active channels".
3. Pasquale V, Martinoia S, Chiappalone M. A self-adapting approach for the detection of bursts and network bursts in neuronal cultures. *J Comput Neurosci* 2010;29:213-229. [doi:10.1007/s10827-009-0175-1](https://doi.org/10.1007/s10827-009-0175-1).
4. Cotterill E, et al. A comparison of computational methods for detecting bursts in neuronal spike trains and their application to human stem cell-derived neuronal networks. *J Neurophysiol* 2016;116:306-321. [doi:10.1152/jn.00093.2016](https://doi.org/10.1152/jn.00093.2016) ([PMC4969396](https://pmc.ncbi.nlm.nih.gov/articles/PMC4969396/)). MaxInterval and logISI did best overall.
5. Bakkum DJ, et al. Parameters for burst detection. *Front Comput Neurosci* 2014;7:193. [doi:10.3389/fncom.2013.00193](https://doi.org/10.3389/fncom.2013.00193) ([PMC3915237](https://pmc.ncbi.nlm.nih.gov/articles/PMC3915237/)). ISI_N; its threshold adapts to each recording.
6. Välkki IA, et al. Network-wide adaptive burst detection depicts neuronal activity with improved accuracy. *Front Comput Neurosci* 2017;11:40. [doi:10.3389/fncom.2017.00040](https://doi.org/10.3389/fncom.2017.00040). Designed for developing networks whose activity varies a lot.
7. Sit TPH, et al. MEA-NAP: a flexible network analysis pipeline for neuronal 2D and 3D organoid multielectrode recordings. *Cell Rep Methods* 2024;4:100901. [doi:10.1016/j.crmeth.2024.100901](https://doi.org/10.1016/j.crmeth.2024.100901). Methods page: [analysis-pipeline.readthedocs.io](https://analysis-pipeline.readthedocs.io/en/stable/meanap-methods.html). Bakkum network bursts (N = 10), STTC edges tested against circularly shifted trains.
8. Cutts CS, Eglen SJ. Detecting pairwise correlations in spike trains: an objective comparison of methods and application to the study of retinal waves. *J Neurosci* 2014;34:14288-14303. [doi:10.1523/JNEUROSCI.2767-14.2014](https://doi.org/10.1523/JNEUROSCI.2767-14.2014) ([PMC4205553](https://pmc.ncbi.nlm.nih.gov/articles/PMC4205553/)). Implementation: [Elephant STTC](https://elephant.readthedocs.io/en/v0.9.0/reference/toctree/spike_train_correlation/elephant.spike_train_correlation.spike_time_tiling_coefficient.html).
9. Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. *NeuroImage* 2018;180:68-77. [doi:10.1016/j.neuroimage.2017.06.061](https://doi.org/10.1016/j.neuroimage.2017.06.061) ([arXiv:1706.07581](https://arxiv.org/abs/1706.07581)).
10. Zhao H, Tachet des Combes R, Zhang K, Gordon GJ. On learning invariant representations for domain adaptation. ICML 2019. [arXiv:1901.09453](https://arxiv.org/abs/1901.09453).
11. Cawley GC, Talbot NLC. On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR* 2010;11:2079-2107. [jmlr.org](https://www.jmlr.org/papers/v11/cawley10a.html).
12. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599). Temperature scaling.
13. Wolpert DH. Stacked generalization. *Neural Networks* 1992;5:241-259. [doi:10.1016/S0893-6080(05)80023-1](https://doi.org/10.1016/S0893-6080(05)80023-1).
14. Pavlinek A, et al. (KCL dataset paper), bioRxiv [doi:10.1101/2025.03.24.644896](https://doi.org/10.1101/2025.03.24.644896). From the abstract: batch and donor line drive variability; network activity increases over time.
15. MEA-NAP NGN2 neurons (a candidate fresh age test), Harvard Dataverse [doi:10.7910/DVN/Z14LWA](https://doi.org/10.7910/DVN/Z14LWA). Details in `docs/review/dataset_search.md`.
