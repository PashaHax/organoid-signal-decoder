# Leakage and correctness audit

Date: 2026-11-23. Scope: KCL age (single recording and paired), pretraining, cross-lab test on DANDI:001872, Mossink disease classification, stimulation benchmark.

Method: read every code path listed in the brief, then checked data and saved outputs on CPU. I inspected checkpoint metadata, the spike manifest, label tables and saved result files. I recomputed the reported final-test numbers from saved per-recording scores. I did not train, tune or run any model, and changed no project file except this report.

## 1. Summary

**No leakage that changes a reported result was found.** Every final-test path trains only on development data and scores only reserved data. Every encoder's pretraining set excludes its fold's test data, KCL batch 3, DANDI:001872, DANDI:001336 and SO1. I checked this from the training-subject lists saved inside the checkpoints. Scalers, class weights and feature scaling are fitted inside the training folds. All final-test numbers I could recompute match the docs exactly: KCL paired, KCL age, cross-lab and Mossink.

Two data problems do change Mossink numbers, but neither is leakage:
- Half of the reserved KS4 line comes from an undocumented "noBDNF" culture condition.
- Two more Control2/MELAS1 duplicate wells were missed by the byte-identical filter.

Neither problem reverses a stated conclusion. The remaining findings are about wording and protocol: what the numbers can claim, rather than whether they are right.

## 2. Findings (most severe first)

### F1. Mossink final test: 6 of KS4's 12 wells are a "noBDNF" culture condition (undocumented)

- **Where:** `data/processed/spikes/manifest.csv`, subjects `KS4_MEA31_{C4,C5,C6,D4,D5,D6}_noBDNF`. `src/data/mossink.py:48-58` keeps the suffix in the well name. `src/training/mossink_disease.py:132-133` (`line_of`) takes the first token, so these wells count as ordinary KS4.
- **What happens:** KS4 is a reserved final-test line. Half its wells were recorded under a different condition (no BDNF in the medium, going by the folder name). No development line has wells like this. No doc mentions BDNF.
- **Effect on reported numbers:** I recomputed the saved final predictions without these 6 wells (no model was run):

  | | reported BA | BA without noBDNF | reported AUC | AUC without noBDNF |
  |---|---|---|---|---|
  | logistic regression | 0.271 | 0.327 | 0.916 | 0.891 |
  | network, seeds 0/1/2 | 0.377 / 0.350 / 0.377 | 0.405 / 0.405 / 0.405 | 0.938 / 0.981 / 0.950 | 0.928 / 0.982 / 0.946 |

  Logistic regression votes MELAS for all 6 noBDNF wells. The network votes MELAS for 4-5 of them.
- **Effect on the conclusions:** the "KS4 is called MELAS" finding still holds on the 6 standard wells (3 MELAS, 2 KS, 1 control, every method). It is weaker than reported, though. The three-class final score is about 0.03-0.06 low because of these wells.
- **Confidence:** CONFIRMED (manifest, plus the saved `data/processed/mossink/results/mossink_*_final_*.json`).
- **Fix:** document the condition in `data/datasets.md` and `docs/experiments.md`. Report the final result both with and without the noBDNF wells. Label the second version as a post-hoc check, and keep the original numbers as the headline.

### F2. Mossink: two more Control2/MELAS1 duplicate wells survive the duplicate filter

- **Where:** `src/training/mossink_disease.py:143-155` drops copies only when `content_hash` is identical.
- **What happens:** `Control2_MEA3_B6` / `MELAS1_MEA3_B6` and `Control2_MEA5_D2` / `MELAS1_MEA5_D2` are the same recording. 11 of 12 electrodes are identical spike for spike. On the 12th electrode, the MELAS1 copy has extra spikes (764 vs 363, and 1084 vs 1015). So 11 wells are duplicated, not 9. A spike-time overlap scan of all Mossink and KCL recordings found no other near-duplicates.
- **Effect:** both copies are development wells with opposite labels.
  - When Control2 is held out, its copies sit in training labelled MELAS, and the reverse when MELAS1 is held out. The network copies the training copy's label: Control2 wells are predicted MELAS, MELAS1 wells are predicted control.
  - This *lowers* development scores. Dropping these 4 wells from the saved predictions gives logistic regression 0.644 → 0.640 and network 0.628 → about 0.640 (seeds 0.652 / 0.641 / 0.628).
  - The "network ties the bar" conclusion stands. The gap moves from -0.016 to about 0.
  - The final models trained on both copies, which adds a little label noise. It does not affect the reserved lines directly.
  - The network copying a near-duplicate's label is a warning sign. If near-duplicates ever crossed a train/test split, they would inflate scores.
- **Confidence:** CONFIRMED.
- **Fix:** also drop wells whose (MEA, well) position appears under two lines, or use a spike-overlap check. Update "9 wells" to 11 in `NOTES.md`, `data/datasets.md` and `docs/experiments.md`.

### F3. Mossink final AUC (0.92-0.96) is effectively one control line against two disease lines

- **Where:** `src/training/mossink_disease.py:271-272` pools wells for the ROC AUC. The final test has 36 wells from 3 lines.
- **What happens:** with one control line, the final AUC mostly measures whether Control10 looks more "control-like" than KS4 and MELAS3. It cannot separate a disease effect from line or plate quirks. The development AUC over 14 lines is much lower: 0.685 for logistic regression, 0.711-0.726 for the network.
- **Affected claim:** README and TASKS say "patient lines are told apart from controls (final test AUC 0.92-0.96)". Development is the better estimate of how well this generalizes. The plate check (Control10 and KS4 share MEA30) helps a little. KS1-3 were recorded on plates with no controls (a known confound), which can also inflate the development KS scores.
- **Confidence:** CONFIRMED (arithmetic). The impact is a matter of interpretation.
- **Fix:** give the development AUC as the main estimate. Describe the final AUC as a check on 3 lines (n = 1 control line).

### F4. The "never pretrain on reserved lines" rule is broken by the multi-dataset encoders (no reported number affected)

- **Where:** `docs/TASKS.md` rule 4. `src/training/pretrain.py:35, 39-45`. `checkpoints/enc_multi_excl1.pt`, `enc_multi_excl2.pt`, `enc_multi_exclfinal.pt`.
- **What happens:** all three encoders were pretrained on MELAS3. Control10 and KS4 were their validation lines, and validation picks the saved checkpoint. These encoders feed the KCL models, the cross-lab test and the stimulation network. The Mossink task used `checkpoints/spike_encoder.pt` (001603 only, 19 HO/MO subjects). That checkpoint appears in all 14 Mossink result files and in the commands in `dev_run.log` and `final_run.log`. `docs/experiments.md` (2026-11-18) states this correctly.
- **Effect:** none on current numbers. Anyone who later uses `enc_multi_exclfinal.pt` for a Mossink task (for example in the app) would leak the reserved lines.
- **Confidence:** CONFIRMED (checkpoint `train_subjects`).
- **Fix:** add a note to TASKS rule 4 and to the model card. Keep the Mossink task tied to `spike_encoder.pt`.

### F5. KCL batch 3 was used in baseline runs before it was reserved

- **Where:** git history on 2026-10-01. Commit `d624f7e` (13:36) records random-forest baselines run leave-one-batch-out over all 3 batches (840 wells), for both cell line and age. Commit `8a72217` (14:37) switched the main task to age. Commit `28eeb81` (14:58) reserved batch 3.
- **What happens:** batch 3 was a test fold in those first baseline runs. The choice of age as the main task was made after seeing them. The 9 features were defined on 2026-09-30 (`161ce2c`) and never changed afterwards (`git log` of `src/data/kcl.py`). No network, paired model or pretraining touched batch 3 before the final test.
- **Effect:** about none on the final numbers. The task choice applies to every method equally. "Never used before" (README, "Final test, KCL batch 3") overstates it a little.
- **Confidence:** CONFIRMED.
- **Fix:** change the wording to "reserved before any network result; earlier random-forest baselines on all 3 batches informed the choice of task".

### F6. The paired-model success rule that was reported differs from the pre-registered one

- **Where:** pre-registered on 2026-10-06 (`docs/TASKS.md` at commit `fe7c5db`, task 15): "variant 18 beats the bar by more than its own spread across seeds; variant 19 above the bar counts only as network + features". Reported verdicts use per-seed 95% well-bootstrap intervals (`src/training/pairs_ensemble.py:141-153`; `data/processed/kcl/results/final_vs_bar.json`). That rule was declared for variant 20 on 10-07 and applied to variants 18 and 19 on development data and after the final run. This is disclosed.
- **Effect:** the numbers are correct. I recomputed all per-seed differences and intervals from saved scores, and they match. The verdict for variant 18 depends on the rule:
  - On batch 3 it scores +0.030 over the bar. The seed SD is 0.020 and the range is 0.048.
  - Under the original rule with SD as "spread", variant 18 would count as beating the bar. Under the reported rule, only 1 of 3 seeds does.
  - So the reported verdict is the more conservative one.
- **Confidence:** CONFIRMED.
- **Fix:** state both rules and say which one is the headline.

### F7. KCL final-test intervals resample wells, so they don't cover batch-to-batch variation

- **Where:** `src/training/pairs_ensemble.py:141-153`.
- **What happens:** the 72 wells come from 3 plates and 3 cell lines (KOLF has 216 of the 360 pairs). Resampling wells gives uncertainty for these plates, not for a new batch.
- **Check done:** variant 19's gain over the bar shows up on every plate and line (seed 0 to seed 2):
  - KOLF: 0.56-0.61 vs 0.51
  - 272XX: 0.76-0.79 vs 0.72
  - 59XY: 0.93-0.94 vs 0.93
  - AP41: 0.54-0.59 vs 0.49; AP42: 0.58-0.65 vs 0.54; AP8: 0.85-0.87 vs 0.83

  So the gain is not driven by one cluster.
- **Confidence:** CONFIRMED (from saved scores). This is an interpretation issue, not a bug.
- **Fix:** add one sentence on what the interval covers, and add the per-plate table.

### F8. The source of C = 0.1 is undocumented (every logistic regression uses it)

- **Where:** `scripts/kcl_baseline.py:70-71`, `src/training/pairs_kcl.py:199`, `src/training/mossink_disease.py:190-192`. It was added in `b32ebf5` together with the first development result for logistic regression.
- **Effect:** if C was picked by looking at the development folds, the development bar (0.429, and 0.775 paired) is slightly optimistic. That works against the networks, not for them. C was fixed before every final test, so no final number is affected.
- **Confidence:** SUSPECTED (no record either way).
- **Fix:** state how C was chosen, or pick it by inner cross-validation on the training batch only.

### F9. Stimulation AUCs are development-only, on organoids used to design the pipeline

- **Where:** `scripts/stim_benchmark.py`. NOTES "Verified findings": the artifact blank and the 50-500 ms window were checked on BO2 and BO14.
- **What happens:** the AUCs of 0.94-0.98 come from leave-organoid-out on BO2 and BO14. These two organoids also shaped the preprocessing. There is no held-out score, because SO1 has no stimulus channel. The code itself is clean (see section 3).
- **Effect:** the numbers are fine as development numbers. The README sentence "ROC AUC 0.94-0.98 across organoids" does not say they are development-only.
- **Confidence:** CONFIRMED.
- **Fix:** add "development, no held-out test" next to the number.

### F10. Minor and informational

- **Mossink MEA38 positions under two lines:** wells A5, A6 and B6 appear under both Control1 and Control7 with different content (0.5% spike overlap). One well can't hold two lines, so this is probably a folder-label or plate-number quirk. Both are controls, so any development effect is tiny. SUSPECTED.
- **Coarse Mossink bootstrap:** the development line bootstrap has only 2 MELAS lines, so the MELAS class has just 3 distinct resamples (`mossink_disease.py:279-296`). The intervals are coarse. The "tie" conclusion is unaffected.
- **Development paired results not on this laptop:** I could not re-verify the development paired numbers (0.775 / 0.774 / 0.779 / 0.777). The `pairs_*_dev_*.json` files are not in `data/processed/kcl/results/full/` on this laptop (probably on the Mac). The cached check files are here, and their numbers match the log (0.772 / 0.778).
- **Deterministic baselines shown as 3 seeds:** logistic regression and gradient boosting rows say "3 seeds ± 0.000". They are deterministic, so this is one run repeated. Cosmetic.

## 3. Checked and clean

**KCL splits and labels**
- **Same well always in one fold:** subject = plate + well (`scripts/build_kcl_cache.py`, `convert`). Each of the 264 KCL subjects carries exactly one batch label across all 1152 recordings (checked). Folds are by batch (`src/data/kcl.py:164-175`), so all of a well's recordings stay together, as documented.
- **Paired training never crosses folds:** pairs are built only inside the training indices (`src/training/pairs_kcl.py:61-72, 313-314`). Test pairs are within-well, so they are within-fold too.
- **Labels are correct:** for all 840 selected recordings, the day parsed from the file name and the batch from `metadata.csv` match the authors' published table (0 mismatches). Cell lines match too, with KOLF2.1J merged into KOLF. No off-by-one.
- **AP42 day-29 exclusion is correct:** these recordings are 7 days after treatment (`metadata.csv`, `treatment_timepoint` = "7days"). That is why batch 3 has 48 day-29 recordings.
- **Shared plates (AP2/AP4) don't inflate development:** in saved development predictions, wells on shared plates are not easier. Whole-well frozen model: 0.408 vs 0.409 exact day. Cached paired runs: 0.731 vs 0.79-0.80.

**KCL final test**
- **Isolation:** `select_wells` drops batch 3 unless `--final-test` (`kcl.py:161`). Asserts in `pairs_kcl.py:286-287`, `cross_lab.py:190`, `kcl_baseline.py:136` and `kcl_ensemble.py:66`.
- **Only batch 3 is scored:** every `*_final_*.json` in `results/full/` scores only the 264 batch-3 recordings (AP8, AP41, AP42).
- **Final paired numbers recomputed from saved scores:** bar 0.636; variant 18 0.661 / 0.644 / 0.692; variant 19 0.681 / 0.683 / 0.706; variant 20 0.658. The per-seed differences and intervals match `final_vs_bar.json` and `docs/experiments.md`.
- **Correct encoder used:** the step-4 log shows the default `enc_multi_excl{batch}.pt`, so the final run used `enc_multi_exclfinal.pt`.
- **Step-6 bug fixed:** the scoring fix is in place (`kcl_baseline.py:77-99`). The final baseline files have `n_wells` = 264, and the invalid files sit outside `results/full/`.

**Fitting inside folds**
- **Scalers:** sklearn pipelines fit the scaler and imputer inside each fold (`kcl_baseline.py:70-74`, `mossink_disease.py:189-196`, `stim_benchmark.py:190-191`).
- **Network feature scaling:** fitted on training wells only (`finetune_kcl.py:149-152, 292-293`; `pairs_kcl.py:134-136`; `mossink_disease.py:217-218`). The pair logistic regression's SD comes from the training pairs (`pairs_kcl.py:195-200`).
- **Class weights and class-balanced sampling:** from training labels only (`finetune_kcl.py:300-308`, `mossink_disease.py:224-229`).
- **No early stopping on test data:** downstream runs use a fixed 2000 steps. Pretraining picks its checkpoint on validation subjects only (`pretrain.py:39-45, 164-172`).
- **Per-recording rate normalization:** uses only that recording (`src/data/pretrain.py:51-52`).

**Encoders and pretraining** (checked against the checkpoints' own `train_subjects`, `datasets` and `kcl_batches_excluded`)

| checkpoint | pretraining data | test data it must not have seen |
|---|---|---|
| `spike_encoder.pt` | 19 subjects from 001603 only | no KCL, Mossink, 001336, 001872 |
| `enc_multi_excl1.pt` | KCL: 56 batch-2 subjects only | no batch 1 or 3 |
| `enc_multi_excl2.pt` | KCL: 64 batch-1 subjects only | no batch 2 or 3 |
| `enc_multi_exclfinal.pt` | KCL: batches 1-2 only | no batch 3 (no AP8/AP41/AP42) |

- None of the four encoders contains a 001336 or 001872 subject.
- KCL validation wells are chosen after the batch exclusion (`src/data/pretrain.py:68-81`), so they come from allowed batches only.

**Duplicates**
- **001603:** the duplicate uploads all stay within one subject, so they never cross the pretraining train/validation split.
- **KCL, 25 duplicate groups, none crossing a split:**
  - One group is 192 completely silent recordings, which share a hash because they have no spikes and carry no information.
  - 24 pairs are batch-3 AP42 day-29 wells and their chLTP "baseline_" copies. Both are batch 3, and the copies have no plate, so `select_wells` excludes them.
  - A spike-time near-duplicate scan found nothing else in KCL.
- **Mossink:** the 9 byte-identical wells are dropped, all copies (`mossink_disease.py:143-155`). See F2 for the 2 more.

**Mossink isolation**
- Reserved lines are absent from development (assert at `mossink_disease.py:370`). Final scores come only from the reserved lines (`:396-397`).
- Control6's two coatings count as one line (`line_of`).
- Development and final numbers recompute from the saved files: 0.644, 0.628, 0.271, 0.368, and the AUCs.

**Embedding cache**
- It lives in memory only. In `pairs_kcl.py:294-303` it is keyed by the checkpoint path, so `excl1` and `excl2` can't share an entry. In `mossink_disease.py:376-380` it is built once per process from one checkpoint.
- It is never written to disk, so a stale cache can't be reused after an encoder changes.
- It holds only frozen-encoder outputs (no labels). The KCL final test did not use it.

**Cross-lab (001872)**
- Ages are stripped on load (`cross_lab.py:78-82`) and read only in step 2, after the commit check (`:315-324`).
- The scores commit `fa1317c` comes before the results commit `f162046`.
- Training uses batches 1-2 only (`:189-191`).
- Recomputing from `docs/cross_lab_scores.json` and the manifest ages reproduces `docs/cross_lab_results.json` exactly. Headlines: 0.465 / 0.424 / 0.458 / 0.458 / 0.389, with the same intervals.
- The bootstrap resamples organoids, as the rules say.

**Stimulation**
- Splits are leave-organoid-out.
- The network's C is picked by inner leave-one-session-out on the training organoid only (`stim_benchmark.py:194-205`).
- The count and Poisson scores need no training. A spontaneous window's Poisson baseline excludes the window itself (`:166-171`).
- The encoder has no 001336 data.
- SO1 is only in `data/processed/spikes_heldout/`. It is not in the manifest, and `scripts/build_spike_cache.py:32, 72` guards against it.

**Metrics and seeds**
- Balanced accuracy is sklearn's.
- Pair accuracy counts each within-well pair once, with ties as 0.5 (`pairs_kcl.py:75-87`, `pairs_ensemble.py:122-138`, `cross_lab.py:262-276`).
- Probability columns match label order: sorted days for KCL; Mossink class indices 0/1/2 are used directly as columns.
- The Mossink AUC is computed on 1 − P(control).
- Bootstrap units: wells (KCL), organoids (001872), lines within class (Mossink). The single-line final case returns no interval (`mossink_disease.py:289-290`).
- Seeds are fixed per run. The frozen encoder stays in eval mode (`pairs_kcl.py:103-107`, `mossink_disease.py:208-210`). BatchNorm appears only in the CNN competitor, which is scored in eval mode.

**Variant 20**
- It standardizes scores within each test batch using test-score mean and SD, but no labels (`pairs_ensemble.py:98-106`). It is transductive but label-free, which is acceptable.
