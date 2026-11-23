# Numbers check: documents vs saved result files

_Checked 2026-11-23. Read-only: no files were edited, no models trained, no experiment scripts run. Python was used
only to read JSON/CSV files and do arithmetic (scripts in the session scratchpad, not in the repo)._

Sources used: `data/processed/kcl/results/` (`full/`, `analysis/`, `full_archive_20261004/`, `eval_report_final.json`,
`final_vs_bar.json`, `final_step*.log`, `cache_check.log`, `pretrain_final.log`, `thermal_guard.log`),
`docs/cross_lab_results.json`, `docs/cross_lab_scores.json`, `data/processed/mossink/results/*.json` and its
`dev_run.log` / `final_run.log`, `data/processed/stim/benchmark_*.json|log`, the spike manifests
(`data/processed/spikes/manifest.csv`, `data/processed/manifest_001872.csv`), the 001336 stream logs, and
constants in `src/api/`. `final_invalid_step6/` was read only to make sure no document cites it.

## 1. Summary

- **About 1,050 numbers examined** across the 11 documents, including accuracies, AUCs, intervals, SDs, seeds,
  and counts of wells, recordings, pairs, lines, sessions and pulses.
- **About 800 matched a source file.** This includes all 310 numbers in the two results tables of
  `docs/experiments.md` (31 rows, means and SDs), which were checked by script and match exactly at the documents'
  rounding. Every KCL batch 3, DANDI:001872, Mossink and stimulation headline number is correct.
- **About 230 have no source on this machine.** Most are the development results for the paired model (variants
  18-20), whose result files and `eval_report.json` were produced on the Mac. See section 3.
- **No document cites the invalid step-6 results** (`final_invalid_step6/`). The only mention is
  experiments.md:113, which correctly describes them as invalid (exact day 0.291-0.306, error 14.15-14.37 days, 18
  files).
- **20 issues found. None changes a headline result.**

| severity | count |
|---|---|
| wrong | 2 |
| stale | 6 |
| inconsistent | 3 |
| rounding | 2 |
| unsupported claim | 7 |

By importance: 4 are medium (items 1-4 below), 2 are low-medium (items 5-6), and the other 14 are low.

## 2. Mismatches (most serious first)

| # | doc file:line | what the doc says | what the source says | source (key path) | severity |
|---|---|---|---|---|---|
| 1 | docs/experiments.md:111; docs/cross_lab_test.md:172-176 | Confidence measures (accuracy vs coverage, calibration/ECE) were declared before the 001872 run and are "also reported in the final tests (KCL batch 3 and DANDI:001872)" | They exist for KCL batch 3 only (`eval_report_final.json` → `confidence`). `cross_lab_results.json` has no coverage or ECE entries, and `src/training/cross_lab.py` never computes them. No document reports them for 001872. | `docs/cross_lab_results.json` → `results.*` (keys listed: pair_accuracy, ci95, post_peak, active_pairs, by_day_pair, minus_bar...) | unsupported claim (medium): a declared secondary measure was never produced |
| 2 | docs/cross_lab_test.md:51-52 (rule 2) | Each 600 s recording is split into two 300 s halves, and a recording's score is the mean over its **40 pieces** | 5 of the 96 recordings were scored on **20 pieces**: the day-52 session (`..._ses-20260622T191721`) of wells 018, 020, 021, 022 and 023. Their duration is 599.98 s, and `cut()` keeps `int(duration // 300)` = 1 half. The deviation isn't disclosed in experiments.md:119. | `final_step10.log` (recordings 73, 81, 85, 89, 93: "20 pieces"); `manifest_001872.csv` (`duration_s` 599.98); `src/training/cross_lab.py:111` | unsupported claim (medium): undisclosed deviation from the frozen rules, probably small in effect |
| 3 | docs/experiments.md:141 | "every method gets KS2 and MELAS1 right"; "Control2 is called MELAS or KS by every method except the random forest"; the network "gets ... Control5 and Control7 right" | Random forest votes **control** for KS2 and MELAS1 in all 3 seeds. Network + features seed 1 votes control for MELAS1, and its seed 2 votes **control** for Control2. On Control7 the network is right in seeds 0-1 (exactly 0.50 of the wells) and votes Kleefstra in seed 2. | `mossink_rf_dev_seed*.json`, `mossink_net_features_dev_seed*.json`, `mossink_net_dev_seed2.json` → `by_line.<line>.voted` | unsupported claim (medium) |
| 4 | README.md:55; data/datasets.md:12 | Mossink: "18 lines", and in datasets.md "18 lines: 10 control, Kleefstra (KS1-4), MELAS (1-3)" | 10 + 4 + 3 = **17**. experiments.md:126 says 17 lines, as does datasets.md:12 itself ("17 lines in the files (Control 6 on two coatings)"). The final run loaded 17 lines and 372 wells. | `data/processed/mossink/final_run.log` ("372 wells, 17 lines") | inconsistent (medium) |
| 5 | README.md:69 | "Batch 3 is harder than development for every method." The sentence sits in the bullet that also covers single-recording age. | True for "which is older" (bar 0.775→0.636, variant 18 0.774→0.666, variant 19 0.779→0.690). **Not true for single-recording age**: random forest (Axion features) 0.385→0.442, random forest (ours) 0.388→0.428, gradient boosting (Axion features) 0.363→0.439, gradient boosting (ours) 0.389→0.408. Within-one improves for every method (0.66-0.77 → 0.81-0.86). experiments.md:116 limits the claim to the paired task correctly. | `full/baseline_age_*_{dev,final}_seed*.json` → `balanced_accuracy`, `within_one_step` | unsupported claim (low-medium): wording covers more than the data supports |
| 6 | NOTES.md:49, NOTES.md:63 | "BO2 responds to every pulse in all 7 sessions"; "BO2: all 7 sessions, 21 pulses, all respond" | Under the response rule fixed on 2026-11-18 (Poisson, p < 0.01), BO2 at 5 uA responded to **1 of 3** pulses, so 19 of 21 overall. The earlier statement used an informal criterion and isn't marked as such. | `stim/benchmark_dev.json` → `summaries[sub-BO2 5uA].n_responded = 1`; `benchmark_dev.log` | inconsistent (low-medium) |
| 7 | NOTES.md:76 (also README.md:65 "0.32-0.36") | "The window-level networks (best 0.363)" | The best window-level network is **0.370 +/- 0.006** (spike encoder, pretrained enc_multi_exclfold). It came from the same 2026-10-04 queue and is in experiments.md:33. 0.363 was the best of the 2026-10-03 runs only. README's "first networks ... 0.32-0.36" holds only for the 10-03 runs; all window networks span 0.317-0.370. | `full/finetune_age_pretrained_enc_multi_exclfold_dev_seed*.json` → `balanced_accuracy` (0.3785/0.3628/0.3681) | wrong / stale (low) |
| 8 | docs/experiments.md:59 | Pretrained full fine-tune and frozen (spike_encoder) "both score 0.336, below scratch on every measure" | Frozen ordering is **0.656**, above scratch's 0.653. The table rows (experiments.md:35, :39) show the same. | `full/finetune_age_pretrained_frozen_spike_encoder_dev_seed*.json` → `ordering` mean 0.6562; `finetune_age_scratch_dev` 0.6528 | unsupported claim (low) |
| 9 | docs/experiments.md:79 | Network + features: "only error in days, 6.1 vs 6.2, and within one, 0.761 vs 0.753, edge the baseline" | It also edges the baseline on **ordering (0.761 vs 0.749)** and **younger/older (0.674 vs 0.667)**. The conclusion (no evidence of a gain) still holds. | `full/finetune_age_well_pretrained_frozen_enc_multi_exclfold_feat_dev_seed*.json`; `baseline_age_logreg_ours_dev_seed*.json` | unsupported claim (low): incomplete |
| 10 | README.md:70 | "'more spikes = older' reverses (0.389)" | 0.389 is the all-pairs score, and its 95% interval [0.285, 0.500] reaches 0.5. The clear reversal is the post-peak 0.306 [0.194, 0.431], which experiments.md:119, NOTES.md:80 and figures/README.md:11 cite. | `docs/cross_lab_results.json` → `results.rule_more_spikes.{pair_accuracy, ci95, post_peak, post_peak_ci95}` | unsupported claim (low): wrong number for the claim |
| 11 | NOTES.md:75 | Logistic regression baseline "ordering 0.750" | **0.749**. The Windows re-run in the result files gives 0.7494, and experiments.md:19, :62 and :67 use 0.749 (experiments.md:62 records the Mac→Windows change). | `full/baseline_age_logreg_ours_dev_seed*.json` → `ordering` 0.7494 | stale (low) |
| 12 | NOTES.md:42 | "the baseline to beat is 0.42", "within one time point 77-78%", age "0.42 / 0.42" | These are the 2026-10-01 numbers on all 3 batches, superseded once batch 3 was reserved: 0.429 and within-one 0.753 (batches 1-2). NOTES.md:75 already gives the new values, but line 42 sits under "Verified findings" without a note. | `full/baseline_age_logreg_ours_dev_seed*.json` | stale (low) |
| 13 | README.md:66 vs NOTES.md:71 | README: the 001603-only encoder "memorised its 19 training organoids after ~1000 steps" | NOTES.md:71: best at step 1000, and hidden-unit scores fall only "after ~1750 steps". The two documents give different points for the same event. (No pretraining log for that run is on this machine.) | NOTES.md:71, :73 | inconsistent (low) |
| 14 | docs/experiments.md:168 | Stimulation: "network 0.94-0.96" | The network AUCs are 0.939 and 0.955 (0.9549), so **0.94-0.95** at 2 decimals. | `stim/benchmark_dev.json` → `scores.*.auc_network` | rounding (low) |
| 15 | docs/experiments.md:67 | "the gap shrank from 0.066 to 0.020" | From the files: 0.4288 − 0.3634 = **0.065**. The 0.066 comes from subtracting rounded values (0.429 − 0.363). 0.020 is correct (0.4288 − 0.4086). | `full/baseline_age_logreg_ours_dev`, `finetune_age_scratch_dev`, `finetune_age_well_pretrained_frozen_enc_multi_exclfold_dev` | rounding (low) |
| 16 | docs/TASKS.md:320 | "Glossary (35 terms)" | docs/glossary.md has **32** term headings. | `docs/glossary.md` (`## ` headings) | wrong (low) |
| 17 | site/index.html:129 | "20 model setups tried, every one logged" | 20 is the KCL count of candidate configurations. experiments.md also counts configuration 21 (the cache check) and 4 Mossink configurations (experiments.md:114, :135). The label doesn't give its scope. | docs/experiments.md:114, :135, :142 | stale (low) |
| 18 | docs/eval_report.md:4-6, :226-230 | "The reserved final test (batch 3) and the cross-lab test (DANDI:001872) have not been run"; "Next: ... Run, once each"; "raw output in `data/processed/kcl/results/eval_report.json`" | Both final tests ran on 2026-10-22 (`final_step4-12.log`), and section 6b of this same report was added that day. `eval_report.json` doesn't exist on this machine (only `eval_report_final.json`, which holds the batch 3 results). | `data/processed/kcl/results/` listing; `final_results.zip` listing | stale (low) |
| 19 | docs/cross_lab_test.md:3-4 | "No model has been run on 001872." | The test ran on 2026-10-22 (`final_step10.log`, `final_step12.log`; `cross_lab_results.json`, scores commit fa1317c). | `docs/cross_lab_results.json` → `scores_commit` | stale (low) |
| 20 | docs/api.md:74-96 | Example `/analyze` body (2026-10-12) with no `stimulation` field | The current API always returns `stimulation` (`src/api/main.py:98`, `:188`). For this 3-pulse file it would not be null. The other numbers in the example match the spike manifest (see section 4). | `src/api/main.py`; `spikes/manifest.csv` (BO2 60 uA row) | stale (low) |

Non-numeric stale text noticed in passing: NOTES.md:31 still says of SO1 "never open it", but SO1 was converted
on 2026-11-18 (NOTES.md:81, datasets.md:10).

## 3. Numbers that could not be verified (no source on this machine)

**Development results for the paired model (variants 18/19/20, logistic-regression bar).** `eval_report.json` and
`pairs_*_dev_seed*.json` aren't on this laptop or in `final_results.zip` (they were run on the Mac).
`docs/figures/make_figures.py:33` hard-codes `DEV_PAIRS = {0.775, 0.774, 0.779}` from the documents. The numbers
are internally consistent: pair counts 330 + 273 + 261 = 864 = 144 wells × 6; the train−test gaps match the table;
section 7's "70% of questions" matches 603/864; the 30 s → 5 min gains are 0.065-0.085.

- docs/eval_report.md:12-27, :47-52, :55-60, :69-73, :77-92, :94-96, :107-119, :123-128, :138-144, :165-166, :174-187, :191-200
- docs/experiments.md:102, :109 (variant 18 seed 0 = 0.773), :110, :111 (development confidence: 0.930 / 0.926 / 0.928 / 0.905, +0.019 to +0.030, ECE 0.024-0.029 / 0.056)
- README.md:68 (0.775 / 0.779); NOTES.md:79 (0.775, 0.779, "93% vs 90.5%"); docs/TASKS.md:213 (0.775)

**Throughput (M1 Pro).** docs/eval_report.md:138-144 (468,231 / 50,306 parameters, 0.41 s per step, 315 windows/s,
13.6 min, 0.21 s, 1.3 ms, 1.0 ms, 3 ms). These are arithmetically consistent: 8 × 2 × 8 = 128 windows,
128 / 0.41 ≈ 312 windows/s, 2000 × 0.41 s ≈ 13.7 min.

**Analyses with no saved output:**
- docs/experiments.md:64: window diagnostic (0.347, 0.422, 0.434, 45-77%)
- docs/experiments.md:97-101: `kcl_age_signal.py` (74/42/37/31%, 97/82/60/60%, AUC 0.56-0.62 and 0.580, 63 of 144 wells, 84/86/81/83%, 79/4/17%, 0.778/0.674/0.569/0.875, 0.75/0.72/0.66)
- docs/experiments.md:88: ensemble per-day (0.75/0.26/0.23/0.47). The ensemble files have no `by_day`.
- docs/experiments.md:118: median log1p well rate (0.38 vs 0.00)
- docs/experiments.md:135 and NOTES.md:43: median electrode rates (1.67/1.09/0.65 Hz)
- docs/eval_report.md:165-166: silent 0.250 vs active 0.440; by-cell-line exact day

**Early checks and pretraining (Mac):**
- README.md:62 (log-count correlations 0.91-0.996, 0.81-0.96)
- README.md:63 and NOTES.md:42 (cell line 0.13/0.14; 0.34/0.39)
- NOTES.md:37, :39-40 (r = 0.91-0.99, coincidence 0.06-0.16, 0.989, 68% / 78-83%, 6 of 216 wells)
- NOTES.md:48 (3.9 vs 0.25 Hz per unit)
- NOTES.md:66-73: pretraining scores for run 1, v2 and the per-fold encoders. Only the final encoder's log (`pretrain_final.log`) is here. Its 001603 4.4 h and Mossink 57.9 h training hours match NOTES.md:72.

**DANDI:001872 details:**
- NOTES.md:46: active-electrode shares (4/46/54/42/37%), "31 of 120 recordings < 20 active electrodes", Spearman −0.09 / p = 0.38, Wilcoxon p, "7 of 8"
- docs/cross_lab_test.md:46-49 (1.19 × 1.17 mm, 75 µm, 168 µm, 3.8 × 2.0 mm) and :152-155 (95 of 96, Jaccard 0.07/0.02, 182/309 µm)
- docs/cross_lab_test.md:156-158: "every well of an age has the same start time". The session names show 4 different timestamps per age (one per group of 6 wells, e.g. T175109, T182607, T185903, T191721 at day 52). This may refer to an NWB field I couldn't read, so check it.
- docs/eval_report.md:222-224: 75,786 spikes at 6 SD and active-electrode shares 27% vs 52%. Only 152,593 (5 SD) is in a manifest, and it matches.

**Stimulation:** docs/experiments.md:167 (SO1 durations 3.6e7-5.5e7 s).

**API manual test:** docs/api.md:39 (file size 112,908,632 bytes; the raw file isn't here, but the MiB conversion is right), :85 (stimulus times), :183-185 (106 / 105 tests passed).

**Dataset registry metadata (not results):** data/datasets.md:9-25 (GB sizes, electrode pitch, 4.5 SD, DIV 27-35).

**Illustrative only:** site/index.html:120 ("82% sure" is an example, not a result).

## 4. Verified OK (grouped)

- **KCL single-recording age.** All 310 numbers in both experiments.md tables, by script. Development notes
  2026-10-02 to 10-04 (experiments.md:58-95): seeds, means, per-day accuracies, configuration counts (11, 13, 17),
  thermal notes (84 C pause of 20 s; max 82 / 81 / 82 C, `thermal_guard.log`). The frozen re-run reproduces
  `full_archive_20261004/` exactly, seed by seed. The baseline per-day recalls (0.83/0.26/0.26/0.36) and the
  eval_report.md confusion matrix are consistent with the result file: balanced accuracy 0.4288, within one 0.7535.
- **Final age test on batch 3.** README.md:69, NOTES.md:80, experiments.md:118, figures/README.md:12, TASKS.md:20
  all match the files: networks 0.405 / 0.413, random forest 0.428 / 0.442, logistic regression 0.399, younger/older
  0.709, ordering 0.761 vs 0.798, errors 5.7-6.5 days. Also 264 recordings, 72 wells, plates AP8/AP41/AP42, lines
  KOLF/272XX/59XY, 48 day-29 recordings, and 216 KOLF pairs.
- **Step-6 invalid run** (experiments.md:113): its description matches `final_invalid_step6/`, and 0.4288 on 576
  development wells matches.
- **Cache check, configuration 21** (experiments.md:112; eval_report.md:147-149): every seed, mean, SD, day pair
  and training-pair accuracy, plus 170,496 windows, 191-196 s per encoder and 13 min in total (`analysis/*.json`,
  `cache_check.log`).
- **KCL batch 3, which is older** (experiments.md:115-117, README.md:69, NOTES.md:80, TASKS.md:18,
  figures/README.md:9-13, site/index.html:126, :152-154):
  - Accuracies 0.690 ± 0.011, 0.666 ± 0.020, 0.658, 0.636.
  - Every per-seed gain and 95% interval (`final_vs_bar.json`); variant 20's +0.022 [−0.014, +0.058].
  - Breakdowns by cell line (0.51-0.58, 0.91-0.94, 0.72-0.80), activity (0.70/0.69/0.78; 0.56-0.64; 0.53-0.60 on 15 pairs) and day pair (0.787/0.553/0.597).
  - Train−test gaps (+0.10 to +0.14), coverage (0.822 / 0.833 / 0.761; 0.92 vs 0.89 at 30%), ECE 0.070 / 0.113 / 0.116 (`eval_report_final.json`, `final_step5.log`).
- **DANDI:001872** (experiments.md:119, README.md:70, NOTES.md:80, figures/README.md:11, site/index.html:149):
  - Every headline score, 95% interval, post-peak score, secondary result and minus-bar value (`cross_lab_results.json`, `final_step12.log`).
  - 96 recordings, 24 organoids, 144 pairs, 6 SD threshold, seeds 0-2 (`cross_lab_scores.json`).
  - NOTES.md:45-46 descriptive statistics from `manifest_001872.csv`: 120 recordings, 48 organoids, 66,698 traces, 18 h; well001 at day 57 with 193,785 spikes, 1016 electrodes and median 0.14 Hz; median rate per electrode by day 0.03/0.23/0.27/0.18/0.18 (median over recordings of spikes per electrode per second); 19 of 20 active organoids fall from day 57 to 75, median −37%.
- **Mossink disease task** (experiments.md:126-159, README.md:71, NOTES.md:81, TASKS.md:21, :214,
  figures/README.md:14):
  - Development and final balanced accuracies, SDs, per-seed values, lines right, AUCs.
  - Interval list (−0.008 [−0.126, +0.144], ...) and the collapsed intervals (+0.078 / +0.106).
  - Final votes per line: Control10 88% / 65%; KS4 7-9 of 12; MELAS3 6 of 7.
  - Well counts 336 / 36 / 372 (17 + 12 + 7), the 55 min run, max 73 C.
  - 390 wells, 9 duplicates, 4492 electrodes and 63 h (deduplicated, from the spike manifest).
- **Stimulation** (experiments.md:149-168, README.md:72, NOTES.md:50, :81, figures/README.md:15, datasets.md:10):
  - Every AUC; hit and false-alarm rates (0.89 / 0.90; 0.08 / 0.07).
  - Evoked spikes and pulses responded per current; latencies 50-51 ms and 77 ms.
  - 336 windows, 56 evoked, 21 + 35 pulses, 3 / 16 electrodes, 18 SO1 sessions with no pulses.
  - BO14 pulses 1 and 5 (95 + 206 spikes) are consistent with the 5 uA mean of 60.2.
- **Data counts** (spike manifest):
  - KCL: 1152 recordings and 264 wells; "78 h" = 937 distinct recordings × 300 s (the 1152 recordings including duplicate silent ones are 96 h).
  - 001603: 47 files hold 37 distinct recordings; HO2 and HO3 each have 9 files holding 4 recordings; human data 14 recordings / 1466 units / 1.17 h vs 24 / 2508 / 1.66 with duplicates; 19 training organoids.
  - 001336: BO2 3 electrodes, BO14 16.
- **api.md:**
  - The example body matches the manifest: 289 spikes = 31 + 14 + 244, 78.26 s, 3 channels, 3 events, per-channel rates = spikes / 78.259 s, mean 1.231 Hz.
  - Constants match `src/api`: 2048 MiB, 300 s, 10,000 Hz, 10 s, 0.1 Hz, p < 0.01.
- **Other:**
  - TASKS.md: task 23 targets (0.429 / 0.644) and the 14 preprocessing tests.
  - site/index.html: "~100 h" of pretraining data matches the final encoder's 4.4 + 39.2 + 57.9 = 101.5 h of training data (`pretrain_final.log`).
  - make_figures.py reads `full/`, `final_vs_bar.json`, `eval_report_final.json`, `cross_lab_results.json`, `mossink/results/` and `stim/`. It never reads `final_invalid_step6/`, so its plotted values equal the verified numbers above.
