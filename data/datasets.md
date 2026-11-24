# Dataset registry

Every dataset gets a row here before it touches training. The **role** column decides where it can appear in the split. A held-out set must never be used for pretraining, model selection, or tuning.

## Active

| ID | Version | Species / prep | Array | Data level | Labels | Role | Status |
|---|---|---|---|---|---|---|---|
| KCL ([figshare 1/4](https://doi.org/10.18742/30394168), [2/4](https://doi.org/10.18742/28669838), [3/4](https://doi.org/10.18742/30383891), [4/4](https://doi.org/10.18742/30393461)) | v1 (2025-11-25), CC0 | dissociated human cerebral organoids, 6 cell lines (272XX, 59XY, H1, H9, KOLF2.1J, SCTi003-A), 3 batches | Axion Maestro, CytoView MEA 24: 24 wells x 16 electrodes, 350 um pitch, 12.5 kHz, 200-3000 Hz | raw voltage (Axion `.raw`, 48 files, ~138 GB), 5 min per plate | per well (`metadata.csv`): cell line, batch, days post dissociation (6-37), condition (E2/PPT/WAY/vehicle from day 29, chLTP) | primary: supervised training (main task: developmental age, leave-one-batch-out) | all 48 plates converted to spikes (1152 well recordings); raw deleted except AP2_47plusDIV22 |
| DANDI:001336 | 0.250911.2228 (published) | human brain organoids: SO1, BO2, BO14 | shell MEA, 3-16 electrodes, 30 kHz | raw voltage (`ES`) + stimulus waveform (`ES_STIM`), no sorted units | PreStim / PostStim / Full sessions; stim 5-60 uA; exact pulse times from `ES_STIM` | **BO2, BO14: development. SO1: held-out test (do not open)** | BO2 and BO14: all 7 stimulation sessions each converted (BO14's other 6 added 2026-11-18). SO1: converted 2026-11-18 into a separate cache for its one final check; no stimulus channel in any session |
| DANDI:001603 | 0.260923.0623 (published) | human organoids, mouse organoids, mouse (likely slices), rat + mouse `PR` subjects | MaxWell HD-MEA, ~20 kHz | curated spike files (spike times + `x_pos`/`y_pos`) for **every** subject; raw `_ecephys` files for most | none (spontaneous activity) | pretraining (spike files only) | HO1-HO8 + MO1-MO14 spike files downloaded (47 files); M#S#, PR and raw `_ecephys` not downloaded |
| Mossink et al. 2021 ([Mendeley Data](https://doi.org/10.17632/bvt5swtc5h.1)) | v1, CC-BY 4.0 | human iPSC Ngn2 neurons (2D), 17 lines: 10 control, Kleefstra (KS1-4, EHMT1), MELAS (1-3) | Multi Channel Systems 24-well, 12 electrodes/well, 300 um, 10 kHz | spike trains only (authors' detector, 4.5 SD), 390 wells, 5-20 min | line / condition (control, Kleefstra, MELAS); DIV 27-35, no age label | pretraining; **disease classification** (2026-11-18): leave-one-line-out on 14 lines, **lines Control10, KS4, MELAS3 held out** (scored once, done) | converted (`build_mossink_cache.py`); 17 lines in the files (Control 6 on two coatings), 9 duplicated Control2/MELAS1 wells dropped for the disease task (2 more near-identical pairs found 2026-11-23, dropped from then on: 11 in all). 6 of KS4's 12 wells (MEA31, `_noBDNF`) were grown without BDNF, a culture condition no other line has |
| Trujillo et al. 2019 ([Zenodo](https://doi.org/10.5281/zenodo.4751759)) | 2019-10-03, CC-BY 4.0 | human cortical organoids (3D, plated on the array), one line, UCSD (Muotri lab) | Axion Maestro 12-well: 64 electrodes per well (8 x 8), 12.5 kHz | authors' multi-unit spike times (5.5 SD, 300-3000 Hz) + 1 kHz LFP; 39 recording dates, 62.5 GB as `.mat` | date of each recording (2016-07-31 to 2017-03-16, mostly weekly); wells 5-12 (1-4 empty) | **new-lab age test** (plan: `docs/experiments.md`, 2026-11-23): never trained or pretrained on | 312 recordings converted to `data/processed/spikes_trujillo/` (`.mat` deleted); test run once 2026-11-24 (`docs/new_lab_trujillo_results.json`) |
| DANDI:001872 | 0.260630.1038 (published), CC-BY 4.0 | human brain organoids (3D), 48 wells, different lab ("organoid intelligence") | MaxTwo 24-well HD-MEA | raw voltage, 120 files, 261 GB | **organoid age 41/52/57/71/75 days** | cross-lab age test: **never train or pretrain on it**; rules in `docs/cross_lab_test.md` (team task 14) before any model runs on it | all 120 recordings converted to spikes (2026-10-03, `stream_dandi.py`) |

## DANDI:001603 breakdown

Spike files carry curated spike times plus electrode positions (multiples of the 17.5 um MaxWell pitch). Raw files (`_ecephys`, 2-28 GB each) are only needed to validate our own spike detection.

| Group | Species | Subjects | Spike files | Spike size | Raw size | Plan |
|---|---|---|---|---|---|---|
| HO1-HO8 | human | 8 | 24 | ~0.64 GB | ~46 GB (HO1-HO4 only) | **pretraining** |
| MO1-MO14 | mouse | 14 | 23 | ~1.1 GB | ~180 GB | **pretraining** |
| M1S1-M3S2 | mouse | 6 | 6 | ~1.5 GB | ~100 GB | out-of-distribution test (probably slices, confirm) |
| PR1-PR4 | rat | 4 | 4 | ~0.3 GB | none | out-of-distribution test (prep unknown, confirm) |
| PR5-PR8 | mouse | 4 | 4 | ~0.95 GB | none | out-of-distribution test (prep unknown, confirm) |

Download pretraining spike files only:

```bash
python scripts/download_dandi.py 001603 --match sub-HO --exclude _ecephys --max-gb 2
python scripts/download_dandi.py 001603 --match sub-MO --exclude _ecephys --max-gb 2
```

## Checked and set aside

| ID | Why |
|---|---|
| DANDI:000732 | Does not exist on DANDI. The diazepam organoid-slice data (Sharf et al. 2022) may be on Dryad instead. |
| DANDI:001268 | Embargoed (401). Revisit if it becomes public. |
| DANDI:001132 | Human hippocampal slices, not organoids. Possible out-of-distribution test. |
| DANDI:000626 | Titled "Neural Organoid Ephys Trace", but the file is a macaque BMI session with no ephys. Unusable. |
| DANDI:001850 | Draft version, mixed modalities (ephys+ophys, glutamate, simulation files), few subjects. |
| DANDI:001374 | 1.5 TB. Too large for now. |

## Known quirks

- **001336 units:** files declare `volts`, but values look like millivolts (noise ~2,200 "uV", stim channel reads 0.06 for a 60 uA file). Spike detection is unaffected because thresholds are relative to each channel's noise. Normalize amplitudes by noise level; don't trust declared units.
- **001336 stim artifacts:** blank 10 ms before to 50 ms after each `ES_STIM` pulse. The 50-500 ms after a pulse is real evoked activity, not artifact (waveforms match spontaneous spikes, r = 0.91-0.99; cross-electrode coincidence 0.06-0.16). Verified on BO2 (60 uA) and BO14 (5 uA).
- **001336 electrode count varies by organoid:** BO2 has 3, BO14 has 16.
- **001603 positions** are stored as `x_pos` / `y_pos` unit columns.

## Split rules

1. **Held-out:** 001336 `sub-SO1` is only touched for the final report. BO2 and BO14 were used to design preprocessing, so they are development data, not test data.
2. **Leave-one-dataset-out:** during development, rotate which dataset is held out.
3. **Leave-one-organoid-out:** within any dataset, all recordings from one organoid stay in the same fold. Never split windows from one recording across train and test.
4. **Report per organoid:** held-out results are reported per organoid, not only as one average.
