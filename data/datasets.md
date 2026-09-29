# Dataset registry

Every dataset gets a row here before it touches training. The **role** column decides where it can appear in the split. A dataset marked `held-out` must never be used for pretraining, model selection, or threshold tuning.

## Active

| ID | Version | Species / prep | Array | Data level | Labels | Role | Status |
|---|---|---|---|---|---|---|---|
| KCL | TBD | TBD | TBD | TBD | TBD | primary: supervised training + leave-one-organoid-out | not downloaded |
| DANDI:001336 | 0.250911.2228 (published) | human brain organoids, 3 organoids (SO1, BO2, BO14) | shell MEA, 3 channels, 30 kHz | raw voltage (`ES`) + stimulus waveform (`ES_STIM`), no sorted units | PreStim / PostStim / Full sessions; stim current 5-60 uA; exact pulse times from `ES_STIM` | **held-out test set** (candidate) | 1 file downloaded (BO2, 60 uA) |
| DANDI:001603 | TBD | human + mouse organoids and slices | MaxWell HD-MEA | TBD | TBD | pretraining (subset only; 111 files, 322 GB) | not downloaded |

## Checked and set aside

| ID | Why |
|---|---|
| DANDI:000732 | Does not exist on DANDI. The diazepam organoid-slice data (Sharf et al. 2022) may be on Dryad instead. |
| DANDI:001268 | Embargoed (401, needs authorization). Revisit if it becomes public. |
| DANDI:001132 | Human hippocampal slices, not organoids. Possible out-of-distribution test for the app's OOD warning. |
| DANDI:000626 | Titled "Neural Organoid Ephys Trace", but the file is a macaque BMI session with no ephys. Unusable. |
| DANDI:001850 | Draft version, mixed modalities (ephys+ophys, glutamate, simulation files), few subjects. Maybe a stress test later. |
| DANDI:001374 | 1.5 TB. Too large for now. |
| DANDI:001872 | Organoid MEA, 261 GB. Not inspected yet; possible second pretraining source. |

## Known quirks

- **001336 amplitude scale:** the first file loaded as roughly +/-6,000,000 "uV" peak (stim artifacts) with the old loader, which assumed volts. Check the declared `unit` with `scripts/first_look.py` before trusting any amplitude-based feature.
- **001336 stim artifacts:** each pulse causes a large artifact with a roughly 1-2 s slow recovery in the raw signal. Spike detection must blank around `ES_STIM` events (`artifact_mask`), otherwise artifacts get counted as spikes.

## Split rules

1. **Held-out dataset:** the held-out set is only touched for the final report.
2. **Leave-one-dataset-out:** during development, rotate which of the other datasets is held out.
3. **Leave-one-organoid-out:** within any dataset, all recordings from one organoid stay in the same fold. Never split windows from one recording across train and test.
4. **Report per organoid:** held-out results are reported per organoid, not only as one average.
