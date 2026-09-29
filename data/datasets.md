# Dataset registry

Every dataset gets a row here before it touches training. The **role** column decides where it can appear in the split, and a dataset marked `held-out` must never be used for pretraining, model selection, or threshold tuning.

| ID | Source | Species / prep | Array | Data level | Labels | Role | Status |
|---|---|---|---|---|---|---|---|
| KCL | TBD | TBD | TBD | TBD | TBD | primary: supervised training + leave-one-organoid-out | not downloaded |
| DANDI:000732 | dandiarchive.org/dandiset/000732 | human brain organoid slices | MaxWell HD-MEA | TBD | control vs diazepam, developmental time points | **held-out test set** (never pretrain on it) | not downloaded |
| DANDI:001268 | dandiarchive.org/dandiset/001268 | mouse cortical organoids | MaxWell HD-MEA | TBD | time (hourly over 7 days) | pretraining + age-probe task | not downloaded |
| DANDI:001603 | dandiarchive.org/dandiset/001603 | human + mouse organoids and slices | MaxWell HD-MEA | TBD | TBD | pretraining (subset only, ~322 GB total) | not downloaded |
| DANDI:001132 | dandiarchive.org/dandiset/001132 | TBD (confirm organoid?) | HD-MEA, ~745-972 ch | raw | TBD | preprocessing validation (raw -> spikes) | not downloaded |

Fill in the TBD cells with `python -c "from src.data.nwb_loader import inspect_nwb; print(inspect_nwb('path/to/file.nwb'))"` after downloading one file from each.

## Split rules

1. **Held-out dataset:** DANDI:000732 is fully held out. It is only touched for the final report.
2. **Leave-one-dataset-out:** during development, rotate which of the other datasets is held out.
3. **Leave-one-organoid-out:** within any dataset, all recordings from one organoid stay in the same fold. Never split windows from one recording across train and test.
