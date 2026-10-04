# NOTES.md

Context for working in this repo. Read this first, then `README.md` and `data/datasets.md`.

## Project

NYIT senior project (group), due May 2027. A deep learning system that decodes neural organoid multi-electrode array (MEA) recordings into classified activity patterns, served as a web app for researchers. **The core goal is cross-dataset generalization:** the model must work on other labs' recordings, not just our training data.

Stack: Python 3.12 (3.13+ not supported: spikeinterface deps have no macOS wheels), PyTorch, FastAPI, React (planned, `frontend/`). Dev machine: M1 Pro Mac. Venv at `.venv/`.

## Git rules

- **Never add `Co-Authored-By` or any tool/session attribution lines to commits or PRs.** The repo owner does not want tooling listed as a contributor.
- Remote: `https://github.com/PashaHax/organoid-signal-decoder` (branch `main`).
- Teammates work on branches and open PRs (see `docs/TASKS.md`). Don't push force to `main`.
- Run `pytest -q` before committing.

## Design decisions (settled)

- **Harmonize at the spike-train level**, not raw voltage. Every recording is converted to `SpikeRecording` (`src/data/spike_format.py`) and cached as `.npz` under `data/processed/spikes/` with a `manifest.csv` (`scripts/build_spike_cache.py`).
- **Model must be channel-count independent** (per-unit encoder + pooling). Electrode counts range from 3 to ~1000, even within one dataset (001336: BO2 has 3, BO14 has 16). The current `src/models/cnn.py` (fixed channel count) is a placeholder to be replaced.
- **Plan:** self-supervised pretraining on pooled spike data, then a small task head users can fine-tune on their own labels in the web app.
- **Public API accepts NWB only** (`src/api/validation.py`), with structured errors (`code`, `message`, `hint`). Internal loaders for `.h5`/`.mat` exist only for our own datasets.
- Include: out-of-distribution warnings, standard MEA metrics (firing rate, bursts, synchrony), "research use only" notice.

## Datasets (details in data/datasets.md)

| Dataset | Role |
|---|---|
| KCL | Intended primary labeled training set. Pavlinek & Srivastava, King's College London, figshare (4 parts, CC0): dissociated human cerebral organoids, 6 cell lines, Axion Maestro CytoView MEA 24 (24 wells x 16 electrodes, 350 um pitch, 12.5 kHz, 5 min). 48 `.raw` files (~138 GB, 2.88 GB each) = 1152 well recordings: 9 plates x days 6/15/22/29/37 post dissociation + chLTP baseline/6 h. Labels per well in `metadata.csv`: cell line, batch, days post dissociation, condition. **All 48 plates converted (raw files deleted after conversion).** |
| DANDI:001336 v0.250911.2228 | Human organoids, shell MEA, 30 kHz, raw voltage + `ES_STIM` stimulus channel. **BO2, BO14 = development. SO1 = strict held-out, never open it** (enforced in `build_spike_cache.py`). |
| DANDI:001603 v0.260923.0623 | MaxWell HD-MEA. Curated spike files (units with `x_pos`/`y_pos`) for every subject. Pretraining: HO1-HO8 (human) + MO1-MO14 (mouse), spike files only (~1.6 GB, downloaded). M#S# (mouse, likely slices) and PR (rat/mouse, prep unknown) reserved as out-of-distribution tests. Raw `_ecephys` files (~290 GB) not downloaded. |

## Verified findings

- 001336 declares `volts` but values look like mV. Spike detection is unaffected (noise-relative threshold). Don't trust declared units for amplitude features; normalize by noise.
- Stim artifacts: blank 10 ms before to 50 ms after each pulse. Activity 50-500 ms after a pulse is **real evoked activity** (waveform r = 0.91-0.99 vs spontaneous; cross-electrode coincidence 0.06-0.16 vs 0.29 spontaneous). Verified on BO2 60 uA and BO14 5 uA. BO14 ch7 goes quiet during the recording, but before any stimulation (~6 spikes per 10 s from ~240 s, silent from ~320 s, first pulse at 330 s), so it is not evidence of stimulation silencing.
- 001603 positions are on the 17.5 um MaxWell electrode grid; median curated firing rate ~0.4 Hz.
- KCL Axion `.raw` reading: header parsed by Axion's own MATLAB AxionFileLoader (`scripts/axion_header.m`), samples memory-mapped in Python (`src/data/axion.py`). Verified identical to Axion's `LoadData` on 6 wells x 16 electrodes (`scripts/check_axion_reader.py`, 0 int16 steps difference). Axion's voltage scale is **negative** (-0.058 uV/step, inverted polarity); use it as given. Spike detection at k=6 vs Axion's published per-well counts on AP2 day 22: log-count correlation 0.989, we find ~70-90% of Axion's spikes in active wells, same active-electrode counts.
- KCL day-6 agreement with Axion is fine on totals: we find 68% of Axion's spikes on day 6 vs 78-83% on days 15-37 (active electrodes per well 0.91 vs 1.22 on day 6). The low per-plate "median ratio" (0.25-0.44) came from near-silent wells where a few spikes swing the ratio. Residual: 6 of 216 day-6 wells where Axion counts >= 100 and we count < 10; checking needs their raw plates. Doesn't bias our evaluations (all data uses the same detector).
- KCL quirks: cell line `KOLF2.1J` and `KOLF` are the same line (merged in `build_kcl_cache.py`). Plates hold two cell lines (AP2: columns 1-3 KOLF batch 2, columns 4-6 SCT batch 1). From day 29 some wells get E2 / ER agonists (PPT, WAY) / vehicle, so day-37 recordings mix age with 7 days of treatment. Day 22 is very quiet: SCT wells near-silent, busiest KOLF well ~0.4 Hz per electrode.
- KCL fully converted (2026-10-01): 48 plates, 1152 well recordings, 264 wells, 78 h, 0 failures. Baseline on 840 wells (days 6-29, untreated, in the published averages), random forest, leave-one-batch-out, balanced accuracy: **cell line (6) 0.13 ours / 0.14 authors' Axion features, chance 0.17**, i.e. it does not transfer across batches (0.34 / 0.39 when batches are mixed, which partly means recognising the plate). **Developmental age (day 6/15/22/29) 0.42 / 0.42, chance 0.25, within one time point 77-78%**: it does transfer. So the main KCL task is developmental age; the baseline to beat is 0.42. Our 9 features match the authors' 83 throughout. The paper (Pavlinek et al., Cell Reports Methods 2026; bioRxiv 10.1101/2025.03.24.644896) also stresses batch and donor effects.
- Mossink 2021 (converted, 390 wells / 4492 electrodes / 63 h): 9 wells are byte-identical under Control 2 and MELAS 1 (MEA3 A6, B5; MEA5 A2, A3, A4, B1, B4, D3, D4), so their labels contradict. Duplicate removal handles pretraining; exclude them from any disease task until the paper explains it (possibly Control 2 is MELAS 1's mutation-free clone). KS and MELAS wells fire less than controls (median electrode rate 1.09 / 0.65 vs 1.67 Hz).
- Dataset search (2026-10-01): best cross-lab age candidates are DANDI:001872 (human organoids, ages 41-75 days, 261 GB raw) and the Tampere comparative MEA dataset (Kapucu et al., Sci Data 2022, human hPSC neurons across maturation, Axion 12.5 kHz, GIN). Also: Sharf Dryad doi:10.25349/D9031Z (human organoids 5-8 months, MaxOne, 71 GB, same group as 001603), DANDI:001611 (rat cultures, spikes, 40 GB), DANDI:001374 (mouse organoids, same group as 001603, 1.57 TB draft). Trujillo 2019 raw data not public.
- DANDI:001872 test file (well001, day 57): raw voltage, 1016 electrodes, 10 kHz, 600 s, uint16 gzip-compressed in 64-channel chunks, positions on the 17.5 um grid. Converts in ~5 min on the M1 Pro (193,785 spikes, 66% of electrodes active, median 0.14 Hz). The converter now reads channel blocks matching the file's chunks (one-channel reads decompressed every chunk 64 times); 001336 conversions are byte-identical. All 120 files: ~261 GB download + ~10 h conversion, no MATLAB needed, so it can run on any machine with `stream_dandi.py`.
- DANDI:001872 fully converted (2026-10-03, `stream_dandi.py`): 120 recordings, 48 organoids, 66,698 electrode traces, 18 h, 45 MB as spikes. Layout: `sample-well000..023` = the same 24 organoids at days 52/57/71/75; `sample2-well000..023` = 24 different organoids recorded once at day 41 (so day 41 can't be paired with later days for ordering). Median rate per electrode 0.03 (day 41), 0.23, 0.27, 0.18, 0.18 Hz (days 52-75); active electrodes 4%, 46%, 54%, 42%, 37%. **Activity rises to day 57 then falls**: within organoid, day 57 -> 75 rate per electrode drops in 19 of 20 active organoids (median -37%, Wilcoxon p<0.0001), and in 7 of 8 recorded with the same electrode count, so it isn't electrode selection. Electrode count vs age (days 52-75): Spearman -0.09, p=0.38 (not a confound overall). 31 of 120 recordings have < 20 active electrodes (14 of the 24 day-41 ones); wells 004, 013, 017, 023 are silent at every age. KCL activity rises with age while 001872 falls after day 57, so "more activity = older" fails across labs: a hard, honest cross-lab test. Rules for that test must be fixed before running it.
- 001603 uploads some recordings several times under different session names: the 47 HO/MO spike files hold 37 distinct recordings (HO2: 9 files = 4 recordings, HO3: 9 files = 4). Human pretraining data is 14 recordings / 1466 units / 1.17 h, not 24 / 2508 / 1.66. The spike manifest has a `content_hash` column; anything that pools recordings must drop repeats (`load_pretrain_recordings` does).
- 001603 mouse units fire ~16x faster than human units (per-unit median 3.9 Hz vs 0.25 Hz, duplicates removed), consistent across HO/MO subjects, all percentiles, and both curated-unit loading paths (not a loader artifact). Human subjects are older in culture (up to P8M) than mouse (P45D) yet still fire slower, so this isn't an age/maturity artifact either — likely reflects the well-documented slower maturation of human iPSC-derived cortical cultures vs rodent ones. Cross-species rate normalization will matter for the model.
- 001336 BO14 switches between active and silent stretches lasting tens of seconds (active ~50-100 s, ~280-340 s, 450 s to end). From ~340 s to ~450 s every channel is silent: the raw voltage is normal noise (largest deflection ~4 sigma), so this is real silence, not dropout or missed detection. Pulses 2-4 (360, 390, 420 s) land in that stretch and evoke nothing; pulses 1 and 5 evoke 95 and 206 spikes. BO2 responds to every pulse in all 7 sessions (3 pulses each).
- 001336 BO2 current sweep (7 sessions, 3 pulses each, recorded 2023-11-17 in ascending current order 2-3 min apart). Mean spikes per evoked window at 5/10/20/30/40/50/60 uA: 18, 190, 192, 157, 121, 80, 44; baseline windows 1-3. The response jumps from 5 to 10 uA, then shrinks steadily from 20 uA up. Current and time are perfectly confounded (higher current = later), so the decline could be the current itself or the organoid adapting over the ~15 min; this data can't tell them apart.

## Split rules

1. Held-out data is only touched for the final report.
2. Leave-one-organoid-out: all recordings from one organoid in the same fold; never split a recording across train/test.
3. Leave-one-dataset-out during development.
4. Report held-out results per organoid.
5. **KCL batch 3 is the final test set** (reserved 2026-10-01, before any network results on KCL): plates AP8, AP41, AP42, 72 wells, lines 272XX/59XY/KOLF, 264 recordings in the age task. Excluded by `select_wells` unless `--final-test`; not for tuning, model selection, or pretraining. Evaluate on it once, in the final report. Development = leave-one-batch-out over batches 1 and 2 (note plates AP2 and AP4 hold wells from both, so those folds share some plates; batch 3 shares none).

## Current status / next steps

1. ~~Run `python scripts/build_spike_cache.py` on all downloaded data; check the summary table and fix any files that error.~~ Done: all downloaded 001336/001603 files convert with 0 errors (49 recordings). sub-MO1..MO9 needed binned-raster support (`t_spk_mat`, no units table) added to `spike_recording_from_nwb`.
2. ~~Event-locked window builder for 001336 (post-stim 50-500 ms vs matched spontaneous windows), tagged with subject IDs for splits.~~ Done: `src/data/windows.py` + `scripts/build_event_windows.py` -> `data/processed/windows/`. Matched windows come from the baseline just before each pulse (nearest first, never within 1 s before or 3 s after any pulse). Labels mean "followed a pulse", not "responded": 3 of BO14's 5 evoked windows are empty (see Verified findings). Development data now has 26 pulses (BO2: all 7 sessions, 21 pulses, all respond; BO14: 5 uA session only, 5 pulses, 2 respond). The other 6 BO14 sessions (5-60 uA, ~20 GB) are on DANDI but not downloaded yet: `python scripts/download_dandi.py 001336 --match sub-BO14/ --max-gb 25`.
3. Channel-count-independent encoder + self-supervised pretraining on 001603. **First version done; no downstream evidence yet either way.**
   - Code: `src/models/spike_encoder.py` (shared per-unit weights, attention across time within a unit and across units within a 50 ms patch; positions used when present), `src/data/pretrain.py` (random windows, duplicate recordings dropped, each unit scaled by its recording-average rate to handle the ~16x species gap), `src/training/pretrain.py` (hide whole units + whole 50 ms patches, Poisson loss), `scripts/probe_evoked.py`.
   - Run 1 (3000 steps, ~25 min on M1 Pro MPS, 414k params, best at step 1500): on held-out organoids HO4, HO8, MO14 it predicts hidden units +0.81 bits/spike better than their mean rate and +0.10 better than a population-activity baseline tuned on the val data; hidden 50 ms patches +0.20 vs mean rate. So it learns real structure in unseen 001603 organoids.
   - 001336 evoked vs spontaneous probe (ROC AUC, logistic regression with C picked by inner leave-session-out CV on training data only): BO2 leave-session-out: spike count 0.91, random-weight encoder 0.94, pretrained 0.91. Train BO2 -> test BO14: all 0.70, which is the ceiling (3 of BO14's 5 evoked windows are empty and tie with empty baseline windows). **This probe can't tell pretrained from untrained features or from a spike count: too easy and too small.** A better downstream test is needed (ideally KCL labels).
   - Pitfall found on the way: with a fixed C=1 (21 positives vs 64 dims) the pretrained encoder scored 0.30 on BO14 and looked broken; at C=0.01 it hits the ceiling. Always tune regularization inside the training folds for these tiny probes.
   - Real but not pretraining-specific: in both the pretrained and the random encoder, BO14's two responses sit closer to BO2's baseline centroid than to its evoked one. Candidate cause: rate normalization (BO14's responding electrodes have high recording-average rates, so a burst looks modest relative to them); untested. How units are pooled (attention, mean, max, mean+max) made no difference. Note `SpikeEncoder.pool` is not trained by pretraining; it only learns during fine-tuning.
   - **v2 (2026-10-01), two fixes:** (1) each unit's average rate is now an input (`rate_mlp`, log10 Hz), because dividing counts by it made the model blind to absolute activity, the main maturity signal; (2) pretraining windows now go up to 5 s (fine-tuning's length), so time-position embeddings past 2 s are trained. Long windows get proportionally fewer per batch (32 x 5 s windows of 64 units ran the 16 GB Mac out of memory). v1 checkpoint kept as `checkpoints/spike_encoder_v1.pt` (not loadable by v2).
   - v2 run (3000 steps, ~30 min, val on 2 s windows like v1): best at step 1000, hidden units +0.86 bits/spike vs mean rate and **+0.15 vs population** (v1 best +0.10), hidden patches +0.22. After ~1750 steps hidden-unit scores fell for four checkpoints (to +0.71 / +0.005 at 3000) while training loss kept dropping: **it starts memorising the 19 training organoids**. Hidden-patch prediction kept improving. Early stopping (best checkpoint) covers it for now; the fix is more pretraining data (add KCL, 78 h, excluding each fold's held-out batch) and a larger validation set.
   - Multi-dataset pretraining is implemented: `--datasets 001603 mossink2021 kcl`, datasets sampled equally, KCL batch 3 always excluded and `--exclude-kcl-batch` for the fold's test batch, validation on held-out 001603 organoids + Mossink lines Control10/KS4 + ~10% of allowed KCL wells, 32 val batches. Fold 1 (batch 2 only) has 4.4 h of 001603, 18.7 h of KCL and 57.9 h of Mossink for training. Fine-tuning takes `--ckpt 'checkpoints/enc_multi_excl{batch}.pt'`. Keep 001872 out of pretraining while it is the cross-lab age test.
   - Multi-dataset run (2026-10-03, Mac, 3000 steps each, ~29 min): `enc_multi_excl1.pt` (KCL batch 1 out) best at step 2500: hidden units +0.824 vs rate, +0.175 vs population, hidden patches +0.255; `enc_multi_excl2.pt` (batch 2 out) best at step 2500: +0.814 / +0.173 / +0.242. No memorisation: validation rises to ~step 2250 and stays flat to 3000 (the 001603-only v2 peaked at 1000 and fell to ~0 vs population). Validation set differs from v2 (adds Mossink Control10/KS4 and ~10% of allowed KCL wells), so numbers aren't directly comparable. Not yet scored on KCL age (run on the RTX laptop with --ckpt "checkpoints/enc_multi_excl{batch}.pt").
4. ~~Get KCL details from the user.~~ Found (see Datasets). Reader + converter done and validated. All 48 plates are being streamed with `build_kcl_cache.py --figshare` (download -> MD5 -> convert -> delete, resumes interrupted downloads; progress in `data/processed/kcl/figshare_run.log`, finished plates in `data/processed/kcl/converted/`).
5. KCL well-level task, **leave-one-batch-out** (each line+batch sits on one plate, batches 1 and 2 have all six lines and all days, so held-out plates are unseen but their labels aren't). **Main task: developmental age** (days 6/15/22/29); cell line doesn't transfer across batches (see Verified findings). Wells: days 6-29, untreated, in the authors' published averages (`select_wells`: 576 development wells; 840 with the reserved batch). Baseline: `scripts/kcl_baseline.py` (`--task age|cell_line`). On all 3 batches it scored 0.41-0.42 for age; after reserving batch 3 (batches 1-2, seeds 0-2), random forest scores 0.38-0.40. **With logistic regression and gradient boosting added (2026-10-02), the strongest baseline is logistic regression on our 9 features: 0.429 exact day, within one 0.753, younger/older 0.667, ordering 0.750, error 6.2 days. The network has to beat ~0.43.** All results, ranked: `docs/experiments.md` (`python scripts/summarize_kcl_results.py`). Competitors in the runner: spike encoder pretrained / from scratch / frozen, and a standard fixed-channel CNN (`--model cnn`). Network: `python -m src.training.finetune_kcl` (encoder + linear head, 5 s windows, wells predicted by averaging all windows). All variants x seeds: `python scripts/run_kcl_experiments.py` (`--quick` = 100-step pipeline checks, results in `data/processed/kcl/results/quick/`; real runs go to `.../full/`).
   - **2026-10-04: whole-well model (`--model well`) is now the main model.** The window-level networks (best 0.363) were limited by seeing 5 s at a time (`scripts/kcl_window_diagnostic.py`: 45-77% of 5 s windows are empty; the baseline limited to 5 s also drops to 0.347). Whole-well frozen with the per-fold multi-dataset encoders: **0.409 exact day** (baseline 0.429), level with the baseline on within-one / younger-older / ordering / error. Fine-tuning the encoder still hurts (0.392); next: gentler fine-tuning, augmentation, network + features, ordinal loss (`docs/TASKS.md` tasks 10-13). Details: `docs/experiments.md`.
   - 2026-10-04 afternoon: gentler fine-tuning (`--encoder-lr-scale 0.1`) 0.411, as good as frozen and stable; network + 9 features as a linear head term (`--features`) 0.417, **below the features alone (0.429)**. Still no network beats the baseline on exact day; best measures level with it. Open: augmentation, ordinal loss, stacking network predictions with the features in one logistic regression.

### Training on another machine (e.g. the RTX 4070 laptop)

Don't redo the downloads or KCL conversion there (needs MATLAB, takes hours). Copy the processed data instead.
1. Install Python 3.12 and git; `git clone https://github.com/PashaHax/organoid-signal-decoder` and make a `.venv`.
2. Install PyTorch with CUDA first (pick the CUDA build on pytorch.org), then `pip install -r requirements.txt`. Check with `python -c "import torch; print(torch.cuda.is_available())"`.
3. From the Mac, copy into the same paths: `data/processed/spikes/` (all spike files + `manifest.csv`), `data/raw/kcl/part1/` (KCL labels and published averages, 2 MB), `checkpoints/spike_encoder.pt`.
4. **Don't run `build_spike_cache.py` there**: without the raw NWB files it would rewrite the manifest without 001336/001603. Use the copied manifest.
5. `pytest -q`, then `python scripts/kcl_baseline.py` and `python scripts/run_kcl_experiments.py` (all variants x 3 seeds, full length; uses the GPU automatically).

## Useful commands

```bash
source .venv/bin/activate
pytest -q
python scripts/download_dandi.py <id> --list
python scripts/download_dandi.py 001603 --match sub-HO --exclude _ecephys --max-gb 2
python scripts/first_look.py <file.nwb>        # quick-look plot + stim/spike stats
python scripts/check_evoked.py <file.nwb>      # evoked vs artifact check
python scripts/build_spike_cache.py            # convert all NWB -> shared spike format
python scripts/build_event_windows.py          # 001336 evoked vs matched spontaneous windows
python -m src.training.pretrain --steps 3000   # pretrain encoder on 001603 -> checkpoints/spike_encoder.pt
# pretrain on 001603 + Mossink + KCL, one encoder per KCL fold (batch 3 is always left out):
python -m src.training.pretrain --datasets 001603 mossink2021 kcl --exclude-kcl-batch 1 --out checkpoints/enc_multi_excl1.pt
python -m src.training.pretrain --datasets 001603 mossink2021 kcl --exclude-kcl-batch 2 --out checkpoints/enc_multi_excl2.pt
python scripts/run_kcl_experiments.py --ckpt 'checkpoints/enc_multi_excl{batch}.pt'   # each fold uses the encoder that never saw its test batch
python scripts/probe_evoked.py                 # do pretrained embeddings separate evoked windows?
git clone https://github.com/axionbio/AxionFileLoader third_party/AxionFileLoader   # once; needs MATLAB
python scripts/build_kcl_cache.py              # KCL .raw in data/raw/kcl/raw/ -> one spike file per well
python scripts/check_axion_reader.py FILE.raw  # Python reader vs Axion's MATLAB loader
python scripts/build_mossink_cache.py         # Mossink 2021 spike trains (unzip 'Peak trains.zip' into data/raw/mossink/)
python scripts/stream_dandi.py 001872          # stream a big dandiset: download -> convert -> delete (resumable, no MATLAB)
python scripts/build_kcl_cache.py --figshare   # stream all 48 KCL plates (resumable)
python scripts/kcl_baseline.py                 # cell line from activity features, leave-one-batch-out
python -m src.training.finetune_kcl            # same task with the encoder (one run)
python scripts/run_kcl_experiments.py          # all variants x 3 seeds + summary (--quick for checks)
python scripts/summarize_kcl_results.py        # rank every saved result into docs/experiments.md
uvicorn src.api.main:app --reload
```
