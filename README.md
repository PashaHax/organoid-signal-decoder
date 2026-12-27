# Organoid Signal Decoder

[![tests](https://github.com/PashaHax/organoid-signal-decoder/actions/workflows/tests.yml/badge.svg)](https://github.com/PashaHax/organoid-signal-decoder/actions/workflows/tests.yml)

A deep learning system that decodes neural organoid multi-electrode array (MEA) recordings into classified activity patterns, built to work on **other labs' recordings**, not just the datasets it was trained on.

Brain organoids on MEAs produce dense, noisy, multi-channel recordings, and every lab records them differently: different hardware (3-electrode shell MEAs, 24-well Axion plates with 16 electrodes per well, ~1000-electrode MaxWell HD-MEAs), sampling rates, units, and stimulation protocols. Most models trained on one lab's data break on the next. This project is designed for cross-dataset generalization from the start, so a researcher can upload their own recording, get standard activity metrics and decoded activity patterns, and fine-tune a small classifier on their own labels.

> **Research use only.** This is a student research project. Outputs are not validated for clinical or diagnostic use.

## Approach

```
recording (NWB raw voltage, NWB spike-sorted units, Axion .raw; any electrode count)
   │
   ▼  raw voltage: bandpass 300-3000 Hz, stimulation artifact blanking, noise-relative threshold detection
   ▼  sorted units / binned rasters: read spike times directly
   ▼  SpikeRecording: spike times per unit + positions + metadata   (src/data/spike_format.py)
   │      one .npz per recording in data/processed/spikes/, listed in manifest.csv
   │
   ├──► standard MEA metrics per well     firing rate, bursts, network bursts, synchrony
   ├──► spike encoder (channel-count independent)
   │        self-supervised pretraining: predict hidden units / hidden 50 ms stretches
   │        └──► small task head, trained on labels (e.g. developmental age)
   └──► out-of-distribution check         (planned) warn when a recording looks unlike the training data
```

Key design decisions:

- **Harmonize at the spike-train level, not raw voltage.** Spike times are the one representation every dataset can produce, including ones that only publish spike-sorted units. Everything is then binned at the same width (10 ms).
- **Channel-count independence.** The encoder runs the same weights on every unit and mixes units only through attention, so it accepts 3 or 300+ units in any order (tested).
- **Rate-aware normalization.** Each unit's counts are scaled by its own average rate (mouse units fire ~16x faster than human ones in DANDI:001603), and that average rate is also given to the model as an input, because absolute activity is one of the strongest signals of culture maturity.
- **Pretrain, then fine-tune.** Self-supervised pretraining on pooled unlabeled recordings, then a small head trained per task. The web app will expose that head so users can train on their own labels.
- **Stimulation artifacts are handled explicitly.** Artifacts are blanked using the recorded stimulus waveform. The response after each pulse is kept, because it is real evoked activity (verified by waveform shape and cross-electrode timing; see `scripts/check_evoked.py`).

## Evaluation

Generalization is the claim, so evaluation is built to test it:

1. **Hold out whole organoid groups:** all recordings from one organoid stay in the same fold. For the KCL dataset this means **leave-one-batch-out** over batches 1 and 2 during development.
2. **Leave-one-dataset-out:** during development, rotate which dataset is held out.
3. **Fully held-out data, used once at the end:** KCL batch 3 (3 plates that share nothing with the other batches) and DANDI:001336 organoid SO1. Both are excluded in code from training, tuning, model selection, and pretraining. Results are reported **per organoid**.
4. **Baselines first:** every network result is compared against standard models (logistic regression, random forest, gradient boosting) on hand-made activity features, scored on exactly the same wells and folds.
5. **Every experiment is written down before it runs**, and every result is kept, including the ones that didn't work ([`docs/experiments.md`](docs/experiments.md)), so a win can't come from trying variants until one gets lucky.

## Data

Datasets, versions, split roles, and known quirks are tracked in [`data/datasets.md`](data/datasets.md); current findings are in [`NOTES.md`](NOTES.md).

| Dataset | What it is | Role |
|---|---|---|
| **KCL** (King's College London, [figshare](https://doi.org/10.18742/30394168), CC0) | Dissociated human cerebral organoids, 6 cell lines, 3 batches, Axion 24-well plates; 48 plates = 1152 well recordings, days 6-37 after dissociation | Primary labeled data. **Main task: developmental age** |
| **DANDI:001603** | Human and mouse organoids, MaxWell HD-MEA, curated spike-sorted units | Self-supervised pretraining |
| **DANDI:001336** | Human organoids, shell MEA, electrical stimulation | **Responses to stimulation:** BO2 and BO14 (all 14 stimulation sessions); SO1 held out (it turned out to have no stimulus channel) |
| **Mossink et al. 2021** ([Mendeley Data](https://doi.org/10.17632/bvt5swtc5h.1), CC-BY) | Human iPSC-derived neurons (2D), 17 lines incl. Kleefstra and MELAS, 24-well MEA, spike trains | Self-supervised pretraining; **disease classification** (lines Control10, KS4, MELAS3 held out) |
| **DANDI:001872** | Human organoids from a different lab, MaxTwo HD-MEA, ages 41-75 days | **Cross-lab age test**: never trained or pretrained on |

Raw data is never committed. Each person downloads their own copy into `data/raw/` (gitignored). The converted spike data is small enough to copy between machines (see "Training on another machine" in `NOTES.md`).

## Results so far

- **Conversion is validated against vendor software.** Our Python reader for Axion `.raw` files returns exactly the same samples as Axion's official loader, and our per-well spike counts track the KCL authors' published counts (correlation of log counts 0.91-0.996 per plate on days 15-37; 0.81-0.96 on the very quiet day-6 plates).
- **Cell line can't be predicted on an unseen batch** (balanced accuracy 0.13-0.14, chance 0.17), with our features or the authors' 83 published features. Batch effects outweigh cell-line differences.
- **Developmental age can:** on unseen batches, logistic regression on our 9 activity features reaches **0.429** balanced accuracy over days 6/15/22/29 (chance 0.25; development batches 1-2), within one time point 75% of the time. **This is the score the network has to beat.**
- **Seeing the whole recording matters.** Our first networks looked at 5 s windows and scored 0.32-0.36: most 5 s windows of these quiet wells contain no spikes, and the baseline limited to 5 s drops to the same level (0.347). The **whole-well model** (the same encoder, then attention across all of a well's windows) reaches **0.41**, and on the other age measures (within one time point, younger vs older, ordering a well's recordings by age, error in days) it is level with the baseline.
- **Pretraining on more data stopped memorisation.** Pretrained on 001603 alone, the encoder started memorising its 19 training organoids: validation peaked at ~1000 steps and fell after ~1750. Pretrained on 001603 + Mossink + KCL (one encoder per fold, never seeing that fold's test batch), validation kept improving to the end. It helps the whole-well model a little (0.400 to 0.409).
- **Exact day has a ceiling.** On development data no network beats 0.429 on exact day (best 0.41-0.42); averaging the network's and the baseline's predictions ties it. Many day-15 and day-22 recordings are completely silent, and between wells those days barely differ, so every method is near chance there.
- **The age signal is within a well.** Given two recordings of the same well, which one is older? On an unseen batch, logistic regression on feature differences gets 0.775 and the network + features model 0.779 (development).
- **Final test, KCL batch 3 (reserved before any network result, run once; only the very first random-forest baselines saw it, before it was reserved):** for "which is older", the **network + features model scores 0.690 vs 0.636** for logistic regression and beats it in all three seeds (95% intervals above 0). For "which is older", batch 3 is harder than development for every method. For single-recording age the networks (0.405-0.413) don't beat the best baselines (random forest 0.428-0.442).
- **Final test, another lab (DANDI:001872, run once, rules fixed in advance):** **nothing transfers.** No method, network or hand-made features, orders another lab's organoids (days 52-75) better than chance (best headline 0.465, 95% interval 0.37-0.57). There activity falls after day 57, so "more spikes = older" reverses on the pairs after that peak (0.306), and the learned models mostly reverse with it; their most confident answers are wrong most often (most confident 30% of pairs: 0.12-0.26 right). Full log: [`docs/experiments.md`](docs/experiments.md); rules: [`docs/cross_lab_test.md`](docs/cross_lab_test.md).
- **New-lab test (Trujillo et al. 2019 organoids, UCSD, run once, plan fixed in advance, 2026-11-24):** here activity rises with age, as in KCL, and the 9-feature models transfer: "which is older" 0.893 for logistic regression and 0.888 for the network + features model (95% intervals well above 0.5, every well), 0.70 on gaps in KCL's range. The network alone gets 0.25: these recordings are far busier than anything it was trained on (89% above the busiest training recording), and its score falls again at such levels. Thinning every recording to familiar levels brings it to 0.73 (checked afterwards, 2026-12-27). No network beats the features here; what carries across labs is "activity rises with age", while that holds.
- **Disease classification (Mossink et al. 2021, donor lines never seen in training):** activity separates patient lines from controls (control-vs-disease AUC 0.69-0.73 over 14 development lines; 0.92-0.96 on the 3 reserved lines, but only one of them is a control), but not Kleefstra syndrome from MELAS, which the models swap. The three-class score is 0.63-0.64 in development and near chance on the final test (0.27 and 0.37, chance 0.33).
- **Responses to stimulation (DANDI:001336):** the app now reports, for each pulse, whether it evoked a response, how many spikes, how fast and on which electrodes. Counting spikes is enough to detect evoked activity (ROC AUC 0.94-0.98, development data, leave-one-organoid-out); the network adds nothing. The held-out organoid SO1 has no stimulus channel, so this part has no final test.

## Setup

Requires **Python 3.10–3.12** (3.12 recommended). Python 3.13+ is not supported yet because some spikeinterface dependencies have no prebuilt macOS builds for it. macOS ships Python 3.9, which is too old, so install 3.12 from python.org first.

```bash
git clone https://github.com/PashaHax/organoid-signal-decoder.git
cd organoid-signal-decoder

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt   # or requirements-lock.txt for the exact versions behind the results

pytest
```

On an NVIDIA GPU machine, install the CUDA build of PyTorch first (see pytorch.org), then the rest of the requirements. Training picks CUDA, then Apple MPS, then CPU.

**Only for converting KCL `.raw` files yourself:** MATLAB (free through NYIT) and Axion's official loader:

```bash
git clone https://github.com/axionbio/AxionFileLoader third_party/AxionFileLoader
```

## Usage

**Download data from DANDI.** Always list first to see file sizes. Downloads over 10 GB are refused unless you raise `--max-gb`.

```bash
python scripts/download_dandi.py 001603 --match sub-HO --exclude _ecephys --max-gb 2
python scripts/download_dandi.py 001336 --match sub-BO2/ --max-gb 1
```

**Convert everything to spike trains.**

```bash
python scripts/build_spike_cache.py                 # all downloaded NWB files -> data/processed/spikes/
python scripts/build_kcl_cache.py --figshare        # all 48 KCL plates: download, verify, convert, delete (~138 GB streamed, resumable)
python scripts/check_axion_reader.py FILE.raw       # Python reader vs Axion's MATLAB loader
python scripts/build_spike_cache.py                 # again, to add the KCL wells to the manifest
```

**Inspect a recording.**

```bash
python scripts/first_look.py path/to/file.nwb
python scripts/check_evoked.py path/to/file.nwb     # are post-stimulation spikes real or artifact?
python scripts/build_event_windows.py               # 001336: evoked vs matched spontaneous windows
```

**Baseline, pretraining, training.**

```bash
python scripts/kcl_baseline.py                      # developmental age from activity features, leave-one-batch-out
python -m src.training.pretrain --steps 3000        # pretrain the encoder on 001603 -> checkpoints/spike_encoder.pt
python scripts/run_kcl_experiments.py               # pretrained / from scratch / frozen, 3 seeds each, with a summary
python scripts/run_kcl_experiments.py --quick       # short runs that only check the pipeline works

# current best: pretrain one encoder per fold on all data, then the whole-well model on KCL age
python -m src.training.pretrain --datasets 001603 mossink2021 kcl --exclude-kcl-batch 1 --out checkpoints/enc_multi_excl1.pt
python -m src.training.pretrain --datasets 001603 mossink2021 kcl --exclude-kcl-batch 2 --out checkpoints/enc_multi_excl2.pt
python scripts/run_kcl_experiments.py --variants well_frozen --ckpt "checkpoints/enc_multi_excl{batch}.pt"
python scripts/kcl_window_diagnostic.py              # why 5 s windows aren't enough (no training)
python scripts/summarize_kcl_results.py             # rank every result into docs/experiments.md
python -m src.training.mossink_disease               # disease classification, leave one donor line out
python scripts/stim_benchmark.py                     # detecting responses to stimulation (DANDI:001336)
```

**Serve the API:**

```bash
uvicorn src.api.main:app --reload
# docs at http://127.0.0.1:8000/docs
```

## Project structure

```
organoid-signal-decoder/
├── src/
│   ├── data/
│   │   ├── spike_format.py    # SpikeRecording: the shared format; NWB -> spikes (raw voltage, units, binned rasters)
│   │   ├── axion.py           # Axion .raw reader (header via Axion's MATLAB loader, samples memory-mapped)
│   │   ├── kcl.py             # KCL wells, labels, per-well activity features, well selection
│   │   ├── windows.py         # event-locked windows (evoked vs matched spontaneous)
│   │   ├── pretrain.py        # random windows, masking, duplicate removal for pretraining
│   │   ├── nwb_loader.py      # NWB (DANDI): raw voltage or spike-sorted units, unit-aware
│   │   ├── loader.py          # .h5 / .mat recordings
│   │   └── preprocessing.py   # filtering, stim detection, artifact blanking, spike detection, binning
│   ├── models/
│   │   ├── spike_encoder.py   # channel-count-independent encoder (axial attention over time and units)
│   │   ├── baseline.py        # logistic regression / random forest on hand-crafted features
│   │   └── cnn.py             # early fixed-channel CNN (kept for the original pipeline)
│   ├── training/
│   │   ├── pretrain.py        # self-supervised pretraining with held-out-organoid validation
│   │   ├── finetune_kcl.py    # encoder + head on KCL, leave-one-batch-out
│   │   └── train.py, evaluate.py
│   └── api/                   # FastAPI: NWB-only uploads, validation, /analyze, /health
├── scripts/                   # downloads, conversion, checks, baselines, experiment runner
├── data/
│   ├── datasets.md            # dataset registry, split roles, known quirks
│   ├── raw/                   # gitignored
│   └── processed/             # gitignored
├── NOTES.md                   # current status, verified findings, commands
├── docs/TASKS.md              # open team tasks
├── tests/
├── site/                      # project landing page (static HTML, open site/index.html in a browser)
└── frontend/                  # React app (planned)
```

## Status and roadmap

**Done**
- Shared spike-train format and cache for all datasets, with duplicate-recording detection
- Stimulation event detection and artifact blanking, verified on DANDI:001336; event-locked windows
- KCL: Axion `.raw` conversion validated against Axion's software; all 48 plates converted
- Per-well activity features and leave-one-batch-out baselines (cell line vs developmental age)
- Channel-count-independent encoder with self-supervised pretraining (v2: rate input, 5 s windows)
- KCL training script and experiment runner (pretrained vs from scratch vs frozen, multiple seeds)
- Full GPU comparison: window-level encoder, CNN, whole-well model; per-fold pretraining on 001603 + Mossink + KCL
- Paired model and final tests: KCL batch 3 and the cross-lab test on DANDI:001872, each run once
- Disease classification on Mossink et al. 2021, with its final test
- Responses to stimulation: analysis, benchmark, and the `stimulation` block in the API's `/analyze`

**Next** (team tasks in [`docs/TASKS.md`](docs/TASKS.md))
- Web app: the upload tool, "which recording is older?" with its confidence, and a warning for recordings unlike the training data
- Final report and presentation
- A second cross-lab test, if a lab shares repeated recordings of the same cultures at known ages

**Later**
- Fine-tuning on a user's own labels in the web app
- Check spike detection on the very quiet day-6 KCL recordings

## Team

NYIT senior project, 2026–2027.

Contributors:
- **Guri** (project lead): data pipeline, models, experiments, evaluation
- **Sheikh** ([@sheikhmshadid](https://github.com/sheikhmshadid)): glossary, API guide, automatic tests on GitHub, preprocessing tests
- **Ayloxity**: project landing page (`site/`)
