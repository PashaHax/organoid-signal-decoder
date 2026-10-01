# Organoid Signal Decoder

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
4. **Baselines first:** every network result is compared against a random forest on hand-made activity features, scored on exactly the same wells and folds.

## Data

Datasets, versions, split roles, and known quirks are tracked in [`data/datasets.md`](data/datasets.md); current findings are in [`NOTES.md`](NOTES.md).

| Dataset | What it is | Role |
|---|---|---|
| **KCL** (King's College London, [figshare](https://doi.org/10.18742/30394168), CC0) | Dissociated human cerebral organoids, 6 cell lines, 3 batches, Axion 24-well plates; 48 plates = 1152 well recordings, days 6-37 after dissociation | Primary labeled data. **Main task: developmental age** |
| **DANDI:001603** | Human and mouse organoids, MaxWell HD-MEA, curated spike-sorted units | Self-supervised pretraining |
| **DANDI:001336** | Human organoids, shell MEA, electrical stimulation | Development (BO2, BO14); SO1 strictly held out |

Raw data is never committed. Each person downloads their own copy into `data/raw/` (gitignored). The converted spike data for all three datasets is only ~30 MB, so it can simply be copied between machines (see "Training on another machine" in `NOTES.md`).

## Results so far

- **Conversion is validated against vendor software.** Our Python reader for Axion `.raw` files returns exactly the same samples as Axion's official loader, and our per-well spike counts track the KCL authors' published counts (correlation of log counts 0.91-0.996 per plate on days 15-37; 0.81-0.96 on the very quiet day-6 plates).
- **Cell line can't be predicted on an unseen batch** (balanced accuracy 0.13-0.14, chance 0.17), with our features or the authors' 83 published features. Batch effects outweigh cell-line differences.
- **Developmental age can:** on unseen batches, about 0.39 balanced accuracy over days 6/15/22/29 (chance 0.25; development batches 1-2, stable across seeds), within one time point about 75% of the time. **This is the score the network has to beat.**
- **Pretraining learns real structure:** on organoids it never saw, the encoder predicts hidden spikes better than each unit's average rate (+0.86 bits per spike) and better than a population-activity baseline (+0.15). After ~1000 steps it starts memorising the 001603 training organoids, so the best checkpoint is kept; adding KCL to pretraining is the planned fix.

## Setup

Requires **Python 3.10–3.12** (3.12 recommended). Python 3.13+ is not supported yet because some spikeinterface dependencies have no prebuilt macOS builds for it. macOS ships Python 3.9, which is too old, so install 3.12 from python.org first.

```bash
git clone https://github.com/PashaHax/organoid-signal-decoder.git
cd organoid-signal-decoder

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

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

**Next**
- Full training runs on a GPU machine: does the encoder beat the 0.42 age baseline?
- Pretrain on KCL as well (excluding each fold's held-out batch) to stop memorisation
- Check spike detection on the very quiet day-6 KCL recordings

**Later**
- Out-of-distribution warnings
- Web app: upload, metrics, age estimate, fine-tuning on a user's own labels
- Final evaluation on held-out data, reported per organoid

## Team

NYIT senior project, 2026–2027.
