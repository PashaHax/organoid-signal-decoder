# Organoid Signal Decoder

A deep learning system that decodes raw electrophysiological signal from neural organoid multi-electrode array (MEA) recordings into classified activity patterns, built to work on **other labs' recordings**, not just the datasets it was trained on.

Brain organoids on MEAs produce dense, noisy, multi-channel voltage traces, and every lab records them differently: different hardware (3-electrode shell MEAs up to ~1000-electrode MaxWell HD-MEAs), sampling rates, units, and stimulation protocols. Most models trained on one lab's data break on the next. This project is designed for cross-dataset generalization from the start, so a researcher can upload their own recording, get standard activity metrics and decoded activity patterns, and fine-tune a small classifier on their own labels.

> **Research use only.** This is a student research project. Outputs are not validated for clinical or diagnostic use.

## Approach

```
recording (NWB / HDF5 / MAT, any electrode count, any sampling rate)
   │
   ▼  load + unit handling            src/data/loader.py, src/data/nwb_loader.py
   ▼  bandpass 300-3000 Hz
   ▼  stimulation artifact blanking   pulse times from the stim channel, blank -10 to +50 ms
   ▼  threshold spike detection       noise-relative threshold per electrode
   ▼  spike trains, fixed bin width   the shared format every dataset is converted to
   │
   ├──► standard MEA metrics          firing rate, bursts, synchrony
   ├──► channel-count-independent encoder, self-supervised pretraining on pooled data
   │        └──► small task head, trainable on a user's own labels
   └──► out-of-distribution check     warn when a recording looks unlike the training data
```

Key design decisions:

- **Harmonize at the spike-train level, not raw voltage.** Spike times are the one representation every dataset can produce, including ones that only publish spike-sorted units. Resampling becomes binning everything at the same width.
- **Channel-count independence.** A per-electrode encoder plus pooling, so the same model accepts 3 or 1000 electrodes.
- **Pretrain, then fine-tune.** Self-supervised pretraining on pooled unlabeled recordings, then a small head trained per task. The web app exposes that head so users can train on their own labels.
- **Stimulation artifacts are handled explicitly.** Artifacts are blanked using the recorded stimulus waveform. The response after each pulse is kept, because it is real evoked activity (verified by waveform shape and cross-electrode timing; see `scripts/check_evoked.py`).

## Evaluation

Generalization is the claim, so evaluation is built to test it:

1. **Leave-one-organoid-out:** all recordings from one organoid stay in the same fold. Windows from one recording are never split across train and test.
2. **Leave-one-dataset-out:** during development, rotate which dataset is held out.
3. **Fully held-out dataset:** never used for pretraining, model selection, or tuning. Only touched for the final report, with results reported **per organoid**.

## Data

Datasets, their roles in the split, versions, and known quirks are tracked in [`data/datasets.md`](data/datasets.md). Current plan:

| Dataset | Role |
|---|---|
| KCL | Primary labeled training data |
| DANDI:001336 (human organoids, shell MEA, electrical stimulation) | Held-out test set (candidate) |
| DANDI:001603 (human + mouse organoids, MaxWell HD-MEA) | Pretraining, subset |

Raw data is never committed. Each person downloads their own copy into `data/raw/` (gitignored).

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

## Usage

**Download data from DANDI.** Always list first to see file sizes. Downloads over 10 GB are refused unless you raise `--max-gb`.

```bash
python scripts/download_dandi.py 001336 --list
python scripts/download_dandi.py 001336 --smallest 1
python scripts/download_dandi.py 001336 --match sub-BO14 --max-gb 30
```

**Inspect a recording.** Prints series, units, stimulation times, noise levels, and spike rates with and without artifact blanking, and saves a plot to `data/processed/`.

```bash
python scripts/first_look.py path/to/file.nwb
python scripts/check_evoked.py path/to/file.nwb     # are post-stimulation spikes real or artifact?
```

**Train** (current baseline pipeline, expects `data/processed/X.npy` and `y.npy`):

```bash
python -m src.training.train --epochs 20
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
│   │   ├── loader.py          # .h5 / .mat recordings
│   │   ├── nwb_loader.py      # NWB (DANDI): raw voltage or spike-sorted units, unit-aware
│   │   └── preprocessing.py   # filtering, stim detection, artifact blanking, spikes, binning, features
│   ├── models/
│   │   ├── baseline.py        # logistic regression / random forest on hand-crafted features
│   │   └── cnn.py             # 1D CNN (fixed channel count; to be replaced, see roadmap)
│   ├── training/              # training loop, metrics (accuracy, F1, confusion matrix)
│   └── api/main.py            # FastAPI: /analyze, /health
├── scripts/
│   ├── download_dandi.py      # list / download NWB files from DANDI
│   ├── first_look.py          # quick-look report + plot for one recording
│   └── check_evoked.py        # evoked activity vs artifact check
├── data/
│   ├── datasets.md            # dataset registry, split roles, known quirks
│   ├── raw/                   # gitignored
│   └── processed/             # gitignored
├── notebooks/
├── tests/
└── frontend/                  # React app (planned)
```

## Status and roadmap

**Done**
- Project scaffold, tests, FastAPI skeleton
- Loaders for HDF5, MAT, and NWB (raw voltage and spike-sorted units)
- DANDI downloader and dataset registry
- Stimulation event detection and artifact blanking, verified on DANDI:001336

**Next**
- Confirm evoked-response findings on a second organoid and stimulation level
- Shared spike-train format and event-locked windowing across datasets
- Load KCL into the same format
- Noise-based amplitude normalization (declared units are not always reliable)

**Later**
- Channel-count-independent encoder and self-supervised pretraining
- Leave-one-organoid-out and leave-one-dataset-out evaluation harness
- Standard MEA metrics (firing rate, bursts, synchrony) and out-of-distribution warnings
- React frontend with upload, metrics, and user fine-tuning

## Team

NYIT senior project, 2026–2027.
