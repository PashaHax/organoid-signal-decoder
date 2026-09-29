# Organoid Signal Decoder

A deep learning system that decodes raw electrophysiological signal from neural organoid recordings into classified activity patterns.

Brain organoids grown on multi-electrode arrays (MEAs) produce dense, noisy, multi-channel voltage traces. This project turns those raw recordings into something interpretable: it filters the signal, detects spikes on every electrode, converts them into binned spike trains, and classifies short windows of network activity. The first target is binary, telling **stimulated** activity apart from **baseline** (spontaneous) activity, with the pipeline designed to extend to richer activity classes such as bursting regimes or stimulus identity.

## How it works

```
raw MEA file (.h5 / .mat)
   │  src/data/loader.py         load traces → (channels, samples) + sampling rate
   ▼
bandpass 300–3000 Hz              isolate the spike band
   │  src/data/preprocessing.py
   ▼
threshold spike detection         robust −5σ threshold per channel, 1 ms refractory
   ▼
binned spike trains               10 ms bins → (channels, bins)
   ▼
1 s windows                       (n_windows, channels, bins)
   │
   ├──► hand-crafted features ──► sklearn baseline (logistic regression / random forest)
   │
   └──► 1D CNN (electrodes as input channels) ──► baseline vs stimulated
```

Two model tracks run side by side on purpose. The **sklearn baseline** (`src/models/baseline.py`) uses interpretable features like firing rate, fraction of active electrodes, burstiness, and peak population rate. The **1D CNN** (`src/models/cnn.py`) learns directly from the spatiotemporal spike-train windows. If the CNN can't beat the baseline, that's a finding in itself.

A **FastAPI** service (`src/api/main.py`) exposes the pipeline: upload a recording to `/analyze` and get per-window predictions back. A React frontend will sit on top of it later.

## Setup

Requires **Python 3.10-3.12** (3.12 recommended). Python 3.13+ is not supported yet because some spikeinterface dependencies have no prebuilt macOS builds for 3.14. macOS ships Python 3.9, which is too old, so install 3.12 from python.org first.

```bash
git clone <repo-url> organoid-signal-decoder
cd organoid-signal-decoder

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

**PyTorch note:** the default `pip install torch` works on macOS (Apple Silicon uses the `mps` backend automatically). On a machine with an NVIDIA GPU, install the CUDA build first by following the selector at https://pytorch.org/get-started/locally/, then install the rest of the requirements. The training script picks CUDA, then MPS, then CPU.

Verify everything works:

```bash
pytest
```

The tests run on synthetic recordings, so they pass without any real data.

## Usage

**1. Add data.** Put raw recordings in `data/raw/`. Supported formats are HDF5 (`.h5`, `.hdf5`) and MATLAB (`.mat`, including v7.3). The loader looks for a trace array under common names (`data`, `traces`, `signal`, `raw`, `ChannelData`) and the sampling rate under `fs` / `sampling_rate`. If your files use a different layout, add the key names to `TRACE_KEYS` / `FS_KEYS` in `src/data/loader.py`, or pass `fs=` explicitly.

**2. Explore.** Open the notebook to sanity check a recording:

```bash
jupyter lab notebooks/01_explore_raw_data.ipynb
```

**3. Preprocess.** Run each recording through `preprocess_recording()` and save the stacked windows plus labels as `data/processed/X.npy` (float32, `(n_windows, channels, bins)`) and `data/processed/y.npy` (int, `0 = baseline`, `1 = stimulated`).

**4. Train.**

```bash
python -m src.training.train --epochs 20
```

The best checkpoint by validation F1 is saved to `checkpoints/spike_cnn.pt`. Metrics are accuracy, macro F1, and the confusion matrix (`src/training/evaluate.py`).

**5. Serve.**

```bash
uvicorn src.api.main:app --reload
curl -F "file=@data/raw/example.h5" http://127.0.0.1:8000/analyze
```

Interactive docs live at http://127.0.0.1:8000/docs. If no checkpoint exists yet, `/analyze` still returns recording metadata and window counts with an empty prediction list.

## Project structure

```
organoid-signal-decoder/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── data/
│   │   ├── loader.py          # load .h5/.mat MEA recordings into a Recording object
│   │   └── preprocessing.py   # bandpass, spike detection, binning, windowing, features
│   ├── models/
│   │   ├── baseline.py        # logistic regression / random forest on hand-extracted features
│   │   └── cnn.py             # PyTorch 1D CNN for spike-train classification
│   ├── training/
│   │   ├── train.py           # training loop
│   │   └── evaluate.py        # accuracy, F1, confusion matrix
│   └── api/
│       └── main.py            # FastAPI app with /analyze and /health
├── data/
│   ├── raw/                   # raw MEA files (gitignored)
│   └── processed/             # preprocessed arrays (gitignored)
├── notebooks/
│   └── 01_explore_raw_data.ipynb
├── tests/
│   └── test_smoke.py          # end-to-end tests on synthetic data
└── frontend/                  # React app (planned)
```

## Known limitations and next steps

- **Data leakage:** `train.py` currently uses a random window-level split. Windows from the same recording are highly correlated, so once there are multiple recordings or organoids, split by recording to get an honest validation score.
- **Spike detection** is a simple threshold detector. For sorted single units, swap in a sorter through `spikeinterface`.
- **Labels** currently come from how the recording was made (stimulated session vs. baseline session). Aligning labels to stimulus timestamps would allow finer-grained, event-locked classification.
- **Frontend:** a React app for uploading recordings and visualizing rasters and predictions.
