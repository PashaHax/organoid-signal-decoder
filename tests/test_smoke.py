"""Smoke tests on synthetic data so the pipeline stays runnable end to end."""

import h5py
import numpy as np
import torch
from fastapi.testclient import TestClient

from src.api.main import app
from src.data.loader import load_recording
from src.data.preprocessing import extract_features, preprocess_recording
from src.models.baseline import build_baseline
from src.models.cnn import SpikeCNN

FS = 10_000.0


def synthetic_h5(path, n_channels=8, seconds=3.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    traces = rng.normal(0, 5, size=(n_channels, n)).astype(np.float32)
    for ch in range(n_channels):  # inject negative spikes
        idx = rng.choice(n - 20, size=60, replace=False)
        traces[ch, idx] -= 80
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=traces)
        f.attrs["fs"] = FS
    return path


def test_load_and_preprocess(tmp_path):
    rec = load_recording(synthetic_h5(tmp_path / "rec.h5"))
    assert rec.n_channels == 8 and rec.fs == FS
    windows = preprocess_recording(rec, bin_ms=10, window_s=1.0)
    assert windows.shape == (3, 8, 100)
    assert windows.sum() > 0


def test_baseline_fits():
    rng = np.random.default_rng(0)
    windows = rng.poisson(1.0, size=(40, 8, 100)).astype(np.float32)
    X, y = extract_features(windows), np.array([0, 1] * 20)
    build_baseline("rf").fit(X, y).predict(X)


def test_cnn_forward():
    out = SpikeCNN(n_channels=8)(torch.randn(4, 8, 100))
    assert out.shape == (4, 2)


def test_analyze_endpoint(tmp_path):
    path = synthetic_h5(tmp_path / "rec.h5")
    with open(path, "rb") as f:
        r = TestClient(app).post("/analyze", files={"file": ("rec.h5", f)})
    assert r.status_code == 200
    body = r.json()
    assert body["n_channels"] == 8 and body["n_windows"] == 3
