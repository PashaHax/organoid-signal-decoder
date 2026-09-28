"""FastAPI service: upload an MEA recording, get back classified activity windows.

Run:
    uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.data.loader import load_recording
from src.data.preprocessing import preprocess_recording
from src.models.cnn import SpikeCNN
from src.training.evaluate import CLASS_NAMES

ALLOWED_SUFFIXES = {".h5", ".hdf5", ".mat"}
CHECKPOINT = Path(os.getenv("MODEL_CHECKPOINT", "checkpoints/spike_cnn.pt"))

app = FastAPI(title="Organoid Signal Decoder", version="0.1.0")


class WindowPrediction(BaseModel):
    window: int
    label: str
    confidence: float


class AnalyzeResponse(BaseModel):
    filename: str
    n_channels: int
    duration_s: float
    sampling_rate_hz: float
    n_windows: int
    model_loaded: bool
    predictions: list[WindowPrediction]


def load_model() -> SpikeCNN | None:
    if not CHECKPOINT.exists():
        return None
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model = SpikeCNN(n_channels=ckpt["n_channels"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_checkpoint_found": CHECKPOINT.exists()}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...), fs: float | None = None) -> AnalyzeResponse:
    """Accept a raw recording (.h5/.mat), preprocess it, and classify each window.

    `fs` (Hz) can be passed as a query param if the file doesn't store its sampling rate.
    """
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type {suffix!r}")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        rec = load_recording(tmp_path, fs=fs)
    except (KeyError, ValueError, OSError) as e:
        raise HTTPException(status_code=422, detail=f"Could not read recording: {e}") from e
    finally:
        tmp_path.unlink(missing_ok=True)

    windows = preprocess_recording(rec)
    model = load_model()
    predictions: list[WindowPrediction] = []
    if model is not None and len(windows):
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(windows)), dim=1)
        conf, idx = probs.max(dim=1)
        predictions = [
            WindowPrediction(window=i, label=CLASS_NAMES[int(c)], confidence=float(p))
            for i, (c, p) in enumerate(zip(idx, conf))
        ]

    return AnalyzeResponse(
        filename=file.filename or "",
        n_channels=rec.n_channels,
        duration_s=rec.duration_s,
        sampling_rate_hz=rec.fs,
        n_windows=len(windows),
        model_loaded=model is not None,
        predictions=predictions,
    )
