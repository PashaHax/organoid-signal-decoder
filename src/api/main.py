"""FastAPI service: upload an NWB recording, get back activity metrics.

The API accepts exactly one format, NWB. See src/api/validation.py for the checks
and the error codes returned when an upload is rejected.

Run:
    uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.api.validation import CONVERSION_GUIDE, UploadRejected, check_extension, validate_nwb
from src.data.nwb_loader import load_nwb_recording
from src.data.preprocessing import artifact_mask, bandpass, detect_spikes, detect_stim_events

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2048"))
MAX_ANALYZE_S = float(os.getenv("MAX_ANALYZE_S", "300"))  # analyze at most the first N seconds
RESEARCH_NOTICE = "Research use only. Not validated for clinical or diagnostic use."

app = FastAPI(title="Organoid Signal Decoder", version="0.2.0")

# Let the local React dev server (frontend/) call the API. Tighten for deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(UploadRejected)
async def _rejected(_: Request, exc: UploadRejected) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": exc.body})


class ChannelMetrics(BaseModel):
    channel: int
    firing_rate_hz: float
    n_spikes: int


class AnalyzeResponse(BaseModel):
    filename: str
    species: str | None
    n_channels: int
    sampling_rate_hz: float
    duration_s: float
    analyzed_s: float
    n_stim_events: int
    stim_times_s: list[float]
    mean_firing_rate_hz: float
    active_channels: int
    channels: list[ChannelMetrics]
    warnings: list[str]
    notice: str = RESEARCH_NOTICE


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "accepted_formats": [".nwb"], "conversion_guide": CONVERSION_GUIDE}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)) -> AnalyzeResponse:
    """Validate an NWB upload, detect spikes (with stimulation artifacts blanked), return metrics."""
    check_extension(file.filename)

    with tempfile.NamedTemporaryFile(suffix=".nwb", delete=False) as tmp:
        size = 0
        while chunk := await file.read(8 * 1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise UploadRejected(
                    413, "file_too_large", f"Upload exceeds {MAX_UPLOAD_MB} MB.",
                    "Upload a shorter recording or a subset of channels.",
                )
            tmp.write(chunk)
        tmp_path = Path(tmp.name)

    try:
        v = validate_nwb(tmp_path)
        analyzed_s = min(v.duration_s, MAX_ANALYZE_S)
        warnings = list(v.warnings)
        if analyzed_s < v.duration_s:
            warnings.append(f"Only the first {analyzed_s:.0f} s of {v.duration_s:.0f} s were analyzed.")

        rec = load_nwb_recording(tmp_path, series=v.voltage_series, duration_s=analyzed_s)
        events = np.empty(0)
        if v.stim_series:
            stim = load_nwb_recording(tmp_path, series=v.stim_series, duration_s=analyzed_s)
            events = detect_stim_events(stim.traces, stim.fs)
    finally:
        tmp_path.unlink(missing_ok=True)

    filt = bandpass(rec.traces, rec.fs)
    mask = artifact_mask(filt.shape[1], rec.fs, events)
    spikes = detect_spikes(filt, rec.fs, exclude=mask)
    dur = rec.duration_s
    channels = [
        ChannelMetrics(channel=int(ch), firing_rate_hz=round(len(sp) / dur, 3), n_spikes=int(len(sp)))
        for ch, sp in zip(rec.channel_ids, spikes)
    ]
    rates = np.array([c.firing_rate_hz for c in channels])

    return AnalyzeResponse(
        filename=file.filename or "",
        species=v.species,
        n_channels=v.n_channels,
        sampling_rate_hz=v.rate_hz,
        duration_s=round(v.duration_s, 3),
        analyzed_s=round(analyzed_s, 3),
        n_stim_events=len(events),
        stim_times_s=[round(float(e), 4) for e in events],
        mean_firing_rate_hz=round(float(rates.mean()), 3) if len(rates) else 0.0,
        active_channels=int((rates >= 0.1).sum()),  # common MEA convention: >= 0.1 Hz counts as active
        channels=channels,
        warnings=warnings,
    )
