"""FastAPI service: upload an NWB recording, get back activity metrics.

The API accepts exactly one format, NWB. See src/api/validation.py for the checks
and the error codes returned when an upload is rejected. Recordings with stimulation
pulses also get a response summary (src/analysis/stim_response.py).

Run:
    uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.analysis.stim_response import (ALPHA, EVOKED_START_MS, EVOKED_STOP_MS, pulse_responses,
                                        summarize_responses)
from src.api.validation import CONVERSION_GUIDE, UploadRejected, check_extension, validate_nwb
from src.data.nwb_loader import load_nwb_recording
from src.data.preprocessing import artifact_mask, bandpass, detect_spikes, detect_stim_events
from src.data.spike_format import RecordingMeta, SpikeRecording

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


class PulseResult(BaseModel):
    time_s: float
    evoked_spikes: int
    spontaneous_mean: float
    p_value: float
    responded: bool
    latency_ms: float | None
    channels_responding: list[int]


class ChannelResponses(BaseModel):
    channel: int
    pulses_responded: int


class StimulationSummary(BaseModel):
    n_pulses_scored: int  # pulses with a complete evoked window (no other pulse in it) and a baseline to compare with
    n_responded: int
    response_probability: float | None
    evoked_spikes_mean: float | None
    spontaneous_mean: float | None
    latency_ms_median: float | None
    channels: list[ChannelResponses]
    pulses: list[PulseResult]
    method: str = (f"Spikes {EVOKED_START_MS:.0f}-{EVOKED_STOP_MS:.0f} ms after each pulse (after the artifact blank) "
                   f"vs matched spontaneous windows from the same recording; a pulse responded if "
                   f"P(X >= count) < {ALPHA} under a Poisson model that allows for how few baseline windows "
                   f"there are. Pulses without a baseline window aren't scored. Latency can't be shorter than the "
                   f"{EVOKED_START_MS:.0f} ms blank.")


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
    stimulation: StimulationSummary | None = None
    warnings: list[str]
    notice: str = RESEARCH_NOTICE


def stimulation_summary(spikes: list[np.ndarray], fs: float, duration_s: float, events: np.ndarray,
                        channel_ids, name: str) -> StimulationSummary | None:
    """Response to each detected pulse (src/analysis/stim_response.py); None without pulses or usable windows."""
    if len(events) == 0:
        return None
    rec = SpikeRecording(spike_times=[np.asarray(sp, dtype=np.float64) / fs for sp in spikes], duration_s=duration_s,
                         meta=RecordingMeta("upload", "upload", name), stim_times_s=np.asarray(events, dtype=np.float64))
    pulses = pulse_responses(rec)
    if not pulses:
        return None
    s = summarize_responses(rec, pulses)
    ids = [int(c) for c in channel_ids]
    return StimulationSummary(
        n_pulses_scored=s["n_pulses_scored"], n_responded=s["n_responded"],
        response_probability=s["response_probability"], evoked_spikes_mean=s["evoked_spikes_mean"],
        spontaneous_mean=s["spontaneous_mean"], latency_ms_median=s["latency_ms_median"],
        channels=[ChannelResponses(channel=c, pulses_responded=int(n)) for c, n in zip(ids, s["electrode_response_counts"])],
        pulses=[PulseResult(time_s=round(p.time_s, 4), evoked_spikes=p.evoked_spikes,
                            spontaneous_mean=round(p.spontaneous_mean, 3), p_value=p.p_value, responded=p.responded,
                            latency_ms=round(p.latency_ms, 1) if p.latency_ms is not None else None,
                            channels_responding=[ids[u] for u in p.electrodes_responding]) for p in pulses],
    )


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
    # Reading and filtering take seconds to minutes: off the event loop, so other requests still get answers.
    return await run_in_threadpool(analyze_file, tmp_path, file.filename or "")


def analyze_file(tmp_path: Path, filename: str) -> AnalyzeResponse:
    """The analysis itself; deletes the temporary file once it is read."""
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
    stimulation = stimulation_summary(spikes, rec.fs, dur, events, rec.channel_ids, filename)
    unscored = len(events) - (stimulation.n_pulses_scored if stimulation else 0)
    if unscored:
        warnings.append(f"{unscored} of {len(events)} stimulation pulses could not be scored: each needs 0.5 s after it "
                        f"without another pulse, and baseline at least 1 s before or 3 s after any pulse.")

    return AnalyzeResponse(
        filename=filename,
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
        stimulation=stimulation,
        warnings=warnings,
    )
