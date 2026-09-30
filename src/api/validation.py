"""Validate uploaded recordings before any processing.

The public API accepts exactly one format: NWB (Neurodata Without Borders), the
community standard used by DANDI. Every rejection returns a machine-readable
`code`, a human-readable `message`, and a `hint` telling the user how to fix it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py

from src.data.nwb_loader import inspect_nwb

CONVERSION_GUIDE = "https://neuroconv.readthedocs.io"
MIN_DURATION_S = 10.0
MIN_RATE_HZ = 10_000.0  # spike detection needs at least ~10 kHz sampling
STIM_SERIES_NAMES = ("ES_STIM", "stim", "stimulus")


class UploadRejected(Exception):
    """Raised when an upload fails validation. Carries a structured error body."""

    def __init__(self, status_code: int, code: str, message: str, hint: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = {"code": code, "message": message, "hint": hint}


@dataclass
class ValidatedRecording:
    path: Path
    voltage_series: str
    stim_series: str | None
    n_channels: int
    rate_hz: float
    duration_s: float
    species: str | None
    warnings: list[str] = field(default_factory=list)


def check_extension(filename: str | None) -> None:
    suffix = Path(filename or "").suffix.lower()
    if suffix != ".nwb":
        raise UploadRejected(
            415,
            "unsupported_format",
            f"Only NWB files (.nwb) are accepted; got {suffix or 'no extension'!r}.",
            f"Convert your recording to NWB first. NeuroConv supports most MEA systems: {CONVERSION_GUIDE}",
        )


def validate_nwb(path: Path) -> ValidatedRecording:
    """Open the file and check it has what the pipeline needs."""
    if not h5py.is_hdf5(path):
        raise UploadRejected(
            422,
            "not_nwb",
            "The file has a .nwb extension but is not a valid NWB/HDF5 file.",
            "Re-export the file, or check it was not truncated during upload. "
            "Zarr-backed NWB is not supported yet; use the HDF5 backend.",
        )
    try:
        info = inspect_nwb(path)
    except Exception as e:  # pynwb raises many different error types on malformed files
        raise UploadRejected(
            422,
            "unreadable_nwb",
            f"The NWB file could not be read: {type(e).__name__}: {e}",
            "Validate the file with `nwbinspector` and fix any reported errors.",
        ) from e

    series = info["electrical_series"]
    stim_series = next((s["name"] for s in series if s["name"] in STIM_SERIES_NAMES), None)
    voltage = [s for s in series if s["name"] != stim_series]
    if not voltage:
        hint = (
            "This file only has spike-sorted units. Upload the raw voltage recording "
            "(an ElectricalSeries in `acquisition`); sorted-units support is planned."
            if info["n_units"]
            else "Add the raw extracellular voltage as an ElectricalSeries in `acquisition`."
        )
        raise UploadRejected(422, "no_voltage_data", "No raw voltage recording (ElectricalSeries) found.", hint)

    v = max(voltage, key=lambda s: s["n_channels"])
    if not v["rate_hz"] or v["rate_hz"] < MIN_RATE_HZ:
        raise UploadRejected(
            422,
            "sampling_rate_too_low",
            f"Sampling rate is {v['rate_hz']} Hz; at least {MIN_RATE_HZ:.0f} Hz is needed to detect spikes.",
            "Upload the full-bandwidth recording, not a downsampled or LFP-only export.",
        )
    if v["duration_s"] < MIN_DURATION_S:
        raise UploadRejected(
            422,
            "recording_too_short",
            f"Recording is {v['duration_s']:.1f} s; at least {MIN_DURATION_S:.0f} s is needed.",
            "Upload a longer recording.",
        )

    warnings = []
    unit = (v.get("unit") or "").lower()
    if unit and unit not in {"volts", "volt", "v", "millivolts", "mv", "microvolts", "uv", "µv"}:
        warnings.append(f"Unrecognized voltage unit {v['unit']!r}; amplitudes are reported unscaled.")
    if len(voltage) > 1:
        warnings.append(f"Multiple voltage series found; analyzed {v['name']!r} (most channels).")
    if stim_series is None:
        warnings.append("No stimulus series found; stimulation artifacts will not be blanked.")

    return ValidatedRecording(
        path=path,
        voltage_series=v["name"],
        stim_series=stim_series,
        n_channels=v["n_channels"],
        rate_hz=v["rate_hz"],
        duration_s=v["duration_s"],
        species=info["species"],
        warnings=warnings,
    )
