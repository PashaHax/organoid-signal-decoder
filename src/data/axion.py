"""Read raw voltages from Axion Maestro .raw files (the KCL dataset).

Axion's header format is parsed by Axion's own MATLAB AxionFileLoader
(scripts/axion_header.m, run for you through `matlab -batch` and cached as JSON next to
the output). The samples themselves are one contiguous region of little-endian int16
with all channels interleaved per time step, so Python memory-maps them and reads one
well at a time. scripts/check_axion_reader.py checks this against Axion's LoadData.

Setup (once):
    git clone https://github.com/axionbio/AxionFileLoader third_party/AxionFileLoader

Usage:
    f = AxionRawFile("data/raw/kcl/raw/AP2_47plusDIV22.raw")
    f.wells                      # ['A1', 'A2', ...]
    v = f.well_voltage("A1")     # (16, n_samples) float32, volts
    f.electrodes("A1")           # (16, 2) electrode (column, row), same order as v
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.preprocessing import bandpass, detect_spikes
from src.data.spike_format import RecordingMeta, SpikeRecording

REPO = Path(__file__).resolve().parents[2]
# Electrode centre-to-centre spacing by plate type code (AxionFileLoader PlateTypes.m).
# CytoView MEA 24: 4 x 4 electrodes, 350 um apart (Axion datasheet). Unknown plates get no positions.
ELECTRODE_PITCH_UM = {0x1800001: 350.0}
LOADER = REPO / "third_party" / "AxionFileLoader" / "AxionFileLoader"
MATLAB = os.environ.get("MATLAB", "/Applications/MATLAB_R2023b.app/bin/matlab")
HEADER_DIR = Path("data/processed/kcl/headers")


@dataclass
class AxionLayout:
    sampling_frequency: float
    voltage_scale: float  # volts per int16 step
    data_region_start: int  # byte offset of the first sample
    n_channels: int
    n_samples: int
    well_row: np.ndarray  # (n_channels,) 1-based, per interleaved channel
    well_column: np.ndarray
    electrode_column: np.ndarray
    electrode_row: np.ndarray
    plate_type: int

    @classmethod
    def from_header(cls, h: dict, file_size: int) -> "AxionLayout":
        n_ch = len(h["well_row"])
        frame = n_ch * h["sample_size_bytes"]
        checks = {
            "sample type is int16": h["sample_type"] == "Short" and h["sample_size_bytes"] == 2,
            "one channel list per block": h["num_channels_per_block"] == n_ch,
            "one data set per block": h["num_datasets_per_block"] == 1,
            "no per-block headers": h["block_header_size"] == 0,
            "region ends inside the file": h["data_region_start"] + h["data_region_length"] <= file_size,
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"unsupported Axion layout ({', '.join(failed)}): {h}")
        return cls(
            sampling_frequency=float(h["sampling_frequency"]),
            voltage_scale=float(h["voltage_scale"]),
            data_region_start=int(h["data_region_start"]),
            n_channels=n_ch,
            n_samples=int(h["data_region_length"]) // frame,
            well_row=np.asarray(h["well_row"]), well_column=np.asarray(h["well_column"]),
            electrode_column=np.asarray(h["electrode_column"]), electrode_row=np.asarray(h["electrode_row"]),
            plate_type=int(h["plate_type"]),
        )


def read_header(raw_path: str | Path, header_dir: Path = HEADER_DIR) -> dict:
    """Header as JSON, produced by Axion's loader in MATLAB the first time, cached afterwards."""
    raw_path = Path(raw_path).resolve()
    out = Path(header_dir) / f"{raw_path.stem}.json"
    if not out.exists():
        if not LOADER.exists():
            raise FileNotFoundError(f"Axion loader missing: git clone https://github.com/axionbio/AxionFileLoader "
                                    f"{LOADER.parent}")
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = (f"addpath('{REPO / 'scripts'}'); "
               f"axion_header('{raw_path}', '{out.resolve()}', '{LOADER}')")
        # stdin/stdout to files: MATLAB's detached license service otherwise holds pipes open forever.
        with open(out.with_suffix(".log"), "w") as log:
            subprocess.run([MATLAB, "-batch", cmd], stdin=subprocess.DEVNULL, stdout=log, stderr=log, check=True)
    return json.loads(out.read_text())


def well_name(row: int, column: int) -> str:
    return f"{chr(ord('A') + row - 1)}{column}"


class AxionRawFile:
    def __init__(self, path: str | Path, header: dict | None = None) -> None:
        self.path = Path(path)
        h = header if header is not None else read_header(self.path)
        self.layout = AxionLayout.from_header(h, self.path.stat().st_size)
        L = self.layout
        self._data = np.memmap(self.path, dtype="<i2", mode="r", offset=L.data_region_start,
                               shape=(L.n_samples, L.n_channels))
        names = [well_name(r, c) for r, c in zip(L.well_row, L.well_column)]
        self._well_channels: dict[str, np.ndarray] = {}
        for w in sorted(set(names), key=lambda s: (s[0], int(s[1:]))):
            idx = np.flatnonzero(np.array(names) == w)
            # electrodes in a fixed order: by row, then column
            self._well_channels[w] = idx[np.lexsort((L.electrode_column[idx], L.electrode_row[idx]))]

    @property
    def fs(self) -> float:
        return self.layout.sampling_frequency

    @property
    def duration_s(self) -> float:
        return self.layout.n_samples / self.fs

    @property
    def wells(self) -> list[str]:
        return list(self._well_channels)

    def electrodes(self, well: str) -> np.ndarray:
        """(n, 2) electrode (column, row), 1-based, in the same order as well_voltage's rows."""
        idx = self._well_channels[well]
        return np.column_stack([self.layout.electrode_column[idx], self.layout.electrode_row[idx]])

    def well_voltage(self, well: str, start_s: float = 0.0, stop_s: float | None = None) -> np.ndarray:
        """(n_electrodes, n_samples) float32 volts for one well."""
        a = int(round(start_s * self.fs))
        b = self.layout.n_samples if stop_s is None else int(round(stop_s * self.fs))
        raw = self._data[a:b, self._well_channels[well]]
        return (raw.T.astype(np.float32) * np.float32(self.layout.voltage_scale))


def well_spike_recording(f: AxionRawFile, well: str, subject: str, labels: dict | None = None,
                         k: float = 6.0) -> SpikeRecording:
    """Threshold-detect spikes on every electrode of one well, one electrode at a time.

    k=6 matches Axion's usual 6-SD adaptive threshold, so rates are comparable with the
    Neural Metrics well averages the KCL authors published.
    """
    spikes = []
    for trace in f.well_voltage(well):
        spikes.append(detect_spikes(bandpass(trace[None, :], f.fs), f.fs, k=k)[0] / f.fs)
    pitch = ELECTRODE_PITCH_UM.get(f.layout.plate_type)
    positions = (f.electrodes(well) - 1) * pitch if pitch else None
    extra = {"plate_type": f.layout.plate_type, "well": well, "threshold_k": k, **(labels or {})}
    return SpikeRecording(
        spike_times=spikes,
        duration_s=f.duration_s,
        positions_um=positions,
        meta=RecordingMeta("kcl", subject, f"{f.path.stem}_{well}", "Homo sapiens", None,
                           "threshold_detected", str(f.path), f.fs, extra),
    )
