"""Load raw MEA recordings from .h5 or .mat files into a common in-memory format."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import scipy.io

# Common dataset / variable names used by MEA acquisition software exports.
# Extend these as you encounter new file layouts.
TRACE_KEYS = ("data", "traces", "signal", "raw", "ChannelData")
FS_KEYS = ("fs", "sampling_rate", "sample_rate", "SamplingRate")


@dataclass
class Recording:
    """A multi-electrode recording.

    traces: float32 array of shape (n_channels, n_samples)
    fs: sampling rate in Hz
    """

    traces: np.ndarray
    fs: float
    channel_ids: list[int] = field(default_factory=list)
    source: str | None = None
    unit: str = "uV"  # physical unit of `traces` after loading

    def __post_init__(self) -> None:
        if self.traces.ndim != 2:
            raise ValueError(f"traces must be 2D (channels, samples), got {self.traces.shape}")
        if not self.channel_ids:
            self.channel_ids = list(range(self.traces.shape[0]))

    @property
    def n_channels(self) -> int:
        return self.traces.shape[0]

    @property
    def duration_s(self) -> float:
        return self.traces.shape[1] / self.fs


def _orient(traces: np.ndarray) -> np.ndarray:
    """Force (channels, samples) orientation, assuming samples >> channels."""
    traces = np.asarray(traces, dtype=np.float32)
    if traces.shape[0] > traces.shape[1]:
        traces = traces.T
    return traces


def _load_h5(path: Path, fs: float | None) -> Recording:
    with h5py.File(path, "r") as f:
        key = next((k for k in TRACE_KEYS if k in f), None)
        if key is None:
            raise KeyError(f"No trace dataset found in {path}. Top-level keys: {list(f.keys())}")
        traces = _orient(f[key][()])
        if fs is None:
            for k in FS_KEYS:
                if k in f.attrs:
                    fs = float(f.attrs[k])
                    break
                if k in f:
                    fs = float(np.squeeze(f[k][()]))
                    break
    if fs is None:
        raise ValueError(f"Sampling rate not found in {path}; pass fs explicitly.")
    return Recording(traces=traces, fs=fs, source=str(path))


def _load_mat(path: Path, fs: float | None) -> Recording:
    try:
        mat = scipy.io.loadmat(path, squeeze_me=True)
    except NotImplementedError:
        # MATLAB v7.3 files are HDF5 under the hood.
        return _load_h5(path, fs)
    key = next((k for k in TRACE_KEYS if k in mat), None)
    if key is None:
        keys = [k for k in mat if not k.startswith("__")]
        raise KeyError(f"No trace variable found in {path}. Variables: {keys}")
    traces = _orient(mat[key])
    if fs is None:
        fs = next((float(mat[k]) for k in FS_KEYS if k in mat), None)
    if fs is None:
        raise ValueError(f"Sampling rate not found in {path}; pass fs explicitly.")
    return Recording(traces=traces, fs=fs, source=str(path))


def load_recording(path: str | Path, fs: float | None = None) -> Recording:
    """Load an MEA recording from a .h5/.hdf5 or .mat file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".h5", ".hdf5"}:
        return _load_h5(path, fs)
    if suffix == ".mat":
        return _load_mat(path, fs)
    raise ValueError(f"Unsupported file type: {suffix} (expected .h5, .hdf5, or .mat)")
