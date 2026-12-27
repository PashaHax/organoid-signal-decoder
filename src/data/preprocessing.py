"""Filtering, spike detection, binning, and windowing for MEA recordings."""

from __future__ import annotations

import numpy as np
from scipy import signal

from src.data.loader import Recording


def bandpass(traces: np.ndarray, fs: float, low: float = 300.0, high: float = 3000.0, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth bandpass, the usual spike band for extracellular recordings."""
    high = min(high, 0.45 * fs)
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, traces, axis=-1).astype(np.float32)


def detect_stim_events(stim: np.ndarray, fs: float, rel_threshold: float = 0.5, merge_ms: float = 50.0) -> np.ndarray:
    """Find stimulation onsets (seconds) from a stimulus waveform, e.g. an NWB ES_STIM series.

    A sample counts as "stimulating" when |stim| on any channel exceeds rel_threshold * max|stim|.
    Pulses closer than merge_ms are merged into one event (one biphasic pulse = one event).
    """
    mag = np.abs(np.atleast_2d(stim)).max(axis=0)
    if mag.max() == 0:
        return np.empty(0)
    active = np.flatnonzero(mag > rel_threshold * mag.max())
    gap = int(merge_ms * fs / 1000)
    starts = active[np.concatenate(([True], np.diff(active) > gap))]
    return starts / fs


def artifact_mask(n_samples: int, fs: float, event_times_s, pre_ms: float = 10.0, post_ms: float = 50.0) -> np.ndarray:
    """Boolean mask, True where samples fall inside [event - pre_ms, event + post_ms]."""
    mask = np.zeros(n_samples, dtype=bool)
    pre, post = int(pre_ms * fs / 1000), int(post_ms * fs / 1000)
    for t in np.asarray(event_times_s):
        i = int(t * fs)
        mask[max(0, i - pre) : min(n_samples, i + post)] = True
    return mask


def detect_spikes(
    filtered: np.ndarray,
    fs: float,
    k: float = 5.0,
    refractory_ms: float = 1.0,
    exclude: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Threshold-crossing spike detection per channel.

    Threshold = -k * sigma, with sigma estimated robustly as median(|x|) / 0.6745.
    `exclude` is an optional boolean mask over samples (e.g. from artifact_mask): excluded
    samples are ignored both when estimating sigma and when detecting crossings. A trace that is
    already below threshold when an excluded stretch ends (the tail of an artifact) has no
    visible crossing, so it isn't counted as a spike.
    Returns a list of spike sample indices, one array per channel.
    """
    if exclude is not None and exclude.any():
        keep = ~exclude
        sigma = np.median(np.abs(filtered[:, keep]), axis=-1, keepdims=True) / 0.6745
    else:
        sigma = np.median(np.abs(filtered), axis=-1, keepdims=True) / 0.6745
    below = filtered < -k * sigma
    if exclude is not None:
        below[:, exclude] = False
    refractory = max(1, int(refractory_ms * fs / 1000))
    spikes = []
    for ch in below:
        onsets = np.flatnonzero(ch[1:] & ~ch[:-1]) + 1
        if exclude is not None:
            onsets = onsets[~exclude[onsets - 1]]
        if onsets.size:
            keep = np.concatenate(([True], np.diff(onsets) > refractory))
            onsets = onsets[keep]
        spikes.append(onsets)
    return spikes


def bin_spike_trains(spikes: list[np.ndarray], n_samples: int, fs: float, bin_ms: float = 10.0) -> np.ndarray:
    """Convert spike indices into a (n_channels, n_bins) count matrix."""
    bin_size = int(bin_ms * fs / 1000)
    n_bins = n_samples // bin_size
    out = np.zeros((len(spikes), n_bins), dtype=np.float32)
    for i, idx in enumerate(spikes):
        b = idx // bin_size
        b = b[b < n_bins]
        np.add.at(out[i], b, 1)
    return out


def make_windows(binned: np.ndarray, window_bins: int, stride_bins: int | None = None) -> np.ndarray:
    """Slice a (channels, bins) matrix into (n_windows, channels, window_bins)."""
    stride_bins = stride_bins or window_bins
    n = (binned.shape[1] - window_bins) // stride_bins + 1
    if n <= 0:
        return np.empty((0, binned.shape[0], window_bins), dtype=binned.dtype)
    return np.stack([binned[:, i * stride_bins : i * stride_bins + window_bins] for i in range(n)])


def preprocess_recording(rec: Recording, bin_ms: float = 10.0, window_s: float = 1.0) -> np.ndarray:
    """Full pipeline: raw traces -> windows of binned spike counts, shape (n_windows, channels, bins)."""
    filtered = bandpass(rec.traces, rec.fs)
    spikes = detect_spikes(filtered, rec.fs)
    binned = bin_spike_trains(spikes, rec.traces.shape[1], rec.fs, bin_ms=bin_ms)
    window_bins = int(window_s * 1000 / bin_ms)
    return make_windows(binned, window_bins)


def extract_features(windows: np.ndarray) -> np.ndarray:
    """Hand-crafted per-window features for the sklearn baseline.

    Per window: mean/std firing across channels, fraction of active channels,
    burstiness (Fano factor of population rate), and peak population rate.
    """
    counts = windows.sum(axis=-1)  # (n_windows, channels)
    pop_rate = windows.sum(axis=1)  # (n_windows, bins)
    pop_mean = pop_rate.mean(axis=-1)
    fano = np.divide(pop_rate.var(axis=-1), pop_mean, out=np.zeros_like(pop_mean), where=pop_mean > 0)
    return np.column_stack(
        [
            counts.mean(axis=1),
            counts.std(axis=1),
            (counts > 0).mean(axis=1),
            fano,
            pop_rate.max(axis=-1),
        ]
    ).astype(np.float32)
