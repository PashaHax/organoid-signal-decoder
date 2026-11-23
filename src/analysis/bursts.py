"""Burst measures from the MEA literature (plan: docs/experiments.md, 2026-11-23, "Mossink: burst measures").

Single-electrode bursts by MaxInterval with Cotterill et al. 2016's defaults (J Neurophysiol 116:306); network
bursts by Frega et al. 2019's rule (Nat Commun 10:4928): an event counts if more than 80% of active electrodes burst
in it. Features: percentage of spikes outside network bursts (PRS), mean electrode burst duration, network bursts per
minute, mean network burst duration, and the CV of the intervals between network bursts.
"""

from __future__ import annotations

import numpy as np

from src.data.kcl import ACTIVE_HZ
from src.data.spike_format import SpikeRecording

BURST_FEATURES = ("prs", "burst_duration_s", "network_bursts_per_min", "network_burst_duration_s", "nibi_cv")
MAX_BEGIN_ISI, MAX_END_ISI, MIN_IBI, MIN_DURATION, MIN_SPIKES = 0.17, 0.30, 0.20, 0.01, 3
NETWORK_SHARE = 0.8


def maxinterval_bursts(t: np.ndarray, max_begin_isi: float = MAX_BEGIN_ISI, max_end_isi: float = MAX_END_ISI,
                       min_ibi: float = MIN_IBI, min_duration: float = MIN_DURATION,
                       min_spikes: int = MIN_SPIKES) -> list[tuple[float, float, int]]:
    """(start, end, n_spikes) per burst: starts on an ISI <= max_begin_isi, continues while ISIs <= max_end_isi;
    bursts closer than min_ibi are merged; then too-short or too-small ones are dropped."""
    t = np.sort(np.asarray(t, dtype=np.float64))
    if len(t) < 2:
        return []
    isi = np.diff(t)
    raw, i = [], 0
    while i < len(isi):
        if isi[i] <= max_begin_isi:
            j = i
            while j + 1 < len(isi) and isi[j + 1] <= max_end_isi:
                j += 1
            raw.append([i, j + 1])  # spike indices first..last
            i = j + 1
        else:
            i += 1
    merged: list[list[int]] = []
    for a, b in raw:
        if merged and t[a] - t[merged[-1][1]] < min_ibi:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(float(t[a]), float(t[b]), b - a + 1) for a, b in merged
            if b - a + 1 >= min_spikes and t[b] - t[a] >= min_duration]


def network_bursts(electrode_bursts: list[list[tuple[float, float, int]]], n_active: int,
                   share: float = NETWORK_SHARE) -> list[tuple[float, float]]:
    """Merge overlapping electrode bursts into events; keep events where more than share of active electrodes burst."""
    if n_active < 3:
        return []
    spans = sorted((s, e, k) for k, bursts in enumerate(electrode_bursts) for s, e, _ in bursts)
    events, out = [], []
    for s, e, k in spans:
        if events and s <= events[-1][1]:
            events[-1][1] = max(events[-1][1], e)
            events[-1][2].add(k)
        else:
            events.append([s, e, {k}])
    for s, e, who in events:
        if len(who) > share * n_active:
            out.append((s, e))
    return out


def burst_features(rec: SpikeRecording) -> np.ndarray:
    """The 5 measures, in BURST_FEATURES order; NaN where undefined (imputed later, like the other features)."""
    active = [s for s in rec.spike_times if len(s) / rec.duration_s >= ACTIVE_HZ] if rec.duration_s else []
    f = dict.fromkeys(BURST_FEATURES, np.nan)
    bursts = [maxinterval_bursts(s) for s in active]
    durations = [e - s for b in bursts for s, e, _ in b]
    if durations:
        f["burst_duration_s"] = float(np.mean(durations))
    nb = network_bursts(bursts, len(active))
    f["network_bursts_per_min"] = len(nb) / (rec.duration_s / 60) if rec.duration_s else np.nan
    n_spikes = sum(len(s) for s in active)
    if n_spikes:
        inside = sum(int(((s >= a) & (s <= b)).sum()) for s in active for a, b in nb)
        f["prs"] = 100.0 * (n_spikes - inside) / n_spikes
    if nb:
        f["network_burst_duration_s"] = float(np.mean([b - a for a, b in nb]))
    if len(nb) >= 3:
        gaps = np.diff([a for a, _ in nb])
        f["nibi_cv"] = float(gaps.std() / gaps.mean()) if gaps.mean() > 0 else np.nan
    return np.array([f[k] for k in BURST_FEATURES], dtype=np.float64)


def shifted(rec: SpikeRecording, rng: np.random.Generator) -> SpikeRecording:
    """Each electrode's train circularly shifted by its own random offset: rates kept, synchrony destroyed."""
    d = rec.duration_s
    trains = [np.sort((s + rng.uniform(0, d)) % d) for s in rec.spike_times]
    return SpikeRecording(trains, d, rec.meta, rec.positions_um)
