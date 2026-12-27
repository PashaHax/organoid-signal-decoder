"""Responses to stimulation: did each pulse evoke a response, how large, how fast, on which electrodes.

Plan and response rule fixed before running: docs/experiments.md (2026-11-18, "DANDI:001336: detecting responses
to stimulation"). The evoked window is 50-500 ms after each pulse (the part verified as real evoked activity,
after the 50 ms artifact blank); it is compared with matched spontaneous windows from the same recording
(src/data/windows.py). A pulse responded if its evoked spike count is improbably high given those windows:
P(X >= count) < ALPHA. Two rules:
  predictive  (default since 2026-12-27) Poisson firing whose mean is only known from a few matched windows, so the
              count is compared with a Gamma-Poisson (negative binomial) prediction: a silent baseline of 5 windows
              no longer makes a single spike a "response"
  poisson     the rule fixed on 2026-11-18: the baseline mean taken as exact (kept to reproduce those results)
Pulses without a single matched window (e.g. pulse trains faster than the baseline needs) are not scored.

Usage:
    rec = SpikeRecording.load(".../sub-BO14/....npz")
    pulses = pulse_responses(rec)
    summary = summarize_responses(rec, pulses)   # what the web app shows
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import nbinom, poisson

from src.data.spike_format import SpikeRecording
from src.data.windows import EVOKED, SPONTANEOUS, EventWindows, event_locked_windows

EVOKED_START_MS, EVOKED_STOP_MS = 50.0, 500.0
ALPHA = 0.01  # response rule: P(X >= evoked count | matched spontaneous mean) < ALPHA
MIN_MEAN = 1e-3  # spikes per window; keeps the Poisson model defined when the matched windows are silent


def current_ua(session: str) -> float | None:
    """Stimulation current from a session name like '...-10uA233uS_ecephys' or '...-5uA_ecephys'."""
    m = re.search(r"-(\d+(?:\.\d+)?)uA", session)
    return float(m.group(1)) if m else None


def p_at_least(count: float, mean: float) -> float:
    """P(X >= count) for X ~ Poisson(mean)."""
    return float(poisson.sf(count - 1, max(mean, MIN_MEAN))) if count > 0 else 1.0


def p_at_least_predictive(count: float, baseline_total: float, n_windows: int) -> float:
    """P(X >= count) for one window, given baseline_total spikes in n_windows matched windows of the same length.

    Poisson counts with an unknown mean and Jeffreys' prior (Gamma(1/2)): X ~ NegBin(total + 1/2, n / (n + 1)).
    With many windows this becomes the plain Poisson rule."""
    if count <= 0:
        return 1.0
    return float(nbinom.sf(count - 1, baseline_total + 0.5, n_windows / (n_windows + 1)))


def poisson_score(count: float, mean: float) -> float:
    """-log10 P(X >= count): how surprising a window's spike count is next to its matched spontaneous windows."""
    return float(-np.log10(max(p_at_least(count, mean), 1e-300)))


@dataclass
class PulseResponse:
    index: int  # into rec.stim_times_s
    time_s: float
    evoked_spikes: int  # all electrodes, 50-500 ms after the pulse
    spontaneous_mean: float  # mean of the matched spontaneous windows
    p_value: float
    responded: bool
    latency_ms: float | None  # first spike after the pulse within the evoked window; None if there is none
    electrodes_responding: list[int]  # electrodes whose own count passes the same rule


def matched_means(win: EventWindows) -> dict[int, np.ndarray]:
    """Per pulse: mean count per electrode over its matched spontaneous windows, shape (n_units,)."""
    out = {}
    for ev in np.unique(win.event_index):
        sp = (win.event_index == ev) & (win.label == SPONTANEOUS)
        out[int(ev)] = win.counts[sp].sum(2).mean(0) if sp.any() else np.zeros(win.n_units)
    return out


def pulse_responses(rec: SpikeRecording, alpha: float = ALPHA, win: EventWindows | None = None,
                    rule: str = "predictive") -> list[PulseResponse]:
    """One PulseResponse per pulse with a usable evoked window and at least one matched spontaneous window."""
    if rule not in ("predictive", "poisson"):
        raise ValueError(f"unknown rule {rule!r}")
    win = win if win is not None else event_locked_windows(rec, EVOKED_START_MS, EVOKED_STOP_MS)
    means = matched_means(win)
    out = []
    for k in np.flatnonzero(win.label == EVOKED):
        ev = int(win.event_index[k])
        n_matched = int(((win.event_index == ev) & (win.label == SPONTANEOUS)).sum())
        if n_matched == 0:  # nothing to compare with: a zero baseline would call any spike a response
            continue
        per_unit = win.counts[k].sum(1)
        base = means[ev]

        def p_value(count: float, mean: float) -> float:
            return p_at_least(count, mean) if rule == "poisson" else p_at_least_predictive(count, mean * n_matched, n_matched)
        t = float(rec.stim_times_s[ev])
        first = [s[(s >= t + EVOKED_START_MS / 1000) & (s < t + EVOKED_STOP_MS / 1000)] for s in rec.spike_times]
        first = [f[0] for f in first if len(f)]
        p = p_value(per_unit.sum(), base.sum())
        out.append(PulseResponse(
            index=ev, time_s=t, evoked_spikes=int(per_unit.sum()), spontaneous_mean=float(base.sum()), p_value=p,
            responded=p < alpha, latency_ms=float((min(first) - t) * 1000) if first else None,
            electrodes_responding=[u for u in range(len(per_unit)) if p_value(per_unit[u], base[u]) < alpha]))
    return out


def summarize_responses(rec: SpikeRecording, pulses: list[PulseResponse]) -> dict:
    """Per recording: how often pulses evoked a response, how strong, how fast, and where."""
    responded = [p for p in pulses if p.responded]
    lat = [p.latency_ms for p in responded if p.latency_ms is not None]
    per_electrode = np.zeros(rec.n_units, int)
    for p in pulses:
        per_electrode[p.electrodes_responding] += 1
    return {
        "session": rec.meta.session, "subject": rec.meta.subject, "current_ua": current_ua(rec.meta.session),
        "n_pulses_detected": int(len(rec.stim_times_s)), "n_pulses_scored": len(pulses),
        "n_responded": len(responded), "response_probability": len(responded) / len(pulses) if pulses else None,
        "evoked_spikes_mean": float(np.mean([p.evoked_spikes for p in pulses])) if pulses else None,
        "spontaneous_mean": float(np.mean([p.spontaneous_mean for p in pulses])) if pulses else None,
        "latency_ms_median": float(np.median(lat)) if lat else None,
        "electrode_response_counts": per_electrode.tolist(),  # pulses each electrode responded to
        "pulses": [asdict(p) for p in pulses],
    }
