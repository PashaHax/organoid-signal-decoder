"""Event-locked windows for stimulation experiments (DANDI:001336).

For every stimulation pulse: one "evoked" window, 50-500 ms after the pulse (the part
verified as real evoked activity, after the 50 ms artifact blank), plus matched
"spontaneous" windows of the same length from the same recording. Matched windows come
from the stimulus-free baseline just before that pulse, nearest first, so they share the
recording's units and slow drift but not the tail of an earlier response.

Windows keep the recording's own units, so shapes differ between recordings (BO2 has 3
electrodes, BO14 has 16). There is one EventWindows per recording, tagged with its
subject so splits stay leave-one-organoid-out.

Usage:
    rec = SpikeRecording.load("data/processed/spikes/001336/sub-BO14/....npz")
    win = event_locked_windows(rec)
    win.counts.shape   # (n_windows, n_units, n_bins) spike counts
    win.label          # 1 = evoked, 0 = spontaneous
    win.event_index    # which pulse each window belongs to (evoked) or is matched to
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.data.spike_format import SpikeRecording

FORMAT_VERSION = 1
EVOKED, SPONTANEOUS = 1, 0


@dataclass
class EventWindows:
    counts: np.ndarray  # (n_windows, n_units, n_bins) spike counts
    label: np.ndarray  # (n_windows,) EVOKED or SPONTANEOUS
    event_index: np.ndarray  # (n_windows,) index into the recording's stim_times_s
    t_start_s: np.ndarray  # (n_windows,) window start within the recording
    dataset: str
    subject: str  # organoid ID; leave-one-organoid-out splits on this
    session: str
    bin_ms: float
    params: dict = field(default_factory=dict)

    @property
    def n_windows(self) -> int:
        return len(self.label)

    @property
    def n_units(self) -> int:
        return self.counts.shape[1]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"dataset": self.dataset, "subject": self.subject, "session": self.session,
                "bin_ms": self.bin_ms, "params": self.params}
        np.savez_compressed(path, format_version=FORMAT_VERSION, counts=self.counts, label=self.label,
                            event_index=self.event_index, t_start_s=self.t_start_s, meta_json=json.dumps(meta))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EventWindows":
        z = np.load(path, allow_pickle=False)
        if int(z["format_version"]) != FORMAT_VERSION:
            raise ValueError(f"{path}: format version {int(z['format_version'])}, expected {FORMAT_VERSION}")
        return cls(counts=z["counts"], label=z["label"], event_index=z["event_index"],
                   t_start_s=z["t_start_s"], **json.loads(str(z["meta_json"])))


def _free_intervals(duration: float, stim: np.ndarray, pre_s: float, post_s: float) -> list[tuple[float, float]]:
    """Stretches of the recording at least pre_s before and post_s after every pulse."""
    out, cur = [], 0.0
    for a, b in sorted((t - pre_s, t + post_s) for t in stim):
        if a > cur:
            out.append((cur, a))
        cur = max(cur, b)
    if cur < duration:
        out.append((cur, duration))
    return out


def _bin(spike_times: list[np.ndarray], start: float, n_bins: int, width: float) -> np.ndarray:
    out = np.zeros((len(spike_times), n_bins), dtype=np.float32)
    stop = start + n_bins * width
    for u, st in enumerate(spike_times):
        lo, hi = np.searchsorted(st, [start, stop])
        idx = np.floor((st[lo:hi] - start) / width).astype(int)
        np.add.at(out[u], np.minimum(idx, n_bins - 1), 1)
    return out


def event_locked_windows(
    rec: SpikeRecording,
    start_ms: float = 50.0,
    stop_ms: float = 500.0,
    bin_ms: float = 10.0,
    n_matched: int = 5,
    exclude_pre_s: float = 1.0,
    exclude_post_s: float = 3.0,
) -> EventWindows:
    """Evoked windows [pulse + start_ms, pulse + stop_ms) and n_matched spontaneous windows per pulse.

    Spontaneous windows never come within exclude_pre_s before or exclude_post_s after any
    pulse, never overlap each other, and are picked nearest-first from before the pulse,
    falling back to after it only when the baseline runs out. A pulse is skipped when its
    evoked window runs past the end of the recording or another pulse lands inside it.
    """
    n_bins = int(round((stop_ms - start_ms) / bin_ms))
    if n_bins <= 0 or not np.isclose(n_bins * bin_ms, stop_ms - start_ms):
        raise ValueError(f"window {start_ms}-{stop_ms} ms is not a whole number of {bin_ms} ms bins")
    width = bin_ms / 1000.0
    length = n_bins * width
    stim = rec.stim_times_s
    params = {"start_ms": start_ms, "stop_ms": stop_ms, "n_matched": n_matched,
              "exclude_pre_s": exclude_pre_s, "exclude_post_s": exclude_post_s, "skipped_events": []}

    # Candidate spontaneous windows: back-to-back windows filling every stimulus-free stretch.
    cand = []
    for a, b in _free_intervals(rec.duration_s, stim, exclude_pre_s, exclude_post_s):
        n = int(np.floor((b - a) / length + 1e-9))
        cand.extend(a + np.arange(n) * length)
    cand = np.asarray(cand)
    used = np.zeros(len(cand), dtype=bool)

    starts, labels, events = [], [], []
    for i, t in enumerate(stim):
        ev = t + start_ms / 1000.0
        others = np.delete(stim, i)
        if ev + length > rec.duration_s or np.any((others > t) & (others < ev + length)):
            params["skipped_events"].append(i)
            continue
        starts.append(ev); labels.append(EVOKED); events.append(i)
        # Before the pulse first (0), then after (1); nearest first within each.
        order = np.lexsort((np.abs(cand - ev), cand + length > t))
        picked = [j for j in order if not used[j]][:n_matched]
        used[picked] = True
        for j in sorted(picked, key=lambda j: cand[j]):
            starts.append(float(cand[j])); labels.append(SPONTANEOUS); events.append(i)

    counts = (np.stack([_bin(rec.spike_times, s, n_bins, width) for s in starts])
              if starts else np.zeros((0, rec.n_units, n_bins), dtype=np.float32))
    return EventWindows(
        counts=counts,
        label=np.asarray(labels, dtype=np.int8),
        event_index=np.asarray(events, dtype=np.int64),
        t_start_s=np.asarray(starts, dtype=np.float64),
        dataset=rec.meta.dataset,
        subject=rec.meta.subject,
        session=rec.meta.session,
        bin_ms=bin_ms,
        params=params,
    )
