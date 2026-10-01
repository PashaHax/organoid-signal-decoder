"""Batches of spike-count windows for self-supervised pretraining.

Each recording in the spike cache is binned once (10 ms by default) and kept in memory
as uint8 counts. A batch picks recordings (weighted by duration), a random time window
from each, and up to max_units random units, padded to the batch's largest unit count.

Rate normalization: every unit also carries its mean count per bin over the whole
recording. The model sees counts divided by that rate and predicts modulation around
it, so a 0.2 Hz human unit and a 4 Hz mouse unit look alike (see NOTES.md).

Usage:
    recs = load_pretrain_recordings(datasets=["001603"], exclude_subjects={"sub-HO8"})
    batch = sample_batch(recs, np.random.default_rng(0), batch_size=32, n_bins=200)
    mask = mask_batch(batch, np.random.default_rng(1))   # (B, U, T) bool, True = hidden
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.kcl import FINAL_TEST_BATCHES
from src.data.spike_format import SpikeRecording

MANIFEST = Path("data/processed/spikes/manifest.csv")
RATE_FLOOR = 1e-3  # counts per bin (0.1 Hz at 10 ms); keeps silent units from dividing by zero


@dataclass
class PretrainRecording:
    counts: np.ndarray  # (n_units, n_bins) uint8 spike counts
    rate: np.ndarray  # (n_units,) mean count per bin over the whole recording, floored
    positions_um: np.ndarray | None  # (n_units, 2) or None
    subject: str
    session: str
    dataset: str = ""
    batch: str | None = None  # KCL batch (splits must never pretrain on a held-out batch)

    @property
    def n_units(self) -> int:
        return self.counts.shape[0]

    @property
    def n_bins(self) -> int:
        return self.counts.shape[1]


def recording_rates(rec: SpikeRecording, bin_ms: float) -> np.ndarray:
    return np.maximum(rec.firing_rates() * bin_ms / 1000.0, RATE_FLOOR).astype(np.float32)


def load_pretrain_recordings(
    datasets: list[str] = ("001603",),
    include_subjects: set[str] | None = None,
    exclude_subjects: set[str] = frozenset(),
    exclude_kcl_batches: set[str] = frozenset(),
    bin_ms: float = 10.0,
    manifest: Path = MANIFEST,
) -> list[PretrainRecording]:
    """Recordings from the spike cache, one copy of each (duplicate uploads dropped by content hash).

    KCL's reserved final-test batch is always left out (it must never shape the model), plus
    any batches in exclude_kcl_batches (the held-out batch of a development fold).
    """
    skip_batches = set(FINAL_TEST_BATCHES) | set(exclude_kcl_batches)
    out, seen = [], set()
    with open(manifest) as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] not in datasets or r["subject"] in exclude_subjects:
                continue
            if include_subjects is not None and r["subject"] not in include_subjects:
                continue
            if r["content_hash"] in seen:
                continue
            rec = SpikeRecording.load(r["path"])
            batch = rec.meta.extra.get("batch") if r["dataset"] == "kcl" else None
            if r["dataset"] == "kcl" and (batch is None or str(batch) in skip_batches):
                continue
            seen.add(r["content_hash"])
            out.append(PretrainRecording(
                counts=np.minimum(rec.bin(bin_ms), 255).astype(np.uint8),
                rate=recording_rates(rec, bin_ms),
                positions_um=rec.positions_um,
                subject=rec.meta.subject,
                session=rec.meta.session,
                dataset=r["dataset"],
                batch=None if batch is None else str(batch),
            ))
    return out


def sample_batch(recs: list[PretrainRecording], rng: np.random.Generator, batch_size: int, n_bins: int,
                 max_units: int = 64, balance_datasets: bool = False) -> dict[str, np.ndarray]:
    """Random windows. Returns counts (B, U, T), rate (B, U), pos (B, U, 2), has_pos (B,), unit_mask (B, U).

    U is the largest unit count in the batch; unit_mask marks real (not padded) units.
    """
    usable = [r for r in recs if r.n_bins >= n_bins]
    if not usable:
        raise ValueError(f"no recording has {n_bins} bins")
    p = np.array([r.n_bins for r in usable], dtype=np.float64)
    if balance_datasets:  # every dataset equally often, then recordings by duration within it
        names = np.array([r.dataset for r in usable])
        for name in set(names):
            p[names == name] /= p[names == name].sum()
    picks = rng.choice(len(usable), size=batch_size, p=p / p.sum())
    chosen = []
    for i in picks:
        r = usable[i]
        units = np.sort(rng.choice(r.n_units, size=min(max_units, r.n_units), replace=False))
        t0 = int(rng.integers(0, r.n_bins - n_bins + 1))
        chosen.append((r, units, t0))
    U = max(len(u) for _, u, _ in chosen)
    batch = {
        "counts": np.zeros((batch_size, U, n_bins), np.float32),
        "rate": np.ones((batch_size, U), np.float32),
        "pos": np.zeros((batch_size, U, 2), np.float32),
        "has_pos": np.zeros(batch_size, bool),
        "unit_mask": np.zeros((batch_size, U), bool),
    }
    for b, (r, units, t0) in enumerate(chosen):
        n = len(units)
        batch["counts"][b, :n] = r.counts[units, t0 : t0 + n_bins]
        batch["rate"][b, :n] = r.rate[units]
        batch["unit_mask"][b, :n] = True
        if r.positions_um is not None:
            batch["pos"][b, :n] = r.positions_um[units]
            batch["has_pos"][b] = True
    return batch


def mask_batch(batch: dict[str, np.ndarray], rng: np.random.Generator, patch: int = 5,
               unit_frac: float = 0.25, time_frac: float = 0.25) -> np.ndarray:
    """Which unit-bins to hide, shape (B, U, T) bool.

    Two kinds, combined: whole units hidden for the full window (predict a unit from the
    others) and whole time patches hidden across all units (predict the network forward
    and back in time). At least one real unit is never hidden as a whole unit, and at
    least one time patch is never hidden, so there is always something to predict from.
    """
    B, U, T = batch["counts"].shape
    n_patches = T // patch
    mask = np.zeros((B, U, T), bool)
    for b in range(B):
        real = np.flatnonzero(batch["unit_mask"][b])
        k = min(max(int(unit_frac > 0), int(round(unit_frac * len(real)))), len(real) - 1)
        if k > 0:
            mask[b, rng.choice(real, size=k, replace=False)] = True
        n_hide = min(max(int(time_frac > 0), int(round(time_frac * n_patches))), n_patches - 1)
        for pch in rng.choice(n_patches, size=n_hide, replace=False):
            mask[b, real, pch * patch : (pch + 1) * patch] = True
    return mask
