"""Cache of the frozen encoder's work, so paired training skips it (speed-up, 2026-10-22).

SpikeEncoder.embed is tokens(...).mean(2) -> one vector per unit, then attention pooling over units (encoder.pool).
With the encoder frozen only encoder.pool and the layers above it train, so the per-unit vectors of a window never
change: they are computed once per window and reused for every step, seed and variant.

Windows are cached on a 1 s grid: the non-overlapping windows shifted by 0, 1, 2, ... s, up to one window length
(for 5 s windows: offsets 0-4 s, each start once). Training samples
from these instead of from any 10 ms offset (the one difference from uncached training, so cached runs count as
their own configuration). Scoring uses the offset-0 windows, exactly the windows score_recordings uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.training.finetune_kcl import BIN_MS, stack

OFFSET_STEP_S = 1.0


@dataclass
class RecCache:
    z: torch.Tensor  # (n_windows, n_units, d) per-unit vectors, float32 on the CPU
    n_grid: int  # the first n_grid windows are the offset-0 (non-overlapping) ones, in time order

    def __len__(self) -> int:
        return len(self.z)


@torch.no_grad()
def unit_vectors(encoder, t: dict) -> torch.Tensor:
    """The frozen part of SpikeEncoder.embed: (n_windows, n_units, d)."""
    mask = torch.zeros_like(t["counts"], dtype=torch.bool)
    return encoder.tokens(t["counts"], t["rate"], mask, t["unit_mask"], t["pos"], t["has_pos"]).mean(2)


def pool_windows(encoder, z: torch.Tensor, unit_mask: torch.Tensor) -> torch.Tensor:
    """The trainable rest of SpikeEncoder.embed: attention over real units -> (n_windows, d)."""
    a = encoder.pool(z).squeeze(-1).masked_fill(~unit_mask, float("-inf")).softmax(-1)
    return (a[..., None] * z).sum(1)


def build_cache(encoder, data, idx, n_bins: int, device, batch_size: int = 64) -> dict[int, RecCache]:
    """Per-unit vectors of every cached window of the recordings in idx."""
    was_training = encoder.training
    encoder.eval()
    out = {}
    for i in idx:
        d = data[i]
        T = d.counts.shape[1]
        offsets = range(0, n_bins, int(round(OFFSET_STEP_S * 1000 / BIN_MS)))  # shorter than a window: no duplicates
        starts = [s for o in offsets for s in range(o, T - n_bins + 1, n_bins)]
        n_grid = len(range(0, T - n_bins + 1, n_bins))
        z = torch.cat([unit_vectors(encoder, stack([(d, s) for s in starts[j: j + batch_size]], n_bins, device)).cpu()
                       for j in range(0, len(starts), batch_size)])
        out[i] = RecCache(z, n_grid)
    encoder.train(was_training)
    return out


def cached_windows(encoder, cache: dict[int, RecCache], picks: list[tuple[int, int]], device) -> torch.Tensor:
    """Window embeddings (len(picks), d) for (recording, cached window) picks; gradients reach encoder.pool."""
    U = max(cache[i].z.shape[1] for i, _ in picks)
    z = torch.zeros(len(picks), U, cache[picks[0][0]].z.shape[2])
    unit_mask = torch.zeros(len(picks), U, dtype=torch.bool)
    for b, (i, k) in enumerate(picks):
        n = cache[i].z.shape[1]
        z[b, :n] = cache[i].z[k]
        unit_mask[b, :n] = True
    return pool_windows(encoder, z.to(device), unit_mask.to(device))


def grid_picks(cache: dict[int, RecCache], i: int, max_windows: int | None = None) -> list[tuple[int, int]]:
    """The offset-0 windows of recording i (optionally max_windows of them, evenly spaced), as for score_recordings."""
    ks = list(range(cache[i].n_grid))
    if max_windows and len(ks) > max_windows:
        ks = [ks[j] for j in np.linspace(0, len(ks) - 1, max_windows).round().astype(int)]
    return [(i, k) for k in ks]
