"""Channel-count-independent encoder for spike-count windows.

Input: counts (B, U, T) for any number of units U (padded, with unit_mask), each unit's
mean rate over its recording, and optional x/y positions. Every unit goes through the
same weights and units only interact through attention, so the output does not depend
on unit order and the same model handles 3 or 300 units.

Each unit's train is cut into patches of `patch` bins (50 ms at 10 ms bins), giving
tokens (B, U, P, d). Blocks alternate attention over time within a unit and attention
over units within a time patch (axial attention).

    model = SpikeEncoder()
    out = model(counts, rate, mask, unit_mask)   # (B, U, T) log-rate modulation
    predicted_rate = rate[..., None] * out.exp()
    z = model.embed(counts, rate, unit_mask)      # (B, d), one vector per window, for task heads
"""

from __future__ import annotations

import torch
from torch import nn


def rate_decades(rate: torch.Tensor, bin_ms: float) -> torch.Tensor:
    """Mean count per bin -> log10 of the rate in Hz: 0 = 1 Hz, -1 = 0.1 Hz, +1 = 10 Hz."""
    return torch.log10(rate * (1000.0 / bin_ms))


class AxialBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        layer = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                                   batch_first=True, norm_first=True)
        self.time, self.unit = layer(), layer()

    def forward(self, h: torch.Tensor, unit_mask: torch.Tensor) -> torch.Tensor:
        B, U, P, d = h.shape
        h = self.time(h.reshape(B * U, P, d)).reshape(B, U, P, d)
        h = h.transpose(1, 2).reshape(B * P, U, d)
        h = self.unit(h, src_key_padding_mask=(~unit_mask).repeat_interleave(P, dim=0))
        return h.reshape(B, P, U, d).transpose(1, 2)


class SpikeEncoder(nn.Module):
    def __init__(self, d: int = 64, patch: int = 5, depth: int = 4, heads: int = 4,
                 max_patches: int = 128, dropout: float = 0.1, bin_ms: float = 10.0) -> None:
        super().__init__()
        self.config = dict(d=d, patch=patch, depth=depth, heads=heads, max_patches=max_patches, dropout=dropout,
                           bin_ms=bin_ms)
        self.patch = patch
        self.bin_ms = bin_ms
        self.inp = nn.Linear(2 * patch, d)  # per patch: normalized counts + which bins are hidden
        self.time_pos = nn.Parameter(torch.randn(max_patches, d) * 0.02)
        self.pos_mlp = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.no_pos = nn.Parameter(torch.zeros(d))  # recordings without electrode positions
        # Each unit's own average rate. The counts are divided by it (so species and arrays look
        # alike), which would otherwise hide absolute activity, a key signal of maturity.
        self.rate_mlp = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(AxialBlock(d, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, patch)
        self.pool = nn.Linear(d, 1)

    def tokens(self, counts, rate, mask, unit_mask, pos=None, has_pos=None) -> torch.Tensor:
        B, U, T = counts.shape
        if T % self.patch:
            raise ValueError(f"window of {T} bins is not a multiple of patch={self.patch}")
        P = T // self.patch
        x = torch.log1p(counts / rate[..., None]) * (~mask)
        h = self.inp(torch.cat([x.reshape(B, U, P, self.patch), mask.float().reshape(B, U, P, self.patch)], -1))
        h = h + self.time_pos[:P]
        # Unit identity comes only from position (relative to the window's own units, in mm).
        u = self.no_pos.expand(B, U, -1)
        if pos is not None and has_pos is not None and bool(has_pos.any()):
            w = unit_mask.float()[..., None]
            center = (pos * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
            u = torch.where(has_pos[:, None, None], self.pos_mlp((pos - center) / 1000.0), u)
        u = u + self.rate_mlp(rate_decades(rate, self.bin_ms)[..., None])
        h = h + u[:, :, None, :]
        for blk in self.blocks:
            h = blk(h, unit_mask)
        return self.norm(h)

    def forward(self, counts, rate, mask, unit_mask, pos=None, has_pos=None) -> torch.Tensor:
        """Predicted log-rate modulation for every unit-bin, (B, U, T); rate * exp(out) is the predicted rate."""
        h = self.tokens(counts, rate, mask, unit_mask, pos, has_pos)
        B, U, P, _ = h.shape
        return self.out(h).reshape(B, U, P * self.patch)

    def embed(self, counts, rate, unit_mask, pos=None, has_pos=None) -> torch.Tensor:
        """One vector per window, (B, d): time-averaged unit tokens, attention-pooled over real units."""
        mask = torch.zeros_like(counts, dtype=torch.bool)
        z = self.tokens(counts, rate, mask, unit_mask, pos, has_pos).mean(2)
        a = self.pool(z).squeeze(-1).masked_fill(~unit_mask, float("-inf")).softmax(-1)
        return (a[..., None] * z).sum(1)


def masked_poisson_nll(out: torch.Tensor, counts: torch.Tensor, rate: torch.Tensor, mask: torch.Tensor,
                       reduce: bool = True) -> torch.Tensor:
    """Poisson negative log-likelihood on hidden bins only (without the constant log(k!) term)."""
    log_lam = torch.log(rate)[..., None] + out.clamp(-10, 10)
    nll = (log_lam.exp() - counts * log_lam) * mask
    return nll.sum() / mask.sum().clamp(min=1) if reduce else nll.sum()
