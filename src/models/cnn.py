"""1D CNN over binned multi-channel spike trains.

Input:  (batch, n_channels, n_bins)  — electrodes treated as input channels
Output: (batch, n_classes) logits    — default 2 classes: baseline (0) vs stimulated (1)
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dropout: float) -> None:
        super().__init__(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )


class SpikeCNN(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_classes: int = 2,
        hidden: tuple[int, ...] = (64, 128, 128),
        kernel_size: int = 7,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers, in_ch = [], n_channels
        for out_ch in hidden:
            layers.append(ConvBlock(in_ch, out_ch, kernel_size, dropout))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(in_ch, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)
