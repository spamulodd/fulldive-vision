"""EEG encoders for vision retrieval (consumer GPU)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGVisionEncoder(nn.Module):
    """Original shallow Conv1d baseline."""

    def __init__(self, n_channels: int = 17, n_times: int = 100, emb_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        z = self.proj(h)
        return F.normalize(z, dim=-1)


class EEGNetCLIP(nn.Module):
    """EEGNet-inspired temporal→spatial encoder + CLIP projection.

    Input: (B, C, T). Uses depthwise temporal filters then pointwise mixing,
    which usually beats plain Conv1d on EEG for the same parameter budget.
    """

    def __init__(
        self,
        n_channels: int = 17,
        n_times: int = 80,
        emb_dim: int = 512,
        F1: int = 32,
        D: int = 2,
        F2: int = 64,
        dropout: float = 0.35,
    ):
        super().__init__()
        # temporal conv across time, shared over channels: treat as (B,1,C,T)
        self.temp = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spat = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.sep = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 15), padding=(0, 7), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            n_flat = self._body(dummy).shape[1]
        self.proj = nn.Sequential(
            nn.Linear(n_flat, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())

    def _body(self, x: torch.Tensor) -> torch.Tensor:
        h = self.temp(x)
        h = self.spat(h)
        h = self.sep(h)
        return torch.flatten(h, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> (B, 1, C, T)
        h = self._body(x.unsqueeze(1))
        z = self.proj(h)
        return F.normalize(z, dim=-1)
