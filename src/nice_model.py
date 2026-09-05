"""NICE-style TSConv EEG encoder (ICLR 2024) adapted for portfolio SOTA track.

Reference: Song et al., Decoding Natural Images from EEG (NICE-EEG).
Key differences vs our EEGNetCLIP baseline:
- temporal-spatial conv stack (TSConv) used by NICE
- separate Proj_eeg + Proj_img (both modalities learn the shared space)
- designed for 63-ch ~250-sample inputs when available
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fn(x)


class NICEPatchEmbedding(nn.Module):
    """TSConv from NICE, with shorter-pool fallback for 100 Hz windows."""

    def __init__(
        self,
        n_channels: int = 63,
        n_times: int = 250,
        emb_size: int = 40,
        dropout: float = 0.5,
    ):
        super().__init__()
        # Official NICE assumes ~250 samples @250Hz. Our OSF 63/64ch dump is
        # 100 Hz / 100 samples → use gentler pooling so temporal features survive.
        if n_times >= 200:
            pool = nn.AvgPool2d((1, 51), (1, 5))
        else:
            pool = nn.AvgPool2d((1, 10), (1, 3))
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            pool,
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (n_channels, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tsconv(x)


class FlattenHead(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.contiguous().view(x.size(0), -1)


class ProjHead(nn.Sequential):
    def __init__(self, in_dim: int, proj_dim: int = 768, drop: float = 0.5):
        super().__init__(
            nn.Linear(in_dim, proj_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(drop),
                )
            ),
            nn.LayerNorm(proj_dim),
        )


class NICEModel(nn.Module):
    """Full NICE retrieval model: Enc_eeg + Proj_eeg + Proj_img."""

    def __init__(
        self,
        n_channels: int = 63,
        n_times: int = 250,
        img_dim: int = 512,
        proj_dim: int = 768,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.enc = nn.Sequential(
            NICEPatchEmbedding(
                n_channels=n_channels, n_times=n_times, dropout=dropout
            ),
            FlattenHead(),
        )
        with torch.no_grad():
            flat = self.enc(torch.zeros(1, 1, n_channels, n_times)).shape[1]
        self.eeg_in_dim = flat
        self.proj_eeg = ProjHead(flat, proj_dim=proj_dim, drop=dropout)
        self.proj_img = ProjHead(img_dim, proj_dim=proj_dim, drop=min(0.3, dropout))
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def encode_eeg(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) or (B, 1, C, T)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        z = self.proj_eeg(self.enc(x))
        return F.normalize(z, dim=-1)

    def encode_img(self, img_feat: torch.Tensor) -> torch.Tensor:
        z = self.proj_img(img_feat)
        return F.normalize(z, dim=-1)

    def forward(self, eeg: torch.Tensor, img_feat: torch.Tensor | None = None):
        eeg_z = self.encode_eeg(eeg)
        if img_feat is None:
            return eeg_z
        return eeg_z, self.encode_img(img_feat)
