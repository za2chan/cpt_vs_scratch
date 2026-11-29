"""
MLP heads for MOMENT — drop-in replacements for the default single-linear heads.

Each head mirrors the original's forward() signature so it can be swapped
in after model loading without touching momentfm internals.

Uses bottleneck architecture to keep memory reasonable for large input dims.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPClassificationHead(nn.Module):
    """2-layer MLP classification head (replaces momentfm ClassificationHead).

    Bottleneck: in_features -> hidden_dim -> n_classes
    hidden_dim is capped to avoid OOM on large input dims.
    """

    def __init__(
        self,
        in_features: int,
        n_classes: int,
        hidden_dim: int = 1024,
        head_dropout: float = 0.1,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor, input_mask: torch.Tensor = None) -> torch.Tensor:
        x = torch.mean(x, dim=1)
        return self.mlp(x)


class MLPForecastingHead(nn.Module):
    """2-layer MLP forecasting head (replaces momentfm ForecastingHead).

    Bottleneck: head_nf -> hidden_dim -> forecast_horizon
    head_nf can be very large (d_model * n_patches = 65536 for large model),
    so hidden_dim is kept small to avoid OOM.
    """

    def __init__(
        self,
        head_nf: int,
        forecast_horizon: int,
        hidden_dim: int = 1024,
        head_dropout: float = 0.1,
    ):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.mlp = nn.Sequential(
            nn.Linear(head_nf, hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, forecast_horizon),
        )

    def forward(self, x: torch.Tensor, input_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.flatten(x)
        return self.mlp(x)
