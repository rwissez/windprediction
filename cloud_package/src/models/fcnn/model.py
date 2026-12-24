"""FCNN architecture for predicting the next 20-minute wind speed."""
from __future__ import annotations

import torch
from torch import nn


class FCNN(nn.Module):
    """792 -> 256 -> 128 -> 64 -> 1 feed-forward regression network."""

    def __init__(self, input_dim: int = 792, dropout: float = 0.2) -> None:
        super().__init__()
        if input_dim != 792:
            raise ValueError(f"FCNN expects 792 input features, got {input_dim}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input shape (N, {self.input_dim}), got {tuple(x.shape)}.")
        return self.network(x).squeeze(-1)
