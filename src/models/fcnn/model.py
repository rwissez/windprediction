"""FCNN architecture for predicting the next 20-minute wind speed."""
from __future__ import annotations

import torch
from torch import nn


class FCNN(nn.Module):
    """792 -> 256 -> 128 -> 64 -> 1 feed-forward regression network."""

    def __init__(self, input_dim: int = 792, dropout: float = 0.2, output_size: int = 1,
                 hidden_dims: tuple[int, ...] = (256, 128, 64)) -> None:
        super().__init__()
        if input_dim != 792:
            raise ValueError(f"FCNN expects 792 input features, got {input_dim}.")
        if output_size <= 0:
            raise ValueError("output_size must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not hidden_dims or any(width <= 0 for width in hidden_dims):
            raise ValueError("hidden_dims must contain positive widths")
        self.input_dim = input_dim
        layers = []
        previous = input_dim
        for index, width in enumerate(hidden_dims):
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            if index < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))
            previous = width
        layers.append(nn.Linear(previous, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.shape[1:] == (72, 11):
            x = x.reshape(x.shape[0], self.input_dim)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input shape (N, {self.input_dim}) or (N, 72, 11), got {tuple(x.shape)}.")
        return self.network(x).squeeze(-1)
