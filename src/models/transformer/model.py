"""Transformer encoder regressor for fixed-length weather windows."""
from __future__ import annotations

import torch
from torch import nn


class TransformerRegressor(nn.Module):
    """Predict one scaled target value from a (batch, time, feature) tensor."""

    def __init__(
        self,
        input_dim: int = 11,
        sequence_length: int = 72,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        pooling: str = "mean",
        output_size: int = 1,
    ) -> None:
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if output_size <= 0:
            raise ValueError("output_size must be positive")
        if pooling not in {"mean", "last"}:
            raise ValueError("pooling must be 'mean' or 'last'")
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.pooling = pooling
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position_embedding = nn.Parameter(torch.empty(1, sequence_length, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output_dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input (batch, time, features), got {tuple(x.shape)}")
        if x.shape[1] != self.sequence_length or x.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected (batch, {self.sequence_length}, {self.input_dim}), got {tuple(x.shape)}"
            )
        encoded = self.encoder(self.input_projection(x) + self.position_embedding)
        pooled = encoded.mean(dim=1) if self.pooling == "mean" else encoded[:, -1, :]
        return self.output_layer(self.output_dropout(pooled)).squeeze(-1)
