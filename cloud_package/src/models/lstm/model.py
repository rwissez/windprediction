"""PyTorch LSTM regressor for sequences shaped (batch, time, features)."""
from __future__ import annotations

import torch
from torch import nn


class LSTMRegressor(nn.Module):
    """Two-layer LSTM that predicts one scaled target from a feature sequence."""

    def __init__(
        self,
        input_size: int = 11,
        hidden_size_1: int = 64,
        hidden_size_2: int = 32,
        dropout: float = 0.2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size_1 <= 0 or hidden_size_2 <= 0 or output_size <= 0:
            raise ValueError("Model dimensions must be positive integers.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.input_size = input_size
        self.hidden_size_1 = hidden_size_1
        self.hidden_size_2 = hidden_size_2
        self.dropout_rate = dropout
        self.lstm1 = nn.LSTM(input_size, hidden_size_1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_size_1, hidden_size_2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size_2, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (batch, time, features), got {tuple(x.shape)}")
        if x.shape[-1] != self.input_size:
            raise ValueError(f"Expected {self.input_size} features, got {x.shape[-1]}")
        sequence, _ = self.lstm1(x)
        sequence = self.dropout1(sequence)
        _, (hidden, _) = self.lstm2(sequence)
        last_hidden = self.dropout2(hidden[-1])
        prediction = self.output(last_hidden)
        return prediction.squeeze(-1)
