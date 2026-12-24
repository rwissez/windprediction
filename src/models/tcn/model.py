"""Causal temporal convolutional network for channels-first sequences."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils import parametrizations


class CausalConv1d(nn.Module):
    """A Conv1d whose output at time t only depends on inputs at or before t."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv = parametrizations.weight_norm(conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    """Two causal convolutions with normalization, activation, dropout and a skip path."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.output_activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dropout1(self.relu1(self.conv1(x)))
        y = self.dropout2(self.relu2(self.conv2(y)))
        return self.output_activation(y + self.residual(x))


class TCN(nn.Module):
    """TCN mapping (batch, 11 features, 72 time steps) to scaled next-step sknt."""

    def __init__(self, input_channels: int = 11, channels: int = 64,
                 kernel_size: int = 3, dilations: tuple[int, ...] = (1, 2, 4),
                 dropout: float = 0.2, output_size: int = 1):
        super().__init__()
        blocks = []
        in_channels = input_channels
        for dilation in dilations:
            blocks.append(TemporalBlock(in_channels, channels, kernel_size, dilation, dropout))
            in_channels = channels
        self.network = nn.Sequential(*blocks)
        if output_size <= 0:
            raise ValueError("output_size must be positive")
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output = nn.Linear(channels, output_size)
        self.output_size = output_size
        self.input_channels = input_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError(f"Expected input shaped (batch, {self.input_channels}, time), got {tuple(x.shape)}")
        encoded = self.network(x)
        representation = self.pool(encoded).squeeze(-1) if self.output_size == 1 else encoded[:, :, -1]
        return self.output(representation).squeeze(-1)


TCNModel = TCN
