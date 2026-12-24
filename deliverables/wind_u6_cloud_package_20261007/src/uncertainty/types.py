from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class WindBatch:
    sample_ids: list[str]
    issue_times: list[str]
    numeric: torch.Tensor
    numeric_mask: torch.Tensor
    observed_mask: torch.Tensor
    quality: torch.Tensor
    calendar_history: torch.Tensor
    calendar_future: torch.Tensor
    categorical: torch.Tensor
    metar_tokens: torch.Tensor
    target: torch.Tensor
    target_mask: torch.Tensor
    target_weight: torch.Tensor
    token_mask: torch.Tensor
    metadata: dict[str, Any] | None = None
    age: torch.Tensor | None = None
    circular: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "WindBatch":
        values = {}
        for name, value in self.__dict__.items():
            values[name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return WindBatch(**values)


@dataclass
class RepairDistribution:
    mean: torch.Tensor
    log_variance: torch.Tensor

    @property
    def variance(self) -> torch.Tensor:
        return self.log_variance.clamp(-12.0, 12.0).exp()


@dataclass
class WindU6Output:
    forecast: Any
    repairs: list[RepairDistribution]
    gates: list[torch.Tensor]
    hidden: torch.Tensor


@dataclass
class MCPrediction:
    forecast_mean: torch.Tensor
    forecast_data_variance: torch.Tensor
    forecast_model_variance: torch.Tensor
    forecast_total_variance: torch.Tensor
    calm_probability: torch.Tensor
    shape: torch.Tensor
    scale: torch.Tensor
    forecast_samples: torch.Tensor
    parameter_samples: Any
    repair_mean: torch.Tensor | None = None
    repair_data_variance: torch.Tensor | None = None
    repair_model_variance: torch.Tensor | None = None
    repair_total_variance: torch.Tensor | None = None
