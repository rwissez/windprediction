from __future__ import annotations

import torch
from torch import nn

from .dropout import MCDropout
from .types import RepairDistribution


class GaussianRepairHead(nn.Module):
    def __init__(self, dimension: int, fields: int, dropout: float=0.1):
        super().__init__()
        self.dropout=MCDropout(dropout)
        self.projection=nn.Linear(dimension,fields*2)

    def forward(self, hidden: torch.Tensor) -> RepairDistribution:
        mean,logvar=self.projection(self.dropout(hidden)).chunk(2,dim=-1)
        return RepairDistribution(mean,logvar.clamp(-12.0,12.0))


def gaussian_nll(distribution: RepairDistribution, target: torch.Tensor,
                 mask: torch.Tensor, weight: torch.Tensor | None=None) -> torch.Tensor:
    values=0.5*(distribution.log_variance+(target-distribution.mean).square()*torch.exp(-distribution.log_variance))
    weights=mask.to(values.dtype)
    if weight is not None: weights=weights*weight
    return (values*weights).sum()/weights.sum().clamp_min(1.0)
