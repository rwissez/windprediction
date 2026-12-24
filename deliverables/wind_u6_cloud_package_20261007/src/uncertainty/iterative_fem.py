from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .pooling_attention import MultiScalePoolingAttention
from .repair import GaussianRepairHead
from .types import RepairDistribution


@dataclass
class IterativeFEMResult:
    hidden: torch.Tensor
    repairs: list[RepairDistribution]
    gates: list[torch.Tensor]


class UDLBlock(nn.Module):
    def __init__(self, dimension: int, fields: int, heads: int=4,
                 dropout: float=0.1, uem_samples: int=4):
        super().__init__()
        self.fem=MultiScalePoolingAttention(dimension,heads,(1,2,4,8),dropout)
        self.repair=GaussianRepairHead(dimension,fields,dropout)
        self.gate=nn.Sequential(nn.Linear(3,dimension),nn.Sigmoid())
        self.norm=nn.LayerNorm(dimension)
        self.uem_samples=uem_samples

    def forward(self, hidden: torch.Tensor, token_mask: torch.Tensor,
                quality: torch.Tensor) -> tuple[torch.Tensor,RepairDistribution,torch.Tensor]:
        distributions=[self.repair(hidden) for _ in range(self.uem_samples)]
        means=torch.stack([d.mean for d in distributions])
        mean=means.mean(0)
        logvar=torch.log(torch.stack([d.variance for d in distributions]).mean(0).clamp_min(1e-8))
        repair=RepairDistribution(mean,logvar)
        aleatoric=repair.variance.mean(-1,keepdim=True)
        epistemic=means.var(0,unbiased=False).mean(-1,keepdim=True)
        q=(1.0-quality.clamp(0,1)).mean(-1,keepdim=True)
        evidence=torch.cat([torch.log1p(aleatoric),torch.log1p(epistemic),q],dim=-1)
        gate=self.gate(evidence)*token_mask.unsqueeze(-1)
        enhanced=self.fem(hidden,token_mask)
        updated=self.norm((1.0-gate)*hidden+gate*enhanced)
        updated=updated*token_mask.unsqueeze(-1)
        return updated,repair,gate


class IterativeFEM(nn.Module):
    def __init__(self, dimension: int, fields: int, layers: int=6, heads: int=4,
                 dropout: float=0.1, uem_samples: int=4):
        super().__init__()
        self.blocks=nn.ModuleList([UDLBlock(dimension,fields,heads,dropout,uem_samples) for _ in range(layers)])

    def forward(self, hidden: torch.Tensor, token_mask: torch.Tensor,
                quality: torch.Tensor) -> IterativeFEMResult:
        repairs=[]; gates=[]
        for block in self.blocks:
            hidden,repair,gate=block(hidden,token_mask,quality)
            repairs.append(repair); gates.append(gate)
        return IterativeFEMResult(hidden,repairs,gates)
