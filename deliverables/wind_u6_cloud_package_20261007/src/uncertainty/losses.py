from __future__ import annotations

from dataclasses import dataclass

import torch

from .repair import gaussian_nll
from .types import WindU6Output
from .weibull import hurdle_weibull_nll


@dataclass(frozen=True)
class JointLossConfig:
    forecast_weight: float=1.0
    repair_weight: float=0.5
    identity_weight: float=0.1
    physical_weight: float=0.05


@dataclass
class LossBreakdown:
    total: torch.Tensor
    forecast: torch.Tensor
    repair: torch.Tensor
    identity: torch.Tensor
    physical: torch.Tensor


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value*weight).sum()/weight.sum().clamp_min(1.0)


def compute_joint_loss(output: WindU6Output, target: torch.Tensor,
                       target_mask: torch.Tensor, target_weight: torch.Tensor,
                       clean_numeric: torch.Tensor, numeric_mask: torch.Tensor,
                       repair_mask: torch.Tensor, identity_mask: torch.Tensor,
                       config: JointLossConfig,
                       physical_bounds_scaled: dict[int,tuple[float,float]] | None=None) -> LossBreakdown:
    fw=target_mask.to(target.dtype)*target_weight
    forecast=_weighted_mean(hurdle_weibull_nll(output.forecast,target),fw)
    repairs=[gaussian_nll(rep,clean_numeric,repair_mask) for rep in output.repairs]
    repair=torch.stack(repairs).mean() if repairs else forecast.new_zeros(())
    iw=identity_mask.to(target.dtype)
    identity=_weighted_mean((output.repairs[-1].mean-clean_numeric).abs(),iw) if output.repairs else forecast.new_zeros(())
    physical=forecast.new_zeros(())
    if physical_bounds_scaled and output.repairs:
        penalties=[]
        values=output.repairs[-1].mean
        for index,(lower,upper) in physical_bounds_scaled.items():
            penalties.append(torch.relu(lower-values[...,index]).mean()+torch.relu(values[...,index]-upper).mean())
        if penalties: physical=torch.stack(penalties).mean()
    total=(config.forecast_weight*forecast+config.repair_weight*repair+
           config.identity_weight*identity+config.physical_weight*physical)
    return LossBreakdown(total,forecast,repair,identity,physical)
