from __future__ import annotations

from dataclasses import dataclass

import torch

from .weibull import HurdleWeibullParams, mixture_cdf


def interval_confidence(params: HurdleWeibullParams, center: torch.Tensor,
                        epsilon: float) -> torch.Tensor:
    lower=(center-epsilon).clamp_min(0); upper=center+epsilon
    upper_cdf=mixture_cdf(params,upper)
    lower_cdf=mixture_cdf(params,lower)
    lower_left=torch.where(lower<=0,torch.zeros_like(lower_cdf),lower_cdf)
    return (upper_cdf-lower_left).clamp(0,1)


@dataclass
class ReliabilityResult:
    count: torch.Tensor
    average_confidence: torch.Tensor
    accuracy: torch.Tensor
    ece: torch.Tensor
    rece: torch.Tensor


def reliability_bins(confidence: torch.Tensor, hit: torch.Tensor, n_bins: int=10,
                     valid: torch.Tensor | None=None) -> ReliabilityResult:
    confidence=confidence.reshape(-1).clamp(0,1); hit=hit.reshape(-1).float()
    if valid is not None:
        keep=valid.reshape(-1).bool(); confidence=confidence[keep]; hit=hit[keep]
    index=torch.floor(confidence*n_bins).long().clamp(0,n_bins-1)
    count=torch.bincount(index,minlength=n_bins).to(confidence.dtype)
    sum_c=torch.zeros(n_bins,dtype=confidence.dtype,device=confidence.device).scatter_add_(0,index,confidence)
    sum_h=torch.zeros_like(sum_c).scatter_add_(0,index,hit)
    avg=sum_c/count.clamp_min(1); acc=sum_h/count.clamp_min(1)
    weights=count/count.sum().clamp_min(1); diff=avg-acc
    return ReliabilityResult(count,avg,acc,(weights*diff.abs()).sum(),(weights*diff).sum())


def soft_ece(confidence: torch.Tensor, hit: torch.Tensor, n_bins: int=10) -> torch.Tensor:
    centers=torch.linspace(0,1,n_bins,device=confidence.device,dtype=confidence.dtype)
    distance=(confidence.reshape(-1,1)-centers).abs()
    membership=torch.relu(1-distance*(n_bins-1))
    membership=membership/membership.sum(1,keepdim=True).clamp_min(1e-8)
    count=membership.sum(0); avg=(membership*confidence.reshape(-1,1)).sum(0)/count.clamp_min(1e-8)
    acc=(membership*hit.reshape(-1,1).detach()).sum(0)/count.clamp_min(1e-8)
    return ((count/count.sum().clamp_min(1))*torch.sqrt((avg-acc).square()+1e-8)).sum()


def lead_group_metrics(values: torch.Tensor, valid: torch.Tensor) -> dict[str,float]:
    groups={"1-12":(0,12),"13-24":(12,24),"25-48":(24,48),"49-72":(48,72)}
    result={}
    for name,(lo,hi) in groups.items():
        selected=values[...,lo:hi][valid[...,lo:hi]]
        result[name]=float(selected.mean()) if selected.numel() else float("nan")
    return result
