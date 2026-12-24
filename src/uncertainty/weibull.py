from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class HurdleWeibullParams:
    shape: torch.Tensor
    scale: torch.Tensor
    calm_probability: torch.Tensor

    @classmethod
    def from_logits(cls, shape_logit: torch.Tensor, scale_logit: torch.Tensor,
                    calm_logit: torch.Tensor, eps: float=1e-4) -> "HurdleWeibullParams":
        return cls(F.softplus(shape_logit).clamp(eps,100.0),
                   F.softplus(scale_logit).clamp(eps,1e4),
                   torch.sigmoid(calm_logit).clamp(eps,1-eps))


def hurdle_weibull_nll(params: HurdleWeibullParams, target: torch.Tensor) -> torch.Tensor:
    a=params.shape.clamp(1e-4,100.0); lam=params.scale.clamp(1e-4,1e4)
    p=params.calm_probability.clamp(1e-7,1-1e-7)
    positive=target>0
    y=target.clamp_min(1e-8)
    log_ratio=torch.log(y)-torch.log(lam)
    power=torch.exp((a*log_ratio).clamp(-60,60))
    positive_nll=-torch.log1p(-p)-torch.log(a)+torch.log(lam)-(a-1)*log_ratio+power
    return torch.where(positive,positive_nll,-torch.log(p))


def hurdle_weibull_moments(params: HurdleWeibullParams) -> tuple[torch.Tensor,torch.Tensor]:
    a=params.shape.clamp(1e-4,100.0); lam=params.scale.clamp(1e-4,1e4)
    keep=1-params.calm_probability.clamp(0,1)
    mean_positive=lam*torch.exp(torch.lgamma(1+1/a))
    second_positive=lam.square()*torch.exp(torch.lgamma(1+2/a).clamp(max=80))
    mean=keep*mean_positive
    variance=(keep*second_positive-mean.square()).clamp_min(0)
    return mean,variance


def hurdle_weibull_cdf(params: HurdleWeibullParams, value: torch.Tensor) -> torch.Tensor:
    a=params.shape.clamp(1e-4,100.0); lam=params.scale.clamp(1e-4,1e4)
    p=params.calm_probability.clamp(0,1)
    positive=value.clamp_min(0)
    power=torch.exp((a*(torch.log(positive.clamp_min(1e-30))-torch.log(lam))).clamp(-80,80))
    continuous=-torch.expm1(-power)
    cdf=p+(1-p)*continuous
    return torch.where(value<0,torch.zeros_like(cdf),torch.where(value==0,p,cdf)).clamp(0,1)


def mixture_cdf(params: HurdleWeibullParams, value: torch.Tensor) -> torch.Tensor:
    return hurdle_weibull_cdf(params,value).mean(dim=0)


def mixture_quantile(params: HurdleWeibullParams, probability: torch.Tensor | float,
                     iterations: int=64) -> torch.Tensor:
    target=torch.as_tensor(probability,dtype=params.scale.dtype,device=params.scale.device)
    target=torch.broadcast_to(target,params.scale.shape[1:]).clamp(0,1)
    atom=params.calm_probability.mean(0)
    low=torch.zeros_like(atom)
    high=params.scale.max(0).values*50+1
    for _ in range(32):
        insufficient=mixture_cdf(params,high)<target
        if not insufficient.any():
            break
        high=torch.where(insufficient,(high*2).clamp_max(1e12),high)
    for _ in range(iterations):
        mid=(low+high)/2
        go_right=mixture_cdf(params,mid)<target
        low=torch.where(go_right,mid,low); high=torch.where(go_right,high,mid)
    result=(low+high)/2
    return torch.where(target<=atom,torch.zeros_like(result),result)
