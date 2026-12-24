from __future__ import annotations

import torch
from torch import nn

from .dropout import MCDropout
from .types import MCPrediction, WindBatch
from .weibull import HurdleWeibullParams, hurdle_weibull_moments


def _enable_dropout_only(model: nn.Module) -> None:
    model.eval()
    for module in model.modules():
        if isinstance(module,MCDropout):
            module.train()


@torch.no_grad()
def mc_predict(model: nn.Module,batch: WindBatch,passes: int=20) -> MCPrediction:
    if passes<2:
        raise ValueError("MC prediction requires at least two passes")
    means=[]; variances=[]; shapes=[]; scales=[]; calms=[]; repair_means=[]; repair_vars=[]
    for _ in range(passes):
        _enable_dropout_only(model)
        output=model(batch)
        mean,var=hurdle_weibull_moments(output.forecast)
        means.append(mean); variances.append(var); shapes.append(output.forecast.shape)
        scales.append(output.forecast.scale); calms.append(output.forecast.calm_probability)
        repair_means.append(output.repairs[-1].mean); repair_vars.append(output.repairs[-1].variance)
    model.eval()
    means_t=torch.stack(means); vars_t=torch.stack(variances)
    rmean=torch.stack(repair_means); rvar=torch.stack(repair_vars)
    data=vars_t.mean(0); epistemic=means_t.var(0,unbiased=False)
    rdata=rvar.mean(0); repistemic=rmean.var(0,unbiased=False)
    parameters=HurdleWeibullParams(torch.stack(shapes),torch.stack(scales),torch.stack(calms))
    return MCPrediction(means_t.mean(0),data,epistemic,data+epistemic,
        parameters.calm_probability.mean(0),parameters.shape.mean(0),parameters.scale.mean(0),
        means_t,parameters,rmean.mean(0),rdata,repistemic,rdata+repistemic)
