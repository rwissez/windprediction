import torch

from src.uncertainty.weibull import (HurdleWeibullParams, hurdle_weibull_cdf,
    hurdle_weibull_moments, hurdle_weibull_nll, mixture_cdf, mixture_quantile)


def test_weibull_probability_operations_are_stable_and_include_zero_atom():
    shape=torch.tensor([2.0],requires_grad=True); scale=torch.tensor([3.0],requires_grad=True)
    p0=torch.tensor([0.0]); params=HurdleWeibullParams(shape,scale,p0)
    y=torch.tensor([2.5])
    expected=-torch.distributions.Weibull(scale,shape).log_prob(y)
    assert torch.allclose(hurdle_weibull_nll(params,y),expected,atol=1e-5)
    mean,var=hurdle_weibull_moments(params)
    assert torch.allclose(mean,torch.distributions.Weibull(scale,shape).mean,atol=1e-5)
    assert torch.allclose(var,torch.distributions.Weibull(scale,shape).variance,atol=1e-5)
    loss=hurdle_weibull_nll(params,y).sum(); loss.backward()
    assert torch.isfinite(shape.grad).all() and torch.isfinite(scale.grad).all()

    mixed=HurdleWeibullParams(torch.ones(2,1)*2,torch.ones(2,1)*3,torch.tensor([[0.3],[0.5]]))
    assert torch.allclose(mixture_cdf(mixed,torch.tensor([0.0])),torch.tensor([0.4]))
    q=mixture_quantile(mixed,torch.tensor(0.8))
    assert q.item()>0 and torch.allclose(mixture_cdf(mixed,q),torch.tensor([0.8]),atol=2e-4)
    grid=torch.tensor([-1.0,0.0,0.001,100.0])[:,None]
    c=hurdle_weibull_cdf(HurdleWeibullParams(torch.tensor([0.05]),torch.tensor([100.]),torch.tensor([0.2])),grid)
    assert torch.isfinite(c).all() and (c[1:]>=c[:-1]).all()
    heavy=HurdleWeibullParams(torch.tensor([[.2]]),torch.tensor([[3.]]),torch.tensor([[0.]]))
    q95=mixture_quantile(heavy,.95)
    assert torch.allclose(mixture_cdf(heavy,q95),torch.tensor([.95]),atol=2e-4)
