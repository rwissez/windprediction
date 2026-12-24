import torch

from src.uncertainty.calibrate_ccr import bounded_ccr_search
from src.uncertainty.confidence import interval_confidence, reliability_bins
from src.uncertainty.weibull import HurdleWeibullParams


def test_confidence_includes_zero_atom_and_bins_conserve_samples():
    params=HurdleWeibullParams(torch.ones(2,3)*2,torch.ones(2,3)*3,torch.ones(2,3)*.4)
    center=torch.zeros(3)
    confidence=interval_confidence(params,center,1.0)
    assert (confidence>=.4).all()
    c=torch.tensor([0.,.1,.5,1.]); hit=torch.tensor([0.,1.,1.,1.])
    bins=reliability_bins(c,hit,n_bins=2)
    assert bins.count.sum().item()==4
    assert torch.isfinite(bins.ece) and torch.isfinite(bins.rece)


def test_bounded_search_obeys_budget_and_guardrails():
    calls=[]
    def evaluate(c):
        calls.append(c)
        return {"ece":(c-.2)**2+.01,"rece":.2-c,"mae":1.0,"crps":1.0,"width90":2.0}
    result=bounded_ccr_search(evaluate,{"ece":.2,"rece":.2,"mae":1.0,"crps":1.0,"width90":2.0},max_linear=8)
    assert len(calls)<=10
    assert result.best.metrics["mae"]<=1.02
    assert result.best.metrics["ece"]<=.2


def test_bounded_search_reverses_when_toward_zero_is_worse():
    def evaluate(c):
        return {"ece":(c-.7)**2+.01,"rece":.2-c,"mae":1.0,"crps":1.0,"width90":2.0}
    result=bounded_ccr_search(evaluate,{"ece":.6,"rece":.3,"mae":1.0,"crps":1.0,"width90":2.0},max_linear=8)
    assert abs(result.best.coefficient-.7)<.11
