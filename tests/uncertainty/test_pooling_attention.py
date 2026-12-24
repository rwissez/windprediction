import torch

from src.uncertainty.pooling_attention import MultiScalePoolingAttention


def test_attention_is_mask_aware_and_has_finite_gradients():
    torch.manual_seed(1)
    model=MultiScalePoolingAttention(64,4,(1,2,4,8),dropout=0.0)
    x=torch.randn(2,72,64,requires_grad=True)
    mask=torch.ones(2,72,dtype=torch.bool); mask[0,60:]=False; mask[1]=False
    y=model(x,mask)
    x2=x.detach().clone(); x2[0,60:]=9999
    y2=model(x2,mask)
    assert y.shape==(2,72,64)
    assert torch.allclose(y[0,:60],y2[0,:60],atol=1e-5)
    assert torch.equal(y[1],torch.zeros_like(y[1]))
    assert torch.isfinite(y).all()
    y.sum().backward(); assert torch.isfinite(x.grad).all()
    assert model.pool_factors==(1,2,4,8)
