import torch

from src.uncertainty.iterative_fem import IterativeFEM


def test_six_udl_blocks_produce_repair_distributions_and_gradients():
    torch.manual_seed(2)
    model=IterativeFEM(64,3,layers=6,heads=4,dropout=0.1,uem_samples=2)
    hidden=torch.randn(2,72,64,requires_grad=True)
    mask=torch.ones(2,72,dtype=torch.bool); mask[1,70:]=False
    quality=torch.ones(2,72,3)
    result=model(hidden,mask,quality)
    assert len(result.repairs)==len(result.gates)==len(model.blocks)==6
    assert len({id(b) for b in model.blocks})==6
    assert result.repairs[-1].mean.shape==(2,72,3)
    assert (result.repairs[-1].variance>0).all()
    assert all(((g>=0)&(g<=1)).all() for g in result.gates)
    assert torch.equal(result.hidden[1,70:],torch.zeros_like(result.hidden[1,70:]))
    (result.hidden.sum()+sum(r.mean.sum() for r in result.repairs)).backward()
    assert all(any(p.grad is not None for p in b.parameters()) for b in model.blocks)
