import torch

from src.uncertainty.corruption import CorruptionConfig, corrupt_history
from src.uncertainty.types import WindBatch


def _batch():
    shape=(1,72,2)
    return WindBatch(["x"],["t"],torch.arange(144).float().reshape(shape),torch.ones(shape,dtype=torch.bool),
        torch.ones(shape,dtype=torch.bool),torch.ones(shape),torch.zeros(1,72,10),torch.zeros(1,72,10),
        torch.zeros(1,72,0,dtype=torch.long),torch.zeros(1,72,16,dtype=torch.long),torch.ones(1,72),
        torch.ones(1,72,dtype=torch.bool),torch.ones(1,72),torch.ones(1,72,dtype=torch.bool),
        {"numeric_fields":["tmpf","drct"]})


def test_corruption_is_reproducible_and_preserves_clean_targets():
    batch=_batch(); batch.observed_mask[:,10:12,0]=False
    cfg=CorruptionConfig(point_probability=0.1, block_probability=1.0, anomaly_probability=0.1)
    a=corrupt_history(batch,cfg,torch.Generator().manual_seed(5))
    b=corrupt_history(batch,cfg,torch.Generator().manual_seed(5))
    assert torch.equal(a.repair_mask,b.repair_mask)
    assert torch.equal(a.clean_numeric,batch.numeric)
    assert not (a.repair_mask & ~batch.observed_mask).any()
    assert torch.all((a.corruption_kind>=0)&(a.corruption_kind<=3))
    assert not torch.equal(a.corrupted_numeric,batch.numeric)
