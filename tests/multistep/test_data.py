import numpy as np

from src.multistep.data import concatenate_batches
from src.multistep.windows import OriginBatch


def make(count, start):
    return OriginBatch(np.full((count,72,11),start,np.float32), np.full((count,72),start,np.float32),
        np.ones((count,72),bool), np.asarray([str(start+i) for i in range(count)]),
        np.full((count,72),str(start),dtype="U32"), np.ones((count,72),np.uint8), np.arange(count))


def test_combines_train_and_earlystop_without_losing_origin_metadata():
    combined = concatenate_batches([make(2,1), make(3,10)])
    assert combined.X.shape == (5,72,11)
    assert combined.target_mask.all()
    assert combined.origin_times_utc.tolist() == ["1", "2", "10", "11", "12"]
    assert combined.y_knots[0,0] == 1 and combined.y_knots[-1,0] == 10
