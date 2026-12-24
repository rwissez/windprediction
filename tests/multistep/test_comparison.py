import numpy as np
import pytest

from src.multistep.compare import score_by_source, assert_shared_alignment
from src.multistep.windows import OriginBatch


def test_comparison_rejects_misaligned_origins_and_reports_source_counts():
    y = np.ones((2, 72), dtype=np.float32)
    mask = np.ones_like(y, dtype=bool)
    source = np.ones_like(y, dtype=np.uint8)
    source[0, 4] = 2
    times = np.asarray(["2022-01-01T00:15:00Z", "2022-01-02T00:15:00Z"], dtype="U32")
    batch = OriginBatch(np.zeros((2,72,11), np.float32), y, mask, times,
                        np.tile(times[:,None],(1,72)), source, np.arange(2))
    values = score_by_source(np.zeros_like(y), batch)
    assert values["raw_20min"]["valid_count"] == 143
    assert values["five_minute_aggregate"]["valid_count"] == 1
    with pytest.raises(ValueError, match="alignment"):
        assert_shared_alignment({"a": times, "b": times[::-1]})
