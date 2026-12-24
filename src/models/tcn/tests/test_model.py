import torch

from src.models.tcn.model import TCN


def test_tcn_preserves_batch_output_shape_and_accepts_channels_first():
    model = TCN()
    result = model(torch.randn(4, 11, 72))
    assert result.shape == (4,)


def test_tcn_rejects_wrong_feature_count():
    model = TCN()
    try:
        model(torch.randn(2, 10, 72))
    except ValueError as exc:
        assert "11" in str(exc)
    else:
        raise AssertionError("expected invalid channel count to raise ValueError")
