import pytest
import torch

from src.models.fcnn.model import FCNN
from src.models.gru.model import GRURegressor
from src.models.lstm.model import LSTMRegressor
from src.models.tcn.model import TCN
from src.models.transformer.model import TransformerRegressor


@pytest.mark.parametrize("factory,input_factory", [
    (lambda out: FCNN(output_size=out), lambda: torch.randn(2, 72, 11)),
    (lambda out: GRURegressor(output_size=out), lambda: torch.randn(2, 72, 11)),
    (lambda out: LSTMRegressor(output_size=out), lambda: torch.randn(2, 72, 11)),
    (lambda out: TCN(output_size=out), lambda: torch.randn(2, 11, 72)),
    (lambda out: TransformerRegressor(output_size=out), lambda: torch.randn(2, 72, 11)),
])
def test_model_supports_one_step_and_direct_72_step_outputs(factory, input_factory):
    x = input_factory()
    one = factory(1)(x)
    many_model = factory(72)
    many = many_model(x)
    assert one.shape == (2,)
    assert many.shape == (2, 72)
    many.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in many_model.parameters())


def test_fcnn_accepts_legacy_flat_and_sequence_inputs():
    model = FCNN(output_size=72)
    assert model(torch.randn(2, 792)).shape == (2, 72)
    with pytest.raises(ValueError):
        model(torch.randn(2, 71, 11))


def test_transformer_rejects_incompatible_head_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        TransformerRegressor(d_model=30, nhead=8, output_size=72)
