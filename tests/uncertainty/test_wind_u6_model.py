import torch

from src.uncertainty.dropout import MCDropout
from src.uncertainty.mc import mc_predict, _enable_dropout_only
from src.uncertainty.model import WindU6
from src.uncertainty.schema import FeatureSchema
from src.uncertainty.types import WindBatch


def _schema():
    return FeatureSchema(["a","b"],["cat"],{"a":0,"b":0},{"a":1,"b":1},{"cat":{"X":2}},{"W":2})


def _batch():
    b=1
    return WindBatch(["x"],["t"],torch.randn(b,72,2),torch.ones(b,72,2,dtype=torch.bool),
      torch.ones(b,72,2,dtype=torch.bool),torch.ones(b,72,2),torch.randn(b,72,10),torch.randn(b,72,10),
      torch.ones(b,72,1,dtype=torch.long)*2,torch.ones(b,72,16,dtype=torch.long)*2,
      torch.rand(b,72)*10,torch.ones(b,72,dtype=torch.bool),torch.ones(b,72),torch.ones(b,72,dtype=torch.bool))


def test_wind_u6_outputs_and_mc_variance_decomposition():
    torch.manual_seed(4)
    model=WindU6(_schema(),dimension=32,heads=4,layers=6,dropout=0.25,uem_samples=2)
    batch=_batch(); model.eval()
    a=model(batch); b=model(batch)
    assert a.forecast.shape.shape==(1,72) and len(a.repairs)==6
    assert a.forecast.shape.shape==b.forecast.shape.shape
    assert torch.allclose(a.forecast.scale,b.forecast.scale)
    mc=mc_predict(model,batch,passes=3)
    assert mc.forecast_samples.shape==(3,1,72)
    assert torch.allclose(mc.forecast_total_variance,
                          mc.forecast_data_variance+mc.forecast_model_variance)
    assert (mc.forecast_model_variance>0).any()
    assert not model.training
    assert all(not m.training for m in model.modules() if not isinstance(m,torch.nn.Dropout))


def test_mc_enables_only_designated_dropout_layers():
    model=WindU6(_schema(),dimension=32,heads=4,layers=6,dropout=0.25,uem_samples=2)
    _enable_dropout_only(model)
    assert all(m.training for m in model.modules() if isinstance(m,MCDropout))
    ordinary=[m for m in model.modules() if isinstance(m,torch.nn.Dropout) and not isinstance(m,MCDropout)]
    assert ordinary and all(not m.training for m in ordinary)
