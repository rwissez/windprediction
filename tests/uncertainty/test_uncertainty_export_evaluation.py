from pathlib import Path

import torch
import pytest

from src.uncertainty.evaluate_daily import evaluate_daily
from src.uncertainty.export import FORECAST_COLUMNS, export_predictions, forecast_frame, repair_frame
from src.uncertainty.schema import FeatureSchema
from src.uncertainty.types import MCPrediction, WindBatch
from src.uncertainty.weibull import HurdleWeibullParams


def _objects(value=1.0):
    schema=FeatureSchema(["sknt"],[],{"sknt":0},{"sknt":2},{},{})
    batch=WindBatch(["s"],["2026-01-02T00:00:00Z"],torch.ones(1,72,1)*value,torch.ones(1,72,1,dtype=torch.bool),
      torch.ones(1,72,1,dtype=torch.bool),torch.ones(1,72,1),torch.zeros(1,72,10),torch.zeros(1,72,10),
      torch.zeros(1,72,0,dtype=torch.long),torch.zeros(1,72,16,dtype=torch.long),torch.ones(1,72),
      torch.ones(1,72,dtype=torch.bool),torch.ones(1,72),torch.ones(1,72,dtype=torch.bool),
      {"numeric_fields":["sknt"],"history_times":[[f"h{i}" for i in range(72)]],"target_times":[[f"t{i}" for i in range(72)]]})
    params=HurdleWeibullParams(torch.ones(2,1,72)*2,torch.ones(2,1,72)*3,torch.ones(2,1,72)*.1)
    mc=MCPrediction(torch.ones(1,72)*2,torch.ones(1,72),torch.ones(1,72)*.5,torch.ones(1,72)*1.5,
      torch.ones(1,72)*.1,torch.ones(1,72)*2,torch.ones(1,72)*3,torch.ones(2,1,72)*2,params,
      torch.ones(1,72,1),torch.ones(1,72,1),torch.ones(1,72,1)*.5,torch.ones(1,72,1)*1.5)
    return schema,batch,mc


def test_exports_exact_72_rows_and_refuses_overwrite(tmp_path:Path):
    schema,batch,mc=_objects(); frame=forecast_frame(batch,mc)
    assert list(frame)==FORECAST_COLUMNS and len(frame)==72
    assert (frame["p05_knots"]<=frame["p50_knots"]).all() and (frame["p50_knots"]<=frame["p95_knots"]).all()
    export_predictions(tmp_path/"out",batch,mc,schema)
    with pytest.raises(FileExistsError): export_predictions(tmp_path/"out",batch,mc,schema)


def test_daily_evaluation_uses_each_observed_batch_without_feedback():
    schema,a,mc=_objects(1.0); _,b,_=_objects(9.0); seen=[]
    def predictor(batch): seen.append(float(batch.numeric[0,0,0])); return mc
    result=evaluate_daily([a,b],predictor,schema)
    assert seen==[1.0,9.0] and len(result.forecasts)==144


def test_repair_confidence_uses_each_fields_training_scale():
    schema,batch,mc=_objects()
    schema.numeric_fields=["a","b"]; schema.numeric_center={"a":0,"b":0}; schema.numeric_scale={"a":2,"b":10}
    batch.numeric=batch.numeric.expand(-1,-1,2).clone(); batch.numeric_mask=batch.numeric_mask.expand(-1,-1,2).clone(); batch.observed_mask=batch.observed_mask.expand(-1,-1,2).clone()
    mc.repair_mean=mc.repair_mean.expand(-1,-1,2).clone(); mc.repair_data_variance=mc.repair_data_variance.expand(-1,-1,2).clone(); mc.repair_model_variance=mc.repair_model_variance.expand(-1,-1,2).clone(); mc.repair_total_variance=mc.repair_total_variance.expand(-1,-1,2).clone()
    frame=repair_frame(batch,mc,schema)
    confidence=frame.groupby("field").confidence.mean()
    assert confidence["a"]==pytest.approx(confidence["b"])
