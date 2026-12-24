from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .confidence import interval_confidence
from .schema import FeatureSchema
from .types import MCPrediction, WindBatch
from .weibull import mixture_quantile


FORECAST_COLUMNS=["issue_time_utc","target_time_utc","lead","predicted_mean_knots","predicted_median_knots",
 "weibull_shape","weibull_scale","calm_probability","data_std_knots","model_std_knots","total_std_knots",
 "p05_knots","p50_knots","p95_knots","confidence_within_1kn"]
REPAIR_COLUMNS=["sample_id","history_time_utc","field","observed_value","predicted_value","data_std","model_std",
 "total_std","confidence","repair_applied","repair_reason"]


def forecast_frame(batch:WindBatch,mc:MCPrediction)->pd.DataFrame:
    q05=mixture_quantile(mc.parameter_samples,.05).cpu(); q50=mixture_quantile(mc.parameter_samples,.5).cpu(); q95=mixture_quantile(mc.parameter_samples,.95).cpu()
    conf=interval_confidence(mc.parameter_samples,mc.forecast_mean,1.0).cpu()
    rows=[]
    target_times=(batch.metadata or {}).get("target_times",[[f"lead_{i}" for i in range(1,73)] for _ in batch.sample_ids])
    for b,sid in enumerate(batch.sample_ids):
        for i in range(72):
            rows.append([batch.issue_times[b],target_times[b][i],i+1,float(mc.forecast_mean[b,i].cpu()),float(q50[b,i]),
                float(mc.shape[b,i].cpu()),float(mc.scale[b,i].cpu()),float(mc.calm_probability[b,i].cpu()),
                float(mc.forecast_data_variance[b,i].sqrt().cpu()),float(mc.forecast_model_variance[b,i].sqrt().cpu()),
                float(mc.forecast_total_variance[b,i].sqrt().cpu()),float(q05[b,i]),float(q50[b,i]),float(q95[b,i]),float(conf[b,i])])
    return pd.DataFrame(rows,columns=FORECAST_COLUMNS)


def repair_frame(batch:WindBatch,mc:MCPrediction,schema:FeatureSchema)->pd.DataFrame:
    if mc.repair_mean is None: return pd.DataFrame(columns=REPAIR_COLUMNS)
    rows=[]; times=(batch.metadata or {}).get("history_times",[[f"history_{i}" for i in range(72)] for _ in batch.sample_ids])
    for b,sid in enumerate(batch.sample_ids):
        for t in range(72):
            for f,field in enumerate(schema.numeric_fields):
                scale=schema.numeric_scale[field]; center=schema.numeric_center[field]
                pred=float(mc.repair_mean[b,t,f].cpu())*scale+center
                observed=float(batch.numeric[b,t,f].cpu())*scale+center if batch.numeric_mask[b,t,f] else np.nan
                ds=float(mc.repair_data_variance[b,t,f].clamp_min(0).sqrt().cpu())*scale
                ms=float(mc.repair_model_variance[b,t,f].clamp_min(0).sqrt().cpu())*scale
                ts=math.sqrt(ds*ds+ms*ms)
                tolerance=max(scale,1e-8)  # one train-IQR in this field's native unit
                confidence=math.erf(tolerance/(math.sqrt(2)*max(ts,1e-8)))
                applied=not bool(batch.observed_mask[b,t,f])
                rows.append([sid,times[b][t],field,observed,pred,ds,ms,ts,confidence,applied,"missing_or_nonobserved" if applied else "none"])
    return pd.DataFrame(rows,columns=REPAIR_COLUMNS)


def export_predictions(output_dir:Path,batch:WindBatch,mc:MCPrediction,schema:FeatureSchema)->tuple[Path,Path]:
    output_dir=Path(output_dir)
    if output_dir.exists(): raise FileExistsError(f"refusing existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    forecast_path=output_dir/"wind_forecast.csv"; repair_path=output_dir/"repair_predictions.csv"
    forecast_frame(batch,mc).to_csv(forecast_path,index=False); repair_frame(batch,mc,schema).to_csv(repair_path,index=False)
    return repair_path,forecast_path
