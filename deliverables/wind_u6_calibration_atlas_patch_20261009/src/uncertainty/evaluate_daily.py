from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable,Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .export import forecast_frame,repair_frame
from .schema import FeatureSchema
from .types import MCPrediction,WindBatch


@dataclass
class DailyEvaluationResult:
    forecasts:pd.DataFrame
    repairs:pd.DataFrame
    metrics:pd.DataFrame


def evaluate_daily(batches:Iterable[WindBatch],predictor:Callable[[WindBatch],MCPrediction],schema:FeatureSchema,
                   include_repairs:bool=True)->DailyEvaluationResult:
    forecasts=[]; repairs=[]; metrics=[]
    for batch in batches:
        mc=predictor(batch); frame=forecast_frame(batch,mc)
        truth=batch.target.cpu().numpy(); valid=batch.target_mask.cpu().numpy(); pred=mc.forecast_mean.cpu().numpy()
        frame["true_wind_knots"]=truth.reshape(-1); frame["target_valid"]=valid.reshape(-1)
        forecasts.append(frame)
        if include_repairs:
            repairs.append(repair_frame(batch,mc,schema))
        for b,sid in enumerate(batch.sample_ids):
            keep=valid[b]
            if keep.any():
                error=pred[b,keep]-truth[b,keep]
                metrics.append({"sample_id":sid,"issue_time_utc":batch.issue_times[b],"mae":float(np.abs(error).mean()),"rmse":float(np.sqrt((error**2).mean())),"valid_points":int(keep.sum())})
    return DailyEvaluationResult(pd.concat(forecasts,ignore_index=True) if forecasts else pd.DataFrame(),
        pd.concat(repairs,ignore_index=True) if repairs else pd.DataFrame(),pd.DataFrame(metrics))


def save_basic_figures(result:DailyEvaluationResult,output_dir:Path)->None:
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    f=result.forecasts
    if f.empty: return
    pivot=f.pivot_table(index="issue_time_utc",columns="lead",values="confidence_within_1kn")
    fig,ax=plt.subplots(figsize=(12,5)); im=ax.imshow(pivot,aspect="auto",vmin=0,vmax=1,cmap="viridis"); ax.set(title="Forecast confidence",xlabel="Lead",ylabel="Issue day"); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(output_dir/"forecast_confidence_heatmap.png",dpi=300); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,col,title in zip(axes,["data_std_knots","model_std_knots","total_std_knots"],["Data std","Model std","Total std"]):
        p=f.pivot_table(index="issue_time_utc",columns="lead",values=col); im=ax.imshow(p,aspect="auto",cmap="magma"); ax.set_title(title); fig.colorbar(im,ax=ax)
    fig.tight_layout(); fig.savefig(output_dir/"uncertainty_components.png",dpi=300); plt.close(fig)
    day=f[f.issue_time_utc==f.issue_time_utc.iloc[0]]; x=day.lead.to_numpy(); mean=day.predicted_mean_knots.to_numpy(); lo=day.p05_knots.to_numpy(); hi=day.p95_knots.to_numpy()
    fig,ax=plt.subplots(figsize=(12,4)); ax.plot(x,mean,label="mean"); ax.fill_between(x,lo,hi,alpha=.25,label="90% interval"); ax.legend(); ax.set(xlabel="Lead",ylabel="Wind speed (knots)",title="Daily forecast interval"); fig.tight_layout(); fig.savefig(output_dir/"forecast_interval_daily.png",dpi=300); plt.close(fig)
    valid=f["target_valid"].astype(bool) if "target_valid" in f else pd.Series(False,index=f.index)
    if valid.any():
        fv=f.loc[valid].copy(); fv["hit"]=(fv.true_wind_knots-fv.predicted_mean_knots).abs()<=1
        fv["bin"]=np.minimum((fv.confidence_within_1kn*10).astype(int),9)
        rel=fv.groupby("bin").agg(confidence=("confidence_within_1kn","mean"),accuracy=("hit","mean"),count=("hit","size"))
        fig,ax=plt.subplots(figsize=(5,5)); ax.plot([0,1],[0,1],"--",label="ideal"); ax.plot(rel.confidence,rel.accuracy,"o-",label="frozen model"); ax.set(xlim=(0,1),ylim=(0,1),xlabel="Confidence",ylabel="Accuracy",title="Reliability"); ax.legend(); fig.tight_layout(); fig.savefig(output_dir/"reliability_before_after.png",dpi=300); plt.close(fig)
        groups=pd.cut(fv.lead,[0,12,24,48,72],labels=["1-12","13-24","25-48","49-72"])
        summary=fv.assign(group=groups).groupby("group",observed=True).apply(lambda g:pd.Series({"MAE":(g.true_wind_knots-g.predicted_mean_knots).abs().mean(),"Coverage90":((g.true_wind_knots>=g.p05_knots)&(g.true_wind_knots<=g.p95_knots)).mean(),"Width90":(g.p95_knots-g.p05_knots).mean()}),include_groups=False)
        fig,axes=plt.subplots(1,3,figsize=(12,4));
        for ax,col in zip(axes,summary.columns): summary[col].plot.bar(ax=ax,title=col); ax.tick_params(axis="x",rotation=30)
        fig.tight_layout(); fig.savefig(output_dir/"calibration_lead_metrics.png",dpi=300); plt.close(fig)
    if not result.repairs.empty:
        first=result.repairs[result.repairs.sample_id==result.repairs.sample_id.iloc[0]]
        rp=first.pivot_table(index="field",columns="history_time_utc",values="confidence")
        fig,ax=plt.subplots(figsize=(12,max(3,.25*len(rp)))); im=ax.imshow(rp,aspect="auto",vmin=0,vmax=1,cmap="viridis"); ax.set(title="Repair confidence",xlabel="History time",ylabel="Field"); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(output_dir/"repair_confidence_heatmap.png",dpi=300); plt.close(fig)
