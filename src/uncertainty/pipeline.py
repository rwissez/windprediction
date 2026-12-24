from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from .corruption import CorruptionConfig,corrupt_history
from .dataset import WindDailyDataset,load_daily_index
from .export import export_predictions,forecast_frame,repair_frame
from .losses import JointLossConfig,compute_joint_loss
from .mc import mc_predict
from .model import WindU6
from .schema import FeatureSchema


def run_synthetic_contract(input_dir:Path,output_dir:Path,seed:int=0)->dict:
    """Exercise the complete contract on a caller-owned tiny dataset; never discovers project data."""
    input_dir=Path(input_dir); index=load_daily_index(input_dir,{"train"})
    history=pd.read_csv(input_dir/"history_inputs.csv",low_memory=False)
    schema=FeatureSchema.fit(history,set(index.sample_id.astype(str)))
    batch=WindDailyDataset(input_dir,schema,index)[0]
    torch.manual_seed(seed); model=WindU6(schema,dimension=16,heads=4,layers=6,dropout=.2,uem_samples=2)
    generator=torch.Generator().manual_seed(seed); corruption=corrupt_history(batch,CorruptionConfig(),generator)
    output=model(replace(batch,numeric=corruption.corrupted_numeric))
    losses=compute_joint_loss(output,batch.target,batch.target_mask,batch.target_weight,corruption.clean_numeric,
        batch.numeric_mask,corruption.repair_mask,batch.observed_mask & ~corruption.repair_mask,JointLossConfig())
    if not torch.isfinite(losses.total): raise ValueError("integration loss is not finite")
    prediction=mc_predict(model,batch,passes=2); export_predictions(output_dir,batch,prediction,schema)
    return {"forecast_rows":len(forecast_frame(batch,prediction)),"repair_rows":len(repair_frame(batch,prediction,schema)),"loss":float(losses.total.detach())}
