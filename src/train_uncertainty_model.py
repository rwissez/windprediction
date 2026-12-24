from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from src.uncertainty.corruption import CorruptionConfig, corrupt_history
from src.uncertainty.dataset import WindDailyDataset, collate_wind_batches, load_daily_index
from src.uncertainty.losses import JointLossConfig, compute_joint_loss
from src.uncertainty.model import WindU6
from src.uncertainty.schema import FeatureSchema
from src.uncertainty.weibull import hurdle_weibull_nll


def load_config(path: Path) -> dict:
    config=yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    required={"data","model","training","loss","inference","split"}
    missing=required-set(config or {})
    if missing: raise ValueError(f"missing config sections: {sorted(missing)}")
    return config


def _seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _filter_index_for_usable_history(
    index: pd.DataFrame,
    history: pd.DataFrame,
    numeric_fields: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = history.reindex(columns=numeric_fields).apply(pd.to_numeric, errors="coerce")
    usable_rows = numeric.notna().any(axis=1)
    usable_ids = set(history.loc[usable_rows, "sample_id"].astype(str))
    keep = index["sample_id"].astype(str).isin(usable_ids)
    kept = index.loc[keep].reset_index(drop=True)
    excluded = index.loc[~keep].copy()
    excluded["exclusion_reason"] = "all_history_numeric_fields_missing"
    return kept, excluded.reset_index(drop=True)


def _prepare(config: dict):
    data_dir=Path(config["data"]["input_dir"])
    train_index=load_daily_index(data_dir,{config["split"]["train"]})
    valid_index=load_daily_index(data_dir,{config["split"]["validation"]})
    history=pd.read_csv(data_dir/"history_inputs.csv",low_memory=False)
    targets=pd.read_csv(data_dir/"future_targets.csv",low_memory=False)
    schema=FeatureSchema.fit(history,set(train_index["sample_id"].astype(str)))
    train_index,train_excluded=_filter_index_for_usable_history(train_index,history,schema.numeric_fields)
    valid_index,valid_excluded=_filter_index_for_usable_history(valid_index,history,schema.numeric_fields)
    train=WindDailyDataset(data_dir,schema,train_index,history=history,targets=targets)
    valid=WindDailyDataset(data_dir,schema,valid_index,history=history,targets=targets)
    excluded=pd.concat([train_excluded,valid_excluded],ignore_index=True)
    return schema,train,valid,excluded


def _loader(dataset,batch_size,shuffle):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,collate_fn=collate_wind_batches,num_workers=0)


def _record_epoch(logs: list[dict], run_dir: Path, row: dict) -> None:
    logs.append(row)
    pd.DataFrame(logs).to_csv(Path(run_dir) / "training_log.csv", index=False)
    print(json.dumps(row), flush=True)


def train(config: dict,dry_run: bool=False) -> dict:
    seed=int(config["training"]["seed"]); _seed_everything(seed)
    schema,train_set,valid_set,pretraining_exclusions=_prepare(config)
    if not len(train_set): raise ValueError("no training samples")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=WindU6(schema,**config["model"]).to(device)
    batch=next(iter(_loader(train_set,min(int(config["training"]["batch_size"]),len(train_set)),False))).to(device)
    generator=torch.Generator(device=device).manual_seed(seed)
    corruption=corrupt_history(batch,CorruptionConfig(),generator)
    input_batch=replace(batch,numeric=corruption.corrupted_numeric)
    output=model(input_batch)
    loss_cfg=JointLossConfig(**config["loss"])
    breakdown=compute_joint_loss(output,batch.target,batch.target_mask,batch.target_weight,
        corruption.clean_numeric,batch.numeric_mask,corruption.repair_mask,
        batch.observed_mask & ~corruption.repair_mask,loss_cfg)
    if not torch.isfinite(breakdown.total): raise ValueError("dry-run loss is not finite")
    summary={"train_samples":len(train_set),"validation_samples":len(valid_set),
             "numeric_fields":len(schema.numeric_fields),"dry_run_loss":float(breakdown.total.detach().cpu()),
             "excluded_all_missing_history":int(len(pretraining_exclusions))}
    if dry_run: return summary

    run_dir=Path(config["data"]["run_dir"])
    if run_dir.exists(): raise FileExistsError(f"refusing existing run directory: {run_dir}")
    run_dir.mkdir(parents=True); schema.save(run_dir/"feature_schema.json")
    pretraining_exclusions.to_csv(run_dir/"pretraining_exclusions.csv",index=False)
    (run_dir/"config.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    print(json.dumps({"stage":"prepared",**summary}),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(config["training"]["learning_rate"]),
                                weight_decay=float(config["training"]["weight_decay"]))
    best=float("inf"); patience=0; logs=[]
    train_loader=_loader(train_set,int(config["training"]["batch_size"]),True)
    valid_loader=_loader(valid_set,int(config["training"]["batch_size"]),False) if len(valid_set) else []
    for epoch in range(1,int(config["training"]["epochs"])+1):
        model.train(); epoch_losses=[]
        for batch in train_loader:
            batch=batch.to(device); optimizer.zero_grad(set_to_none=True)
            corr=corrupt_history(batch,CorruptionConfig(),generator)
            out=model(replace(batch,numeric=corr.corrupted_numeric))
            losses=compute_joint_loss(out,batch.target,batch.target_mask,batch.target_weight,corr.clean_numeric,
                batch.numeric_mask,corr.repair_mask,batch.observed_mask & ~corr.repair_mask,loss_cfg)
            losses.total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),float(config["training"]["gradient_clip"])); optimizer.step()
            epoch_losses.append(float(losses.total.detach().cpu()))
        model.eval(); validation=[]
        with torch.no_grad():
            for batch in valid_loader:
                batch=batch.to(device); out=model(batch)
                w=batch.target_mask.float()*batch.target_weight
                nll=hurdle_weibull_nll(out.forecast,batch.target)
                validation.append(float((nll*w).sum().div(w.sum().clamp_min(1)).cpu()))
        val=float(np.mean(validation)) if validation else float(np.mean(epoch_losses))
        _record_epoch(
            logs,
            run_dir,
            {"epoch":epoch,"train_loss":float(np.mean(epoch_losses)),"validation_nll":val},
        )
        if val<best:
            best=val; patience=0
            torch.save({"model_state":model.state_dict(),"schema":schema.to_dict(),"config":config,
                        "epoch":epoch,"validation_nll":val},run_dir/"best.pt")
        else:
            patience+=1
            if patience>=int(config["training"]["patience"]): break
    manifest={**summary,"best_validation_nll":best,"epochs_completed":len(logs),
              "split_counts":{"train":len(train_set),"validation":len(valid_set)},"seed":seed}
    (run_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


def main() -> None:
    parser=argparse.ArgumentParser(description="Train Wind-U6 without recursive forecasting")
    parser.add_argument("--config",type=Path,default=Path("configs/wind_u6.yaml")); parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(); print(json.dumps(train(load_config(args.config),args.dry_run),indent=2))


if __name__=="__main__": main()
