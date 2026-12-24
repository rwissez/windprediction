from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.train_uncertainty_model import load_config, _seed_everything
from src.uncertainty.calibrate_ccr import bounded_ccr_search
from src.uncertainty.confidence import interval_confidence, reliability_bins, soft_ece
from src.uncertainty.dataset import WindDailyDataset, collate_wind_batches, load_daily_index
from src.uncertainty.mc import mc_predict
from src.uncertainty.model import WindU6
from src.uncertainty.schema import FeatureSchema
from src.uncertainty.weibull import HurdleWeibullParams, hurdle_weibull_moments, hurdle_weibull_nll, mixture_quantile


def _load(checkpoint_path: Path,device):
    checkpoint=torch.load(checkpoint_path,map_location=device,weights_only=False)
    schema=FeatureSchema(**checkpoint["schema"]); config=checkpoint["config"]
    model=WindU6(schema,**config["model"]).to(device); model.load_state_dict(checkpoint["model_state"])
    return checkpoint,schema,config,model


def _loader(data_dir,schema,role,batch_size):
    ds=WindDailyDataset(data_dir,schema,load_daily_index(data_dir,{role}))
    return DataLoader(ds,batch_size=batch_size,shuffle=False,collate_fn=collate_wind_batches,num_workers=0)


@torch.no_grad()
def evaluate_model(model,loader,passes:int,epsilon:float=1.0):
    predictions=[]; truths=[]; valids=[]; confidences=[]; widths=[]; crps=[]
    for batch in loader:
        batch=batch.to(next(model.parameters()).device); mc=mc_predict(model,batch,passes)
        valid=batch.target_mask; predictions.append(mc.forecast_mean.cpu()); truths.append(batch.target.cpu()); valids.append(valid.cpu())
        conf=interval_confidence(mc.parameter_samples,mc.forecast_mean,epsilon); confidences.append(conf.cpu())
        q05=mixture_quantile(mc.parameter_samples,.05); q95=mixture_quantile(mc.parameter_samples,.95); widths.append((q95-q05).cpu())
        scores=[]
        for q in (.1,.25,.5,.75,.9):
            quant=mixture_quantile(mc.parameter_samples,q); error=batch.target-quant
            scores.append(torch.maximum(q*error,(q-1)*error))
        crps.append((2*torch.stack(scores).mean(0)).cpu())
    pred=torch.cat(predictions); truth=torch.cat(truths); valid=torch.cat(valids)
    conf=torch.cat(confidences); width=torch.cat(widths); crps_t=torch.cat(crps)
    hit=(truth-pred).abs()<=epsilon; bins=reliability_bins(conf,hit,10,valid)
    err=(truth-pred).abs()[valid]
    return {"ece":float(bins.ece),"rece":float(bins.rece),"mae":float(err.mean()),
            "crps":float(crps_t[valid].mean()),"width90":float(width[valid].mean())}


def _finetune(model,base_state,loader,coefficient,config,seed):
    model.load_state_dict(base_state); _seed_everything(seed)
    optimizer=torch.optim.Adam(model.parameters(),lr=float(config["calibration"]["learning_rate"]))
    alpha=float(config["calibration"]["alpha"]); m=int(config["calibration"]["mc_passes_train"])
    for _ in range(int(config["calibration"]["epochs"])):
        model.train()
        for batch in loader:
            batch=batch.to(next(model.parameters()).device); optimizer.zero_grad(set_to_none=True)
            params=[]; means=[]; nll=[]
            for _ in range(m):
                out=model(batch); params.append(out.forecast); means.append(hurdle_weibull_moments(out.forecast)[0]); nll.append(hurdle_weibull_nll(out.forecast,batch.target))
            mixed=HurdleWeibullParams(torch.stack([p.shape for p in params]),torch.stack([p.scale for p in params]),torch.stack([p.calm_probability for p in params]))
            center=torch.stack(means).mean(0); conf=interval_confidence(mixed,center,1.0)
            hit=((batch.target-center).abs()<=1.0).float(); weights=batch.target_mask.float()*batch.target_weight
            base=(torch.stack(nll).mean(0)*weights).sum()/weights.sum().clamp_min(1)
            calibration=soft_ece(conf[batch.target_mask],hit[batch.target_mask])+coefficient*conf[batch.target_mask].mean()
            (base+alpha*calibration).backward(); optimizer.step()
    return copy.deepcopy(model.state_dict())


def calibrate(checkpoint_path:Path,output_dir:Path,dry_run:bool=False):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint,schema,config,model=_load(checkpoint_path,device); data_dir=Path(config["data"]["input_dir"])
    batch_size=int(config["training"]["batch_size"]); passes=int(config["inference"]["mc_passes"])
    fit=_loader(data_dir,schema,config["split"]["calibration_fit"],batch_size)
    select=_loader(data_dir,schema,config["split"]["calibration_select"],batch_size)
    audit=_loader(data_dir,schema,config["split"]["calibration_audit"],batch_size)
    if dry_run:
        return {"fit_samples":len(fit.dataset),"select_samples":len(select.dataset),"audit_samples":len(audit.dataset)}
    if output_dir.exists(): raise FileExistsError(f"refusing existing calibration directory: {output_dir}")
    base_state=copy.deepcopy(model.state_dict()); base_metrics=evaluate_model(model,select,passes)
    states={0.0:base_state}; seed=int(config["training"]["seed"])
    def evaluate(c):
        states[c]=_finetune(model,base_state,fit,c,config,seed); model.load_state_dict(states[c])
        return evaluate_model(model,select,passes)
    search=bounded_ccr_search(evaluate,base_metrics,int(config["calibration"]["max_linear_candidates"]))
    model.load_state_dict(states[search.best.coefficient]); audit_metrics=evaluate_model(model,audit,passes)
    output_dir.mkdir(parents=True)
    torch.save({**checkpoint,"model_state":model.state_dict(),"calibration_coefficient":search.best.coefficient},output_dir/"calibrated.pt")
    manifest={"base_metrics":base_metrics,"best_coefficient":search.best.coefficient,"select_metrics":search.best.metrics,
              "audit_metrics":audit_metrics,"candidates":[{"coefficient":c.coefficient,"metrics":c.metrics,"eligible":c.eligible} for c in search.candidates]}
    (output_dir/"calibration_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--checkpoint",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(); print(json.dumps(calibrate(args.checkpoint,args.output_dir,args.dry_run),indent=2))


if __name__=="__main__": main()
