from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.calibrate_uncertainty_model import _load
from src.uncertainty.dataset import WindDailyDataset,collate_wind_batches,load_daily_index
from src.uncertainty.evaluate_daily import evaluate_daily,save_basic_figures
from src.uncertainty.mc import mc_predict


def evaluate_checkpoint(checkpoint:Path,output_dir:Path,dry_run:bool=False):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _,schema,config,model=_load(checkpoint,device); data_dir=Path(config["data"]["input_dir"])
    dataset=WindDailyDataset(data_dir,schema,load_daily_index(data_dir,{config["split"]["test"]}))
    if dry_run: return {"test_samples":len(dataset),"mc_passes":int(config["inference"]["mc_passes"])}
    if output_dir.exists(): raise FileExistsError(f"refusing existing evaluation directory: {output_dir}")
    loader=DataLoader(dataset,batch_size=1,shuffle=False,collate_fn=collate_wind_batches,num_workers=0)
    def predictor(batch):
        return mc_predict(model,batch.to(device),int(config["inference"]["mc_passes"]))
    result=evaluate_daily(loader,predictor,schema); output_dir.mkdir(parents=True)
    result.forecasts.to_csv(output_dir/"wind_forecast.csv",index=False); result.repairs.to_csv(output_dir/"repair_predictions.csv",index=False); result.metrics.to_csv(output_dir/"daily_metrics.csv",index=False)
    save_basic_figures(result,output_dir/"figures")
    manifest={"test_samples":len(dataset),"forecast_rows":len(result.forecasts),"repair_rows":len(result.repairs),"mc_passes":int(config["inference"]["mc_passes"])}
    (output_dir/"evaluation_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8"); return manifest


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--checkpoint",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(); print(json.dumps(evaluate_checkpoint(args.checkpoint,args.output_dir,args.dry_run),indent=2))


if __name__=="__main__": main()
