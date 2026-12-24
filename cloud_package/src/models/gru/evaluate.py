"""Evaluate the trained GRU against all prepared splits in knots."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from .model import GRURegressor
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.models.gru.model import GRURegressor
from src.models.gru.train import choose_device, load_config, load_windows

ROOT = Path(__file__).resolve().parents[3]


def read_target_scaler(path: Path) -> tuple[float, float]:
    with path.open("r", encoding="utf-8-sig") as file:
        target = json.load(file).get("target", {})
    mean, scale = target.get("mean_knots"), target.get("scale_knots")
    if mean is None or scale is None:
        raise ValueError(f"Target mean_knots/scale_knots missing from {path}")
    mean, scale = float(mean), float(scale)
    if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid target scaler values in {path}")
    return mean, scale


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    mse = float(np.mean(np.square(errors)))
    denominator = float(np.sum(np.square(actual - actual.mean())))
    r2 = float(1.0 - np.sum(np.square(errors)) / denominator) if denominator > 0 else float("nan")
    return {"mse_knots_squared": mse, "mae_knots": float(np.mean(np.abs(errors))),
            "rmse_knots": float(np.sqrt(mse)), "r2": r2}


def load_target_times(path: Path, count: int) -> list[str]:
    with np.load(path, allow_pickle=False) as archive:
        if "target_time_utc_epoch_minutes" not in archive:
            return [""] * count
        minutes = np.asarray(archive["target_time_utc_epoch_minutes"], dtype=np.int64).reshape(-1)
    if len(minutes) != count:
        raise ValueError(f"{path}: target time count does not match sample count.")
    return [datetime.fromtimestamp(int(value) * 60, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            for value in minutes]


def predict(model: GRURegressor, x: torch.Tensor, device: torch.device,
            batch_size: int) -> np.ndarray:
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=False, num_workers=0)
    result = []
    with torch.inference_mode():
        for (batch_x,) in loader:
            result.append(model(batch_x.to(device, non_blocking=True)).cpu().numpy().reshape(-1))
    return np.concatenate(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--model-path", type=Path, default=None)
    args = parser.parse_args()
    config = load_config()
    device = choose_device(args.device)
    processed = ROOT / config["data"]["processed_dir"]
    feature_order = json.loads((processed / config["data"]["feature_order_file"]).read_text(encoding="utf-8"))["feature_order"]
    if not isinstance(feature_order, list) or len(feature_order) != int(config["model"]["input_size"]):
        raise ValueError("feature_order length does not match model.input_size.")
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    model_cfg = config["model"]
    model = GRURegressor(input_size=int(model_cfg["input_size"]),
                         hidden_size_1=int(model_cfg["hidden_dimensions"][0]),
                         hidden_size_2=int(model_cfg["hidden_dimensions"][1]),
                         dropout=float(model_cfg["dropout"]),
                         output_size=int(model_cfg["output_size"])).to(device)
    output_root = ROOT / config["output"]["root"]
    model_path = args.model_path or output_root / config["output"]["best_model"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}. Run train.py first.")
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    mean, scale = read_target_scaler(processed / config["data"]["scaler_file"])
    metrics_path = output_root / config["output"]["metrics"]
    predictions_path = output_root / config["output"]["predictions"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    metric_fields = ["model", "split", "mode", "samples", "target_unit", "mse", "mae", "rmse", "r2"]
    metric_rows = []
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "time", "true", "pred"])
        writer.writeheader()
        for split in ("train", "validation", "test"):
            split_path = processed / config["data"][f"{split}_file"]
            split_x, split_y = load_windows(split_path)
            total_count = len(split_y)
            if args.mode == "quick":
                limit = int(config["modes"]["quick"][f"max_{split}_samples"])
                split_x, split_y = split_x[:limit], split_y[:limit]
            pred_scaled = predict(model, split_x, device, int(config["training"]["batch_size"]))
            actual = split_y.numpy() * scale + mean
            predicted = pred_scaled * scale + mean
            scores = regression_metrics(actual, predicted)
            metric_rows.append({"model": config["model"]["name"], "split": split,
                                "mode": args.mode, "samples": len(actual), "target_unit": "knots",
                                "mse": scores["mse_knots_squared"], "mae": scores["mae_knots"],
                                "rmse": scores["rmse_knots"], "r2": scores["r2"]})
            times = load_target_times(split_path, total_count)[:len(actual)]
            for timestamp, true, pred in zip(times, actual, predicted, strict=True):
                writer.writerow({"split": split, "time": timestamp, "true": f"{true:.8g}",
                                 "pred": f"{pred:.8g}"})
            print(f"{split.capitalize()} ({len(actual)} samples, knots): MSE={scores['mse_knots_squared']:.6f}, "
                  f"MAE={scores['mae_knots']:.6f}, RMSE={scores['rmse_knots']:.6f}, R2={scores['r2']:.6f}")
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerows(metric_rows)
    print(f"Metrics: {metrics_path}\nPredictions: {predictions_path}")


if __name__ == "__main__":
    main()

