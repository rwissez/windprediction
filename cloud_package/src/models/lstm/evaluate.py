"""Evaluate the trained LSTM against the held-out test windows in knots."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from .model import LSTMRegressor
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.models.lstm.model import LSTMRegressor

from src.models.lstm.train import choose_device, load_config, load_windows as load_training_windows


ROOT = Path(__file__).resolve().parents[3]


def load_windows(path: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    x, y = load_training_windows(path)
    with np.load(path, allow_pickle=False) as archive:
        if "target_time_utc_epoch_minutes" in archive:
            minutes = np.asarray(archive["target_time_utc_epoch_minutes"], dtype=np.int64).reshape(-1)
            times = [datetime.fromtimestamp(int(value) * 60, tz=timezone.utc).isoformat().replace("+00:00", "Z")
                     for value in minutes]
        else:
            times = [""] * len(y)
    if len(times) != len(y):
        raise ValueError(f"{path}: target time count does not match sample count.")
    return x, y, times


def read_target_scaler(path: Path) -> tuple[float, float]:
    with path.open("r", encoding="utf-8") as file:
        scaler = json.load(file)
    target = scaler.get("target", {})
    mean = target.get("mean_knots")
    scale = target.get("scale_knots")
    if mean is None or scale is None:
        raise ValueError(f"Target mean_knots/scale_knots missing from {path}")
    mean, scale = float(mean), float(scale)
    if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid target scaler values in {path}")
    return mean, scale


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(np.square(errors)))
    rmse = float(np.sqrt(mse))
    denominator = float(np.sum(np.square(actual - actual.mean())))
    r2 = float(1.0 - np.sum(np.square(errors)) / denominator) if denominator > 0 else float("nan")
    return {"mae_knots": mae, "mse_knots_squared": mse, "rmse_knots": rmse, "r2": r2}


def predict_split(model: LSTMRegressor, x: torch.Tensor, y: torch.Tensor,
                  device: torch.device, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False, num_workers=0)
    predictions_scaled: list[np.ndarray] = []
    actual_scaled: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            prediction = model(batch_x.to(device)).detach().cpu().numpy().reshape(-1)
            predictions_scaled.append(prediction)
            actual_scaled.append(batch_y.numpy().reshape(-1))
    return np.concatenate(actual_scaled), np.concatenate(predictions_scaled)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="full",
                        help="quick evaluates a small subset; full evaluates every sample")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="checkpoint path (default: output/models/lstm_best.pt)")
    args = parser.parse_args()

    config: dict[str, Any] = load_config()
    device = choose_device(args.device)
    processed = ROOT / config["data"]["processed_dir"]
    feature_order = json.loads((processed / config["data"]["feature_order_file"]).read_text(encoding="utf-8"))["feature_order"]
    if not isinstance(feature_order, list) or len(feature_order) != int(config["model"]["input_size"]):
        raise ValueError("feature_order length does not match model.input_size.")
    print(f"Feature order ({len(feature_order)}): {feature_order}")

    model_cfg = config["model"]
    model = LSTMRegressor(
        input_size=int(model_cfg["input_size"]),
        hidden_size_1=int(model_cfg["hidden_dimensions"][0]),
        hidden_size_2=int(model_cfg["hidden_dimensions"][1]),
        dropout=float(model_cfg["dropout"]),
        output_size=int(model_cfg["output_size"]),
    ).to(device)
    model_path = args.model_path or (ROOT / config["output"]["root"] / config["output"]["best_model"])
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}. Run train.py first.")
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:  # Older PyTorch versions do not accept weights_only.
        checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    scaler_path = processed / config["data"]["scaler_file"]
    target_mean, target_scale = read_target_scaler(scaler_path)
    output_root = ROOT / config["output"]["root"]
    metrics_path = output_root / config["output"]["metrics"]
    predictions_path = output_root / config["output"]["predictions"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    metric_fields = ["model", "split", "mode", "samples", "target_unit",
                     "mse", "mae", "rmse", "r2"]
    prediction_fields = ["split", "time", "true", "pred"]
    metric_rows = []
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=prediction_fields)
        writer.writeheader()
        for split in ("train", "validation", "test"):
            split_path = processed / config["data"][f"{split}_file"]
            split_x, split_y, times = load_windows(split_path)
            if args.mode == "quick":
                limit = int(config["modes"]["quick"][f"max_{split}_samples"])
                split_x, split_y = split_x[:limit], split_y[:limit]
            actual_scaled, prediction_scaled = predict_split(
                model, split_x, split_y, device, int(config["training"]["batch_size"])
            )
            actual_knots = actual_scaled * target_scale + target_mean
            predicted_knots = prediction_scaled * target_scale + target_mean
            split_metrics = regression_metrics(actual_knots, predicted_knots)
            metric_rows.append({
                "model": config["model"]["name"], "split": split, "mode": args.mode,
                "samples": len(actual_knots), "target_unit": "knots",
                "mse": split_metrics["mse_knots_squared"], "mae": split_metrics["mae_knots"],
                "rmse": split_metrics["rmse_knots"], "r2": split_metrics["r2"],
            })
            times = times[:len(actual_knots)]
            for timestamp, actual, predicted in zip(times, actual_knots, predicted_knots, strict=True):
                writer.writerow({"split": split, "time": timestamp, "true": f"{actual:.8g}",
                                 "pred": f"{predicted:.8g}"})
            print(f"{split.capitalize()} metrics in knots ({len(actual_knots)} samples): "
                  f"MSE={split_metrics['mse_knots_squared']:.6f}, "
                  f"MAE={split_metrics['mae_knots']:.6f}, RMSE={split_metrics['rmse_knots']:.6f}, "
                  f"R²={split_metrics['r2']:.6f}")

    with metrics_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerows(metric_rows)

    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")


if __name__ == "__main__":
    main()
