"""Evaluate the best FCNN checkpoint in original wind-speed knots."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from .model import FCNN
except ImportError:  # Support `python src/models/fcnn/evaluate.py`.
    from model import FCNN

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "output" / "models" / "fcnn_best.pt")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    return torch.device(requested)


def load_config(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} must contain valid JSON-compatible YAML.") from exc


def load_feature_order(path: Path) -> list[str]:
    feature_order = json.loads(path.read_text(encoding="utf-8"))["feature_order"]
    if not isinstance(feature_order, list) or len(feature_order) != 11:
        raise ValueError(f"Expected 11 ordered features in {path}; got {feature_order!r}.")
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    return feature_order


def load_split(split: str, processed_dir: Path, limit: int | None = None):
    flat_path = processed_dir / f"{split}_windows_20min_flat.npz"
    original_path = processed_dir / f"{split}_windows_20min.npz"
    with np.load(flat_path, allow_pickle=False) as data:
        x = np.asarray(data["X"], dtype=np.float32)
        y_scaled = np.asarray(data["y"], dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[1] != 792 or len(x) != len(y_scaled):
        raise ValueError(f"Unexpected array shapes in {flat_path}: X={x.shape}, y={y_scaled.shape}.")

    # The flat files intentionally contain only X/y; the paired original NPZ has target timestamps.
    with np.load(original_path, allow_pickle=False) as original:
        if "target_time_utc_epoch_minutes" not in original:
            raise ValueError(f"{original_path} does not contain target_time_utc_epoch_minutes.")
        target_minutes = np.asarray(original["target_time_utc_epoch_minutes"], dtype=np.int64)
    if len(target_minutes) != len(y_scaled):
        raise ValueError(f"Timestamp count in {original_path} does not match the flat target count.")
    timestamps = target_minutes.astype("datetime64[m]").astype("datetime64[s]")
    # NumPy datetime64 text is timezone-naive; append Z because source timestamps are UTC.
    time_strings = np.char.add(timestamps.astype("U"), "Z")
    if limit is not None:
        x, y_scaled, time_strings = x[:limit], y_scaled[:limit], time_strings[:limit]
    return x, y_scaled, time_strings


def predict(model, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    batches = []
    model.eval()
    with torch.no_grad():
        for (features,) in loader:
            batches.append(model(features.to(device)).cpu().numpy())
    return np.concatenate(batches).astype(np.float64)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    mode_cfg = config["modes"][args.mode]
    device = resolve_device(args.device)
    feature_order = load_feature_order(ROOT / "data" / "processed" / "feature_order.json")
    if int(config["model"]["input_dim"]) != len(feature_order) * 72:
        raise ValueError("FCNN input_dim must equal 72 times the feature_order length.")
    scaler_path = ROOT / "data" / "processed" / "scaler_20min.json"
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))["target"]
    mean_knots = float(scaler["mean_knots"])
    scale_knots = float(scaler["scale_knots"])
    model = FCNN(int(config["model"]["input_dim"]), float(config["model"]["dropout"])).to(device)
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was introduced.
        checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)

    metrics_dir = ROOT / "output" / "metrics"
    predictions_dir = ROOT / "output" / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    prediction_path = predictions_dir / "fcnn_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as pred_file:
        pred_writer = csv.DictWriter(pred_file, fieldnames=("time", "true", "pred"))
        pred_writer.writeheader()
        for split in ("train", "validation", "test"):
            limit = mode_cfg[f"max_{split}_samples"]
            x, y_scaled, times = load_split(split, ROOT / "data" / "processed", limit)
            pred_scaled = predict(model, x, device, int(config["training"]["batch_size"]))
            y_true = y_scaled * scale_knots + mean_knots
            y_pred = pred_scaled * scale_knots + mean_knots
            residual = y_true - y_pred
            mse = float(np.mean(np.square(residual)))
            mae = float(np.mean(np.abs(residual)))
            total_sum_squares = float(np.sum(np.square(y_true - np.mean(y_true))))
            r2 = 1.0 - float(np.sum(np.square(residual))) / total_sum_squares if total_sum_squares else 0.0
            metrics_rows.append({"split": split, "mse": mse,
                                 "mae": mae, "rmse": float(np.sqrt(mse)), "r2": r2})
            pred_writer.writerows({"time": str(time), "true": float(true), "pred": float(pred)}
                                  for time, true, pred in zip(times, y_true, y_pred))
            print(f"{split}: MSE={mse:.4f}, MAE={metrics_rows[-1]['mae']:.4f}, "
                  f"RMSE={metrics_rows[-1]['rmse']:.4f}, R2={metrics_rows[-1]['r2']:.4f}")

    metrics_path = metrics_dir / "fcnn_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=("split", "mse", "mae", "rmse", "r2"))
        writer.writeheader()
        writer.writerows(metrics_rows)
    print(f"Metrics saved to {metrics_path}")
    print(f"Predictions saved to {prediction_path}")


if __name__ == "__main__":
    main()
