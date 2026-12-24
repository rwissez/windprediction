"""Evaluate the trained Transformer in original wind-speed knots."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

try:
    from .model import TransformerRegressor
    from .train import ROOT, load_config, resolve, select_device
except ImportError:  # Support direct execution from the project root.
    from model import TransformerRegressor
    from train import ROOT, load_config, resolve, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "full", "evaluate", "eval", "test"], default="full")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    args = parser.parse_args()
    config = load_config()
    mode_cfg = config["modes"]["quick" if args.mode == "quick" else "full"]
    device = select_device(args.device)

    scaler = json.loads(resolve(config["data"]["scaler"]).read_text(encoding="utf-8"))["target"]
    mean_knots = float(scaler["mean_knots"])
    scale_knots = float(scaler["scale_knots"])
    feature_order = json.loads(resolve(config["data"]["feature_order"]).read_text(encoding="utf-8"))["feature_order"]
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    test_path = resolve(config["data"]["test"])
    with np.load(test_path, allow_pickle=False) as data:
        x = np.asarray(data["X"], dtype=np.float32)
        y_scaled = np.asarray(data["y"], dtype=np.float32).reshape(-1)
        y_true = np.asarray(data["y_knots"], dtype=np.float64).reshape(-1) if "y_knots" in data.files else y_scaled.astype(np.float64) * scale_knots + mean_knots
        timestamps = np.asarray(data["target_time_utc_epoch_minutes"], dtype=np.int64) if "target_time_utc_epoch_minutes" in data.files else np.full(len(y_true), -1, dtype=np.int64)
        names = data["feature_names"].astype(str).tolist() if "feature_names" in data.files else feature_order
    if mode_cfg["max_test_samples"] is not None:
        count = int(mode_cfg["max_test_samples"])
        x, y_scaled, y_true, timestamps = x[:count], y_scaled[:count], y_true[:count], timestamps[:count]
    if names != feature_order:
        raise ValueError(f"Feature order mismatch: {names}")
    if x.shape != (len(y_true), 72, len(feature_order)) or len(y_scaled) != len(y_true):
        raise ValueError(f"Unexpected test array shapes: X={x.shape}, y={y_scaled.shape}, y_knots={y_true.shape}")
    if not np.isfinite(x).all() or not np.isfinite(y_true).all():
        raise ValueError("Test data contains non-finite values")

    checkpoint_path = resolve(config["outputs"]["checkpoint"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run train.py first.")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # Older PyTorch versions
        checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("feature_order", feature_order) != feature_order:
        raise ValueError("Checkpoint feature order differs from current data feature order")
    model = TransformerRegressor(**checkpoint.get("model_config", config["model"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    batch_size = int(config["training"]["batch_size"])
    pred_scaled_chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start:start + batch_size]).to(device)
            pred_scaled_chunks.append(model(xb).cpu().numpy())
    y_pred = np.concatenate(pred_scaled_chunks).astype(np.float64) * scale_knots + mean_knots

    error = y_pred - y_true
    mae = float(np.mean(np.abs(error)))
    mse = float(np.mean(error ** 2))
    rmse = math.sqrt(mse)
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    metrics_path = resolve(config["outputs"]["metrics"])
    predictions_path = resolve(config["outputs"]["predictions"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "samples", "mae_knots", "mse_knots_squared", "rmse_knots", "r2", "best_epoch"])
        writer.writeheader()
        writer.writerow({"split": "test", "samples": len(y_true), "mae_knots": mae, "mse_knots_squared": mse, "rmse_knots": rmse, "r2": r2, "best_epoch": checkpoint.get("best_epoch", "")})
    with predictions_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["target_time_utc_epoch_minutes", "actual_sknt_knots", "predicted_sknt_knots", "error_knots"])
        writer.writerows(zip(timestamps.tolist(), y_true.tolist(), y_pred.tolist(), error.tolist()))
    print(f"Test samples: {len(y_true)}")
    print(f"MAE: {mae:.4f} knots | RMSE: {rmse:.4f} knots | R2: {r2:.4f}")
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")


if __name__ == "__main__":
    main()
