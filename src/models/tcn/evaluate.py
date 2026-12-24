"""Evaluate the best TCN on train, validation, and test windows."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from .model import TCN
    from .train import load_config, load_dataset, select_device
except ImportError:  # Support running this file directly.
    from model import TCN
    from train import load_config, load_dataset, select_device

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
SPLITS = ("train", "validation", "test")


def load_timestamps(split: str, expected_count: int) -> list[str]:
    from build_windows import iter_window_chunks, load_split
    from pipeline_common import load_config

    split_data = load_split(ROOT / f"data/processed/{split}_20min.csv", load_config())
    epochs = np.concatenate([
        times for _, _, times, _ in iter_window_chunks(split_data, load_config())
    ])
    if len(epochs) != expected_count:
        raise ValueError(f"Timestamp count mismatch for {split}: {len(epochs)} != {expected_count}")
    from datetime import datetime
    return [datetime.fromtimestamp(int(value) * 60, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            for value in epochs]


def evaluate(device: torch.device, mode: str, output_root: Path | None = None) -> tuple[Path, Path]:
    config = load_config(Path(__file__).resolve().with_name("config.yaml"))
    mode_cfg = config["modes"][mode]
    feature_path = ROOT / "data/processed/feature_order.json"
    feature_order = json.loads(feature_path.read_text(encoding="utf-8"))["feature_order"]
    if not isinstance(feature_order, list) or len(feature_order) != 11:
        raise ValueError(f"Expected 11 ordered features in {feature_path}; got {feature_order!r}.")
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    scaler_path = ROOT / "data/processed/scaler_20min.json"
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    target = scaler.get("target", {})
    mean = float(target["mean_knots"])
    scale = float(target["scale_knots"])
    if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid target scaling parameters in {scaler_path}")

    output_root = output_root or ROOT / "output"
    checkpoint_path = output_root / "models/tcn_best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Best model not found: {checkpoint_path}; run train.py first")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = TCN().to(device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()

    metric_rows = []
    prediction_rows = []
    for split in SPLITS:
        dataset = load_dataset(ROOT / f"data/processed/{split}_windows_20min_tcn.npz", mode_cfg[f"max_{split}_samples"])
        loader = DataLoader(dataset, batch_size=256, shuffle=False)
        scaled_predictions = []
        scaled_truth = []
        with torch.no_grad():
            for xb, yb in loader:
                scaled_predictions.extend(model(xb.to(device)).cpu().numpy().reshape(-1).tolist())
                scaled_truth.extend(yb.numpy().reshape(-1).tolist())
        true_knots = np.asarray(scaled_truth, dtype=np.float64) * scale + mean
        pred_knots = np.asarray(scaled_predictions, dtype=np.float64) * scale + mean
        residual = true_knots - pred_knots
        mse = float(np.mean(np.square(residual)))
        mae = float(np.mean(np.abs(residual)))
        variance = float(np.sum(np.square(true_knots - np.mean(true_knots))))
        r2 = 1.0 - float(np.sum(np.square(residual))) / variance if variance > 0 else float("nan")
        metric_rows.append({
            "split": split,
            "mse": mse,
            "mae": mae,
            "rmse": math.sqrt(mse),
            "r2": r2,
            "unit": "knots",
            "samples": len(true_knots),
        })
        times = load_timestamps(split, len(true_knots))
        prediction_rows.extend(
            {"split": split, "time": time, "true": truth, "pred": pred}
            for time, truth, pred in zip(times, true_knots, pred_knots)
        )
        print(f"{split}: MSE={mse:.4f}, MAE={mae:.4f}, "
              f"RMSE={metric_rows[-1]['rmse']:.4f}, R2={metric_rows[-1]['r2']:.4f} knots")

    metrics_path = output_root / "metrics/tcn_metrics.csv"
    predictions_path = output_root / "predictions/tcn_predictions.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    with predictions_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "time", "true", "pred"])
        writer.writeheader()
        writer.writerows(prediction_rows)
    return metrics_path, predictions_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device such as cuda:0")
    parser.add_argument("--output-root", type=Path, default=ROOT / "output",
                        help="Directory containing models/ and receiving metrics/ and predictions/")
    args = parser.parse_args()
    device = select_device(args.device)
    print(f"Using device: {device}")
    metrics, predictions = evaluate(device, args.mode, args.output_root.resolve())
    print(f"Saved metrics to {metrics}\nSaved predictions to {predictions}")


if __name__ == "__main__":
    main()
