"""Source-stratified stress checks and paired forecast comparisons."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from src.models.fcnn.model import FCNN
from src.models.gru.model import GRURegressor
from src.models.lstm.model import LSTMRegressor
from src.models.tcn.model import TCN
from src.models.transformer.model import TransformerRegressor


SOURCE_NAMES = {0: "unknown", 1: "raw_20min", 2: "five_minute_aggregate"}


def assert_shared_alignment(origins_by_model, target_times_by_model=None, masks_by_model=None):
    values = list(origins_by_model.values())
    if not values:
        raise ValueError("No model origins supplied")
    reference = np.asarray(values[0])
    for name, value in origins_by_model.items():
        if not np.array_equal(reference, np.asarray(value)):
            raise ValueError(f"Model origins alignment mismatch for {name}")
    for label, mapping in (("target times", target_times_by_model), ("target masks", masks_by_model)):
        if mapping:
            reference = np.asarray(next(iter(mapping.values())))
            for name, value in mapping.items():
                if not np.array_equal(reference, np.asarray(value)):
                    raise ValueError(f"Model {label} alignment mismatch for {name}")
    return True


def score_by_source(prediction, batch):
    pred = np.asarray(prediction, dtype=np.float64)
    if pred.shape != batch.y_knots.shape:
        raise ValueError("prediction and batch targets must have identical shapes")
    result = {}
    for code, name in SOURCE_NAMES.items():
        mask = batch.target_mask & (batch.source_labels == code)
        y, p = batch.y_knots[mask].astype(np.float64), pred[mask]
        if not len(y):
            result[name] = {"valid_count": 0, "status": "no valid targets"}
            continue
        error = p - y
        denom = np.square(y - y.mean()).sum()
        result[name] = {"valid_count": int(len(y)), "mae": float(np.abs(error).mean()),
                        "rmse": float(np.sqrt(np.square(error).mean())),
                        "r2": float(1 - np.square(error).sum() / denom) if denom else float("nan"),
                        "bias": float(error.mean()), "status": "insufficient_sample" if len(y) < 30 else "scored"}
    return result


def _legacy_model(model_name, checkpoint, root):
    state = checkpoint["model_state_dict"]
    if model_name == "fcnn":
        cfg = checkpoint.get("model_config", {})
        model = FCNN(dropout=cfg.get("dropout", 0.2), output_size=1,
                     hidden_dims=tuple(cfg.get("hidden_dims", (256, 128, 64))))
    elif model_name in ("gru", "lstm"):
        cfg = checkpoint.get("config", {}).get("model", {})
        dims = cfg.get("hidden_dimensions", [64, 32])
        cls = GRURegressor if model_name == "gru" else LSTMRegressor
        model = cls(hidden_size_1=int(dims[0]), hidden_size_2=int(dims[1]),
                    dropout=float(cfg.get("dropout", 0.2)), output_size=1)
    elif model_name == "tcn":
        cfg = yaml.safe_load((root / "src" / "models" / "tcn" / "config.yaml").read_text(encoding="utf-8"))["model"]
        model = TCN(input_channels=int(cfg["input_channels"]), channels=int(cfg["channels"]),
                    kernel_size=int(cfg["kernel_size"]), dilations=tuple(cfg["dilations"]),
                    dropout=float(cfg["dropout"]), output_size=1)
    elif model_name == "transformer":
        cfg = checkpoint.get("model_config", {})
        model = TransformerRegressor(input_dim=int(cfg.get("input_dim", 11)),
                    sequence_length=int(cfg.get("sequence_length", 72)), d_model=int(cfg.get("d_model", 64)),
                    nhead=int(cfg.get("nhead", 4)), num_layers=int(cfg.get("num_layers", 2)),
                    dim_feedforward=int(cfg.get("dim_feedforward", 128)), dropout=float(cfg.get("dropout", .1)),
                    pooling=cfg.get("pooling", "mean"), output_size=1)
    else:
        raise ValueError(f"Unknown model {model_name}")
    model.load_state_dict(state, strict=True)
    return model


def predict_recursive_baseline(model_name, checkpoint_path, batch, legacy_scaler, device="cuda", root=None):
    """Recursively roll the frozen one-step checkpoint with persistent weather covariates."""
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = _legacy_model(model_name, checkpoint, root).to(device).eval()
    means = np.asarray([legacy_scaler["input"][name]["mean"] for name in
                        ("sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti")], np.float32)
    scales = np.asarray([legacy_scaler["input"][name]["scale"] for name in
                         ("sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti")], np.float32)
    mean_y = float(legacy_scaler["target"]["mean_knots"])
    scale_y = float(legacy_scaler["target"]["scale_knots"])
    x_raw = np.asarray(batch.X, dtype=np.float32).copy()
    prediction = np.empty(batch.y_knots.shape, dtype=np.float32)
    calendar = np.empty((len(batch), batch.y_knots.shape[1], 4), dtype=np.float32)
    for i, row in enumerate(batch.target_times_utc):
        for lead, stamp in enumerate(row):
            dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            hour_fraction = (dt.hour + dt.minute / 60 + dt.second / 3600) / 24
            days = 366 if dt.year % 4 == 0 and (dt.year % 100 != 0 or dt.year % 400 == 0) else 365
            day_fraction = ((dt.timetuple().tm_yday - 1) + hour_fraction) / days
            calendar[i, lead] = (np.sin(2*np.pi*hour_fraction), np.cos(2*np.pi*hour_fraction),
                                 np.sin(2*np.pi*day_fraction), np.cos(2*np.pi*day_fraction))
    with torch.inference_mode():
        for lead in range(batch.y_knots.shape[1]):
            scaled = x_raw.copy()
            scaled[:, :, :7] = (scaled[:, :, :7] - means) / scales
            tx = torch.as_tensor(scaled, dtype=torch.float32, device=device)
            if model_name == "tcn":
                tx = tx.transpose(1, 2).contiguous()
            pred_scaled = model(tx).detach().cpu().numpy().reshape(-1)
            pred_knots = pred_scaled * scale_y + mean_y
            prediction[:, lead] = pred_knots
            next_row = x_raw[:, -1, :7].copy()
            next_row[:, 0] = pred_knots
            next_x = np.concatenate((next_row, calendar[:, lead]), axis=1)
            x_raw = np.concatenate((x_raw[:, 1:, :], next_x[:, None, :]), axis=1)
    return prediction
