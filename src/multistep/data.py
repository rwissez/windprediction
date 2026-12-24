"""Scaling and disk persistence for direct multi-step origin batches."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .windows import OriginBatch


def concatenate_batches(batches: list[OriginBatch]) -> OriginBatch:
    if not batches:
        raise ValueError("At least one origin batch is required")
    shape = (batches[0].X.shape[1:], batches[0].y_knots.shape[1:])
    if any((batch.X.shape[1:], batch.y_knots.shape[1:]) != shape for batch in batches):
        raise ValueError("Origin batches must share history, feature, and horizon dimensions")
    return OriginBatch(
        X=np.concatenate([batch.X for batch in batches]),
        y_knots=np.concatenate([batch.y_knots for batch in batches]),
        target_mask=np.concatenate([batch.target_mask for batch in batches]),
        origin_times_utc=np.concatenate([batch.origin_times_utc for batch in batches]),
        target_times_utc=np.concatenate([batch.target_times_utc for batch in batches]),
        source_labels=np.concatenate([batch.source_labels for batch in batches]),
        origin_indices=np.concatenate([batch.origin_indices for batch in batches]),
    )


def fit_scaler(train_origins: OriginBatch) -> dict:
    if not len(train_origins):
        raise ValueError("Cannot fit scaler on an empty training batch")
    x = np.asarray(train_origins.X, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Training inputs contain NaN or infinite values")
    means = x[:, :, :7].mean(axis=(0, 1))
    scales = x[:, :, :7].std(axis=(0, 1))
    scales[scales == 0] = 1.0
    valid_y = train_origins.y_knots[train_origins.target_mask]
    if not len(valid_y) or not np.isfinite(valid_y).all():
        raise ValueError("Training targets contain no finite valid labels")
    return {"schema_version": 1, "fit_role": "train_only", "feature_order": [
        "sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti",
        "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"],
        "input_mean": means.tolist(), "input_scale": scales.tolist(),
        "target_mean": float(valid_y.mean()), "target_scale": float(valid_y.std()) or 1.0,
        "target_unit": "knots", "target_valid_count": int(len(valid_y))}


def transform_inputs(batch: OriginBatch, scaler: dict) -> OriginBatch:
    x = np.asarray(batch.X, dtype=np.float32).copy()
    means = np.asarray(scaler["input_mean"], dtype=np.float32)
    scales = np.asarray(scaler["input_scale"], dtype=np.float32)
    if x.shape[-1] != 11 or means.shape != (7,) or scales.shape != (7,):
        raise ValueError("Expected 11 input features and seven weather scaling parameters")
    x[:, :, :7] = (x[:, :, :7] - means) / scales
    return replace(batch, X=x)


def transform_targets(y, mask, scaler) -> np.ndarray:
    values = np.asarray(y, dtype=np.float32)
    valid = np.asarray(mask, dtype=bool)
    if values.shape != valid.shape:
        raise ValueError("Target values and mask must have the same shape")
    transformed = np.zeros_like(values)
    transformed[valid] = (values[valid] - float(scaler["target_mean"])) / float(scaler["target_scale"])
    return transformed


def save_multistep_dataset(path: str | Path, batch: OriginBatch, scaler: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=batch.X, y_knots=batch.y_knots, target_mask=batch.target_mask,
                        origin_times_utc=batch.origin_times_utc, target_times_utc=batch.target_times_utc,
                        source_labels=batch.source_labels, origin_indices=batch.origin_indices,
                        scaler_json=np.asarray(json.dumps(scaler, ensure_ascii=False)))


def load_multistep_dataset(path: str | Path) -> tuple[OriginBatch, dict]:
    with np.load(path, allow_pickle=False) as archive:
        batch = OriginBatch(X=np.asarray(archive["X"], dtype=np.float32),
                            y_knots=np.asarray(archive["y_knots"], dtype=np.float32),
                            target_mask=np.asarray(archive["target_mask"], dtype=bool),
                            origin_times_utc=np.asarray(archive["origin_times_utc"]),
                            target_times_utc=np.asarray(archive["target_times_utc"]),
                            source_labels=np.asarray(archive["source_labels"]),
                            origin_indices=np.asarray(archive["origin_indices"], dtype=np.int64))
        scaler = json.loads(str(archive["scaler_json"].item()))
    return batch, scaler
