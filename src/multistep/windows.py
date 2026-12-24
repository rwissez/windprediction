"""Build leakage-safe historical-input / future-target origin batches."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class OriginBatch:
    X: np.ndarray
    y_knots: np.ndarray
    target_mask: np.ndarray
    origin_times_utc: np.ndarray
    target_times_utc: np.ndarray
    source_labels: np.ndarray
    origin_indices: np.ndarray

    def __len__(self) -> int:
        return len(self.X)


def _utc_iso(epoch_minutes: np.ndarray) -> np.ndarray:
    return np.asarray([
        datetime.fromtimestamp(int(value) * 60, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        for value in np.asarray(epoch_minutes).reshape(-1)
    ], dtype="U32")


def _encode_sources(values: np.ndarray) -> np.ndarray:
    """Encode known provenance names compactly: 0 unknown, 1 raw, 2 aggregate."""
    values = np.asarray(values)
    if values.dtype.kind in "iu":
        return values.astype(np.uint8, copy=False)
    result = np.zeros(values.shape, dtype=np.uint8)
    result[values == "raw_20min"] = 1
    result[values == "five_minute_aggregate"] = 2
    return result


def build_origins(data: dict, history_steps: int = 72, horizon_steps: int = 72,
                  cadence_minutes: int = 20, origin_indices=None,
                  max_missing_fraction: float = 0.20) -> OriginBatch:
    """Build samples at row index i: X=[i-history,i), y=[i,i+horizon).

    Candidate eligibility depends only on the complete timestamp grid and historical
    input quality. Future missing targets are represented in ``target_mask``.
    """
    raw = np.asarray(data["raw"], dtype=np.float32)
    weather = np.asarray(data["weather"], dtype=np.float32)
    time_features = np.asarray(data["time_features"], dtype=np.float32)
    epoch = np.asarray(data["epoch_minutes"], dtype=np.int64)
    n = len(raw)
    if raw.ndim != 2 or raw.shape[1] != 6:
        raise ValueError("raw must have shape (N, 6) in sknt, drct, tmpf, dwpf, relh, alti order")
    if weather.shape != (n, 7) or time_features.shape != (n, 4) or epoch.shape != (n,):
        raise ValueError("weather, time_features, and epoch_minutes have incompatible shapes")
    if history_steps <= 0 or horizon_steps <= 0 or cadence_minutes <= 0:
        raise ValueError("history, horizon, and cadence must be positive")

    if origin_indices is None:
        candidates = np.arange(history_steps, n - horizon_steps + 1, dtype=np.int64)
    else:
        candidates = np.asarray(list(origin_indices), dtype=np.int64)
    xs, ys, masks, origins, targets, sources = [], [], [], [], [], []
    source_rows = _encode_sources(np.asarray(data.get("source_labels", np.zeros(n, dtype=np.uint8))))
    if source_rows.shape != (n,):
        raise ValueError("source_labels must contain one label per input row")

    candidates = candidates[(candidates >= history_steps) & (candidates + horizon_steps <= n)]
    if len(candidates):
        starts = candidates - history_steps
        raw_view = np.lib.stride_tricks.sliding_window_view(raw, history_steps, axis=0).transpose(0, 2, 1)
        weather_view = np.lib.stride_tricks.sliding_window_view(weather, history_steps, axis=0).transpose(0, 2, 1)
        time_view = np.lib.stride_tricks.sliding_window_view(time_features, history_steps, axis=0).transpose(0, 2, 1)
        raw_missing = ~np.isfinite(raw_view[starts])
        weather_missing = ~np.isfinite(weather_view[starts])
        valid = raw_missing.mean(axis=(1, 2)) <= max_missing_fraction
        valid &= ~weather_missing[:, 0, :].any(axis=1) & ~weather_missing[:, -1, :].any(axis=1)
        if history_steps >= 3:
            long_gap = weather_missing[:, :-2, :] & weather_missing[:, 1:-1, :] & weather_missing[:, 2:, :]
            valid &= ~long_gap.any(axis=(1, 2))
        valid &= np.isfinite(time_view[starts]).all(axis=(1, 2))
        bad_prefix = np.concatenate(([0], np.cumsum(np.diff(epoch) != cadence_minutes, dtype=np.int32)))
        valid &= (bad_prefix[candidates + horizon_steps - 1] - bad_prefix[starts]) == 0
        target_view = np.lib.stride_tricks.sliding_window_view(raw[:, 0], horizon_steps)
        valid &= np.isfinite(target_view[candidates]).any(axis=1)
        accepted_indices = candidates[valid]
    else:
        accepted_indices = candidates

    for i in accepted_indices:
        lo = i - history_steps
        raw_window = raw[lo:i]
        weather_window = weather[lo:i]

        filled = weather_window.copy()
        for feature in range(filled.shape[1]):
            absent = np.flatnonzero(~np.isfinite(filled[:, feature]))
            if len(absent):
                valid = np.flatnonzero(np.isfinite(filled[:, feature]))
                if not len(valid):
                    break
                filled[absent, feature] = np.interp(absent, valid, filled[valid, feature])
        if not np.isfinite(filled).all():
            raise RuntimeError("Input filter accepted a window that cannot be imputed")

        future = raw[i:i + horizon_steps, 0]
        target_mask = np.isfinite(future)
        if not target_mask.any():
            raise RuntimeError("Target pre-filter accepted an empty target window")
        x = np.concatenate((filled, time_features[lo:i]), axis=1).astype(np.float32)
        y = np.where(target_mask, future, 0.0).astype(np.float32)
        xs.append(x)
        ys.append(y)
        masks.append(target_mask)
        origins.append(epoch[i])
        targets.append(epoch[i:i + horizon_steps])
        sources.append(source_rows[i:i + horizon_steps])

    features = 11
    return OriginBatch(
        X=np.stack(xs) if xs else np.empty((0, history_steps, features), np.float32),
        y_knots=np.stack(ys) if ys else np.empty((0, horizon_steps), np.float32),
        target_mask=np.stack(masks) if masks else np.empty((0, horizon_steps), bool),
        origin_times_utc=_utc_iso(np.asarray(origins, dtype=np.int64)),
        target_times_utc=np.stack([_utc_iso(row) for row in targets]) if targets else np.empty((0, horizon_steps), "U32"),
        source_labels=np.stack(sources) if sources else np.empty((0, horizon_steps), source_rows.dtype),
        origin_indices=accepted_indices,
    )


def write_origin_manifest(batches: dict[str, OriginBatch], path: str | Path) -> dict:
    """Write counts, coverage, date distributions, and exact-origin hashes."""
    result = {"schema_version": 1, "sets": {}}
    for name, batch in batches.items():
        years, months = {}, {}
        for stamp in batch.origin_times_utc.tolist():
            year, month = stamp[:4], stamp[:7]
            years[year] = years.get(year, 0) + 1
            months[month] = months.get(month, 0) + 1
        coverage = batch.target_mask.sum(axis=0).astype(int).tolist()
        origin_blob = "\n".join(batch.origin_times_utc.tolist()).encode("utf-8")
        result["sets"][name] = {
            "origin_count": len(batch), "years": years, "months": months,
            "first_origin_utc": batch.origin_times_utc[0] if len(batch) else None,
            "last_origin_utc": batch.origin_times_utc[-1] if len(batch) else None,
            "valid_labels_by_lead": coverage,
            "origins_sha256": hashlib.sha256(origin_blob).hexdigest(),
            "origins_utc": batch.origin_times_utc.tolist(),
        }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
