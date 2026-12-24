"""Predict one UTC day from a possibly incomplete previous-day observation file.

The input is an original observation CSV with at least ``station``, ``valid``
and ``sknt``. Exact observations are retained, gaps bounded by observations no
more than 60 minutes apart may be interpolated, and longer or trailing gaps
remain masked for the trained Wind-U6 repair module. No future label is needed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from src.build_uncertainty_training_data import (
    TIME_COLUMN,
    _calendar_fields,
    _fit_numeric,
    _grid,
    _iso,
)
from src.calibrate_uncertainty_model import _load
from src.prepare_uncertainty_data import MISSING, NONNEGATIVE, TRACE_FIELDS
from src.uncertainty.dataset import WindDailyDataset
from src.uncertainty.export import forecast_frame, repair_frame
from src.uncertainty.mc import mc_predict
from src.uncertainty.schema import FeatureSchema


@dataclass(frozen=True)
class InferencePreparation:
    daily: pd.DataFrame
    history: pd.DataFrame
    targets: pd.DataFrame
    coverage: pd.DataFrame
    manifest: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _issue_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    if timestamp != timestamp.normalize():
        raise ValueError("issue time must be 00:00:00 UTC for the daily Wind-U6 model")
    return timestamp


def _select_station(frame: pd.DataFrame, station: str | None) -> tuple[pd.DataFrame, str]:
    if "station" not in frame:
        raise ValueError("input must contain station")
    names = sorted({str(value).strip() for value in frame["station"].dropna() if str(value).strip()})
    if station is None:
        if len(names) != 1:
            raise ValueError(f"input has {len(names)} stations; pass --station from {names}")
        station = names[0]
    selected = frame.loc[frame["station"].astype(str).str.strip().eq(str(station).strip())].copy()
    if selected.empty:
        raise ValueError(f"station {station!r} was not found; available stations: {names}")
    return selected, str(station).strip()


def _screen_recent(frame: pd.DataFrame, schema: FeatureSchema) -> tuple[pd.DataFrame, dict[str, int]]:
    if "valid" not in frame:
        raise ValueError("input must contain valid")
    frame = frame.copy()
    frame[TIME_COLUMN] = pd.to_datetime(frame["valid"], errors="coerce", utc=True)
    invalid_time = int(frame[TIME_COLUMN].isna().sum())
    frame = frame.loc[frame[TIME_COLUMN].notna()].copy()
    frame = frame.drop_duplicates(keep="first")
    conflicting = frame.duplicated(TIME_COLUMN, keep=False)
    conflicting_timestamps = int(frame.loc[conflicting, TIME_COLUMN].nunique())
    frame = frame.loc[~conflicting].sort_values(TIME_COLUMN).reset_index(drop=True)

    invalid_values = 0
    for field in schema.numeric_fields:
        values = frame[field] if field in frame else pd.Series(np.nan, index=frame.index)
        text = values.astype("string").str.strip()
        missing = text.str.upper().isin(MISSING) | text.isna()
        trace = text.str.upper().eq("T") if field in TRACE_FIELDS else pd.Series(False, index=frame.index)
        numeric = pd.to_numeric(text, errors="coerce")
        invalid = numeric.notna() & ~np.isfinite(numeric)
        invalid |= numeric.isna() & ~missing & ~trace
        if field in NONNEGATIVE:
            invalid |= numeric.lt(0).fillna(False)
        if field in {"alti", "mslp"}:
            invalid |= numeric.le(0).fillna(False)
        if field in {"tmpf", "dwpf", "feel"}:
            invalid |= numeric.lt(-459.67).fillna(False)
        if field == "relh":
            invalid |= (numeric.lt(0) | numeric.gt(100)).fillna(False)
        if field in {"drct", "peak_wind_drct"}:
            invalid |= (numeric.lt(0) | numeric.gt(360)).fillna(False)
        frame[field] = numeric.mask(invalid | trace)
        frame[f"qc__invalid__{field}"] = invalid
        frame[f"qc__observed__{field}"] = frame[field].notna()
        invalid_values += int(invalid.sum())

    for field in [*schema.categorical_fields, "metar"]:
        if field not in frame:
            frame[field] = np.nan
        else:
            text = frame[field].astype("string").str.strip()
            frame[field] = frame[field].mask(text.str.upper().isin(MISSING) | text.eq("") | text.isna())
    return frame, {
        "invalid_time_rows": invalid_time,
        "conflicting_timestamps_removed": conflicting_timestamps,
        "invalid_numeric_values_masked": invalid_values,
    }


def build_inference_frames(
    raw: pd.DataFrame,
    schema: FeatureSchema,
    issue_time: str | pd.Timestamp,
    *,
    station: str | None = None,
    max_gap_minutes: float = 60.0,
) -> InferencePreparation:
    if not 0 < max_gap_minutes <= 60:
        raise ValueError("max_gap_minutes must be greater than 0 and no more than 60")
    if not {"station", "valid", "sknt"}.issubset(raw.columns):
        raise ValueError("input must contain station, valid and sknt")
    issue = _issue_timestamp(issue_time)
    selected, station_name = _select_station(raw, station)
    screened, audit = _screen_recent(selected, schema)
    history_day = issue - pd.Timedelta(days=1)
    history_raw = screened.loc[
        screened[TIME_COLUMN].ge(history_day) & screened[TIME_COLUMN].le(issue)
    ].copy()
    if history_raw.empty:
        raise ValueError(f"no observations for {station_name} between {history_day} and {issue}")

    sample_id = f"{station_name}_{issue.strftime('%Y%m%dT%H%M%SZ')}_inference"
    history_rows: list[dict[str, Any]] = []
    for index, timestamp in enumerate(_grid(history_day), start=1):
        exact_rows = history_raw.loc[history_raw[TIME_COLUMN].eq(timestamp)]
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "station": station_name,
            "issue_time_utc": _iso(issue),
            "history_time_utc": _iso(timestamp),
            "history_index": index,
            "partition": "inference",
            "development_role": "inference",
            **_calendar_fields(timestamp),
        }
        for field in schema.numeric_fields:
            fitted = _fit_numeric(history_raw, field, timestamp, max_gap_minutes)
            exact = exact_rows.iloc[0] if not exact_rows.empty else None
            row[field] = fitted.value
            row[f"{field}__source"] = fitted.source
            row[f"{field}__fit_span_minutes"] = fitted.span_minutes
            row[f"qc__invalid__{field}"] = bool(exact.get(f"qc__invalid__{field}", False)) if exact is not None else False
            row[f"qc__observed__{field}"] = bool(
                exact is not None
                and fitted.source == "observed"
                and exact.get(f"qc__observed__{field}", True)
            )
            row[f"qc__age_minutes__{field}"] = 0.0 if fitted.source == "observed" else fitted.span_minutes
        for field in [*schema.categorical_fields, "metar"]:
            value = exact_rows.iloc[0][field] if not exact_rows.empty and field in exact_rows else np.nan
            row[field] = value if pd.notna(value) and str(value).strip() else np.nan
            if field in schema.categorical_fields:
                row[f"{field}__source"] = "observed" if pd.notna(row[field]) else "missing"
        history_rows.append(row)
    history = pd.DataFrame(history_rows)

    coverage_rows = []
    for field in schema.numeric_fields:
        source = history[f"{field}__source"].astype(str)
        observed = int(source.eq("observed").sum())
        fitted = int(source.isin({"linear", "circular"}).sum())
        available = observed + fitted
        available_times = history.loc[source.ne("missing"), "history_time_utc"]
        coverage_rows.append(
            {
                "field": field,
                "observed_points": observed,
                "fitted_points": fitted,
                "available_points": available,
                "missing_points": 72 - available,
                "coverage_fraction": available / 72.0,
                "last_available_time_utc": available_times.iloc[-1] if not available_times.empty else "",
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    any_numeric = history[[f"{field}__source" for field in schema.numeric_fields]].ne("missing").any(axis=1)
    if not bool(any_numeric.any()):
        raise ValueError("all 72 history positions and numeric fields are missing")
    point_fraction = float(any_numeric.mean())
    wind_row = coverage.loc[coverage.field.eq("sknt")]
    wind_fraction = float(wind_row.coverage_fraction.iloc[0]) if not wind_row.empty else 0.0
    last_point = int(np.flatnonzero(any_numeric.to_numpy())[-1]) + 1
    trailing_missing = 72 - last_point
    low_coverage = point_fraction < 0.75 or wind_fraction < 0.75 or trailing_missing > 18

    target_rows = []
    for lead, timestamp in enumerate(_grid(issue), start=1):
        target_rows.append(
            {
                "sample_id": sample_id,
                "station": station_name,
                "issue_time_utc": _iso(issue),
                "target_time_utc": _iso(timestamp),
                "lead": lead,
                "partition": "inference",
                "development_role": "inference",
                **_calendar_fields(timestamp),
                "wind_speed_knots": np.nan,
                "target_source": "unknown_future",
                "target_fit_span_minutes": np.nan,
                "target_weight": 0.0,
            }
        )
    targets = pd.DataFrame(target_rows)
    daily = pd.DataFrame(
        [
            {
                "sample_id": sample_id,
                "station": station_name,
                "issue_time_utc": _iso(issue),
                "history_date": history_day.strftime("%Y-%m-%d"),
                "target_date": issue.strftime("%Y-%m-%d"),
                "partition": "inference",
                "development_role": "inference",
                "eligible": True,
                "exclusion_reason": "",
            }
        ]
    )
    manifest = {
        "sample_id": sample_id,
        "station": station_name,
        "issue_time_utc": _iso(issue),
        "history_start_utc": history.iloc[0].history_time_utc,
        "history_end_utc": history.iloc[-1].history_time_utc,
        "target_start_utc": targets.iloc[0].target_time_utc,
        "target_end_utc": targets.iloc[-1].target_time_utc,
        "history_grid_points": 72,
        "history_available_point_fraction": point_fraction,
        "history_wind_available_fraction": wind_fraction,
        "trailing_missing_grid_points": trailing_missing,
        "low_coverage_warning": bool(low_coverage),
        "interpolation_limit_minutes": float(max_gap_minutes),
        "long_gap_policy": "masked_for_model_repair_no_long_extrapolation",
        **audit,
    }
    return InferencePreparation(daily, history, targets, coverage, manifest)


def _batch_from_preparation(prepared: InferencePreparation, schema: FeatureSchema):
    with TemporaryDirectory(prefix="wind_u6_inference_") as directory:
        root = Path(directory)
        prepared.daily.to_csv(root / "daily_samples.csv", index=False)
        prepared.history.to_csv(root / "history_inputs.csv", index=False)
        prepared.targets.to_csv(root / "future_targets.csv", index=False)
        return WindDailyDataset(root, schema, prepared.daily)[0]


def predict_day(
    checkpoint_path: Path,
    input_path: Path,
    output_dir: Path,
    *,
    issue_time: str = "2026-10-10T00:00:00Z",
    station: str | None = None,
    max_gap_minutes: float = 60.0,
    mc_passes: int | None = None,
    device_name: str = "auto",
) -> dict[str, Any]:
    checkpoint_path, input_path, output_dir = Path(checkpoint_path), Path(input_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing existing output directory: {output_dir}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be auto, cpu or cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device("cuda" if (device_name == "cuda" or device_name == "auto" and torch.cuda.is_available()) else "cpu")
    checkpoint, schema, config, model = _load(checkpoint_path, device)
    raw = pd.read_csv(input_path, dtype=str, keep_default_na=False, low_memory=False)
    prepared = build_inference_frames(
        raw, schema, issue_time, station=station, max_gap_minutes=max_gap_minutes
    )
    batch = _batch_from_preparation(prepared, schema).to(device)
    passes = int(mc_passes if mc_passes is not None else config.get("inference", {}).get("mc_passes", 20))
    if passes < 2:
        raise ValueError("mc_passes must be at least 2")
    seed = int(config.get("training", {}).get("seed", 20261010))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    prediction = mc_predict(model, batch, passes)

    target_date = _issue_timestamp(issue_time).strftime("%Y%m%d")
    history_date = (_issue_timestamp(issue_time) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    forecast = forecast_frame(batch, prediction)
    forecast["history_available_fraction"] = prepared.manifest["history_available_point_fraction"]
    forecast["history_wind_available_fraction"] = prepared.manifest["history_wind_available_fraction"]
    forecast["trailing_missing_grid_points"] = prepared.manifest["trailing_missing_grid_points"]
    forecast["low_coverage_warning"] = prepared.manifest["low_coverage_warning"]
    repairs = repair_frame(batch, prediction, schema)

    output_dir.mkdir(parents=True)
    forecast_path = output_dir / f"wind_forecast_{target_date}.csv"
    repair_path = output_dir / f"repair_predictions_{history_date}.csv"
    coverage_path = output_dir / "input_coverage.csv"
    manifest_path = output_dir / "prediction_manifest.json"
    forecast.to_csv(forecast_path, index=False)
    repairs.to_csv(repair_path, index=False)
    prepared.coverage.to_csv(coverage_path, index=False)
    manifest = {
        **prepared.manifest,
        "input_path": str(input_path.resolve()),
        "input_sha256": _sha256(input_path),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "calibrated_checkpoint": "calibration_coefficient" in checkpoint,
        "calibration_coefficient": checkpoint.get("calibration_coefficient"),
        "device": str(device),
        "mc_passes": passes,
        "forecast_rows": len(forecast),
        "repair_rows": len(repairs),
        "outputs": {
            "forecast": forecast_path.name,
            "repairs": repair_path.name,
            "coverage": coverage_path.name,
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--issue-time", default="2026-10-10T00:00:00Z")
    parser.add_argument("--station")
    parser.add_argument("--max-gap-minutes", type=float, default=60.0)
    parser.add_argument("--mc-passes", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    result = predict_day(
        args.checkpoint,
        args.input,
        args.output_dir,
        issue_time=args.issue_time,
        station=args.station,
        max_gap_minutes=args.max_gap_minutes,
        mc_passes=args.mc_passes,
        device_name=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
