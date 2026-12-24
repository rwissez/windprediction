"""Build daily long-form CSV data for Wind-U6 without training a model.

Each eligible issue at 00:00 UTC uses the previous day's 72 grid times
(00:15, 00:35, ..., 23:55) and targets the current day's 72 grid times.
Numeric fields may be interpolated only between observations no more than
``gap_minutes`` apart. Wind directions use circular interpolation. If raw
rows in either day have a gap strictly greater than the threshold, the daily
sample is excluded. Exactly 60 minutes is accepted with the default setting.

This module does not execute automatically in the project workflow and does
not estimate probabilistic uncertainty. It only prepares auditable CSV files.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FIELDS = (
    "tmpf dwpf relh drct sknt p01i alti mslp vsby gust skyl1 skyl2 skyl3 "
    "skyl4 ice_accretion_1hr ice_accretion_3hr ice_accretion_6hr "
    "peak_wind_gust peak_wind_drct feel snowdepth"
).split()
CIRCULAR_FIELDS = {"drct", "peak_wind_drct"}
TIME_COLUMN = "qc__time"

OUTPUT_COLUMNS = {
    "daily_samples.csv": [
        "sample_id", "station", "issue_time_utc", "history_date", "target_date",
        "partition", "development_role", "eligible", "exclusion_reason",
        "history_grid_points", "target_grid_points", "history_observed_rows",
        "target_observed_rows", "history_fitted_cells", "history_missing_cells",
        "target_observed_points", "target_fitted_points", "target_missing_points",
        "max_history_row_gap_minutes", "max_target_row_gap_minutes",
    ],
    "excluded_samples.csv": [
        "sample_id", "station", "issue_time_utc", "partition", "development_role",
        "exclusion_reason", "history_observed_rows", "target_observed_rows",
        "max_history_row_gap_minutes", "max_target_row_gap_minutes",
    ],
    "interpolation_audit.csv": [
        "sample_id", "side", "time_utc", "field", "method", "left_time_utc",
        "right_time_utc", "span_minutes", "left_value", "right_value", "fitted_value",
    ],
}


@dataclass(frozen=True)
class FittedValue:
    value: Any
    source: str
    span_minutes: float | None = None
    left_time: pd.Timestamp | None = None
    right_time: pd.Timestamp | None = None
    left_value: float | None = None
    right_value: float | None = None


def _utc(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value).tz_convert("UTC") if pd.Timestamp(value).tzinfo else pd.Timestamp(value, tz="UTC")


def _iso(value: pd.Timestamp) -> str:
    return _utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _grid(day: pd.Timestamp) -> pd.DatetimeIndex:
    start = _utc(day).normalize() + pd.Timedelta(minutes=15)
    return pd.date_range(start, periods=72, freq="20min", tz="UTC")


def _partition(target_day: pd.Timestamp) -> tuple[str, str]:
    year, month = target_day.year, target_day.month
    if year < 2024:
        if year <= 2021:
            role = "train"
        elif year == 2022:
            role = "validation"
        elif month <= 6:
            role = "calibration_fit"
        elif month <= 9:
            role = "calibration_select"
        else:
            role = "calibration_audit"
        return "development", role
    if 2024 <= year <= 2026:
        return "test", "test"
    return "outside_scope", "outside_scope"


def _max_gap_minutes(rows: pd.DataFrame) -> float | None:
    if len(rows) < 2:
        return None
    gaps = rows[TIME_COLUMN].sort_values().diff().dt.total_seconds().div(60)
    return float(gaps.max())


def _circular_interpolate(left: float, right: float, ratio: float) -> float:
    delta = ((right - left + 180.0) % 360.0) - 180.0
    return float((left + ratio * delta) % 360.0)


def _fit_numeric(
    rows: pd.DataFrame, field: str, timestamp: pd.Timestamp, gap_minutes: float
) -> FittedValue:
    exact = rows.loc[rows[TIME_COLUMN].eq(timestamp), field]
    exact = pd.to_numeric(exact, errors="coerce").dropna()
    if not exact.empty:
        return FittedValue(float(exact.iloc[0]), "observed", 0.0)
    valid = rows.loc[pd.to_numeric(rows[field], errors="coerce").notna(), [TIME_COLUMN, field]].copy()
    valid[field] = pd.to_numeric(valid[field], errors="coerce")
    left = valid.loc[valid[TIME_COLUMN].lt(timestamp)].tail(1)
    right = valid.loc[valid[TIME_COLUMN].gt(timestamp)].head(1)
    if left.empty or right.empty:
        return FittedValue(np.nan, "missing")
    left_time, right_time = left.iloc[0][TIME_COLUMN], right.iloc[0][TIME_COLUMN]
    span = (right_time - left_time).total_seconds() / 60.0
    if span <= 0 or span > gap_minutes:
        return FittedValue(np.nan, "missing")
    left_value, right_value = float(left.iloc[0][field]), float(right.iloc[0][field])
    ratio = (timestamp - left_time).total_seconds() / (right_time - left_time).total_seconds()
    if field in CIRCULAR_FIELDS:
        fitted = _circular_interpolate(left_value, right_value, ratio)
        method = "circular"
    else:
        fitted = left_value + ratio * (right_value - left_value)
        method = "linear"
    return FittedValue(
        float(fitted), method, float(span), left_time, right_time, left_value, right_value
    )


def _calendar_fields(timestamp: pd.Timestamp) -> dict[str, float | int]:
    ts = _utc(timestamp)
    minute_of_day = ts.hour * 60 + ts.minute
    day_angle = 2 * math.pi * minute_of_day / 1440.0
    year_days = 366 if ts.is_leap_year else 365
    year_angle = 2 * math.pi * (ts.day_of_year - 1) / year_days
    month_angle = 2 * math.pi * (ts.month - 1) / 12.0
    return {
        "year": ts.year, "month": ts.month, "day": ts.day,
        "day_of_year": ts.day_of_year,
        "month_sin": math.sin(month_angle), "month_cos": math.cos(month_angle),
        "day_of_year_sin": math.sin(year_angle), "day_of_year_cos": math.cos(year_angle),
        "time_of_day_sin": math.sin(day_angle), "time_of_day_cos": math.cos(day_angle),
    }


def _read_screened(input_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    paths = [p for p in sorted(input_dir.glob("*_screened.csv")) if p.is_file()]
    if not paths:
        raise FileNotFoundError(f"No *_screened.csv files in {input_dir}")
    frames = [pd.read_csv(p, low_memory=False) for p in paths]
    frame = pd.concat(frames, ignore_index=True, sort=False)
    manifest_path = input_dir / "manifest.json"
    if manifest_path.exists():
        source_columns = json.loads(manifest_path.read_text(encoding="utf-8"))["source_columns"]
    else:
        source_columns = [c for c in frame if not c.startswith("qc__")]
    if not {"station", "valid", "sknt"}.issubset(frame.columns):
        raise ValueError("Screened input must contain station, valid and sknt")
    time_source = frame[TIME_COLUMN] if TIME_COLUMN in frame else frame["valid"]
    frame[TIME_COLUMN] = pd.to_datetime(time_source, errors="coerce", utc=True)
    frame = frame.loc[frame[TIME_COLUMN].notna()].copy()
    frame = frame.sort_values(["station", TIME_COLUMN]).drop_duplicates(["station", TIME_COLUMN])
    for field in NUMERIC_FIELDS:
        if field in frame:
            frame[field] = pd.to_numeric(frame[field], errors="coerce")
    return frame, [c for c in source_columns if c in frame.columns]


def _window_rows(rows: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    start = _utc(day).normalize()
    end = start + pd.Timedelta(days=1)
    # Include the next midnight as a right interpolation anchor for 23:55.
    return rows.loc[rows[TIME_COLUMN].ge(start) & rows[TIME_COLUMN].le(end)].copy()


def _audit_row(sample_id: str, side: str, timestamp: pd.Timestamp, field: str,
               fitted: FittedValue) -> dict[str, Any]:
    return {
        "sample_id": sample_id, "side": side, "time_utc": _iso(timestamp),
        "field": field, "method": fitted.source,
        "left_time_utc": _iso(fitted.left_time), "right_time_utc": _iso(fitted.right_time),
        "span_minutes": fitted.span_minutes, "left_value": fitted.left_value,
        "right_value": fitted.right_value, "fitted_value": fitted.value,
    }


def _schema_rows(file_columns: dict[str, Iterable[str]]) -> list[dict[str, str]]:
    descriptions = {
        "sample_id": "stable station and issue-time identifier",
        "issue_time_utc": "forecast issue at 00:00 UTC",
        "history_time_utc": "previous-day model input time",
        "target_time_utc": "next-day target time",
        "target_weight": "1 observed; configured lower weight for fitted labels; 0 missing",
        "data_uncertainty": "reserved for model output; not estimated by data builder",
        "model_uncertainty": "reserved for MC-dropout model output",
    }
    rows = []
    for file, columns in file_columns.items():
        for column in columns:
            rows.append({"file": file, "column": column, "description": descriptions.get(column, "")})
    return rows


def build_daily_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    gap_minutes: float = 60.0,
    fitted_target_weight: float = 0.5,
) -> None:
    """Build six documented CSV outputs from screened observations."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not 0 < gap_minutes <= 60:
        raise ValueError("gap_minutes must be >0 and <=60")
    if not 0 <= fitted_target_weight <= 1:
        raise ValueError("fitted_target_weight must be in [0,1]")
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing output directory: {output_dir}")
    frame, source_columns = _read_screened(input_dir)
    numeric = [c for c in NUMERIC_FIELDS if c in source_columns]
    categorical = [c for c in source_columns if c not in numeric and c not in {"station", "valid"}]
    history_columns = [
        "sample_id", "station", "issue_time_utc", "history_time_utc", "history_index",
        "partition", "development_role", *_calendar_fields(pd.Timestamp("2000-01-01", tz="UTC")).keys(),
    ]
    for field in numeric:
        history_columns += [
            field, f"{field}__source", f"{field}__fit_span_minutes",
            f"qc__observed__{field}", f"qc__invalid__{field}", f"qc__age_minutes__{field}",
        ]
    for field in categorical:
        history_columns += [field, f"{field}__source"]
    target_columns = [
        "sample_id", "station", "issue_time_utc", "target_time_utc", "lead",
        "partition", "development_role", *_calendar_fields(pd.Timestamp("2000-01-01", tz="UTC")).keys(),
        "wind_speed_knots", "target_source", "target_fit_span_minutes", "target_weight",
    ]
    daily, excluded, history_out, targets_out, audit = [], [], [], [], []
    for station, station_rows in frame.groupby("station", sort=True):
        min_day = station_rows[TIME_COLUMN].min().normalize()
        max_day = station_rows[TIME_COLUMN].max().normalize()
        for issue in pd.date_range(min_day + pd.Timedelta(days=1), max_day, freq="1D", tz="UTC"):
            history_day, target_day = issue - pd.Timedelta(days=1), issue
            history_raw = _window_rows(station_rows, history_day)
            target_raw = _window_rows(station_rows, target_day)
            if history_raw.empty and target_raw.empty:
                continue
            partition, role = _partition(target_day)
            sample_id = f"{station}_{issue.strftime('%Y%m%dT%H%M%SZ')}"
            history_gap = _max_gap_minutes(history_raw)
            target_gap = _max_gap_minutes(target_raw)
            reasons = []
            if history_raw.empty:
                reasons.append("no_history_rows")
            if target_raw.empty:
                reasons.append("no_target_rows")
            if history_gap is not None and history_gap > gap_minutes:
                reasons.append(f"history_row_gap_over_{gap_minutes:g}_minutes")
            if target_gap is not None and target_gap > gap_minutes:
                reasons.append(f"target_row_gap_over_{gap_minutes:g}_minutes")
            if partition == "outside_scope":
                reasons.append("target_year_outside_scope")
            base = {
                "sample_id": sample_id, "station": station, "issue_time_utc": _iso(issue),
                "partition": partition, "development_role": role,
                "history_observed_rows": len(history_raw), "target_observed_rows": len(target_raw),
                "max_history_row_gap_minutes": history_gap,
                "max_target_row_gap_minutes": target_gap,
            }
            if reasons:
                excluded.append({**base, "exclusion_reason": ";".join(reasons)})
                daily.append({
                    **base, "history_date": history_day.strftime("%Y-%m-%d"),
                    "target_date": target_day.strftime("%Y-%m-%d"), "eligible": False,
                    "exclusion_reason": ";".join(reasons), "history_grid_points": 72,
                    "target_grid_points": 72, "history_fitted_cells": 0,
                    "history_missing_cells": len(numeric) * 72, "target_observed_points": 0,
                    "target_fitted_points": 0, "target_missing_points": 72,
                })
                continue
            sample_history, sample_targets, sample_audit = [], [], []
            history_fitted = history_missing = 0
            for index, timestamp in enumerate(_grid(history_day), start=1):
                row = {
                    "sample_id": sample_id, "station": station, "issue_time_utc": _iso(issue),
                    "history_time_utc": _iso(timestamp), "history_index": index,
                    "partition": partition, "development_role": role, **_calendar_fields(timestamp),
                }
                exact_rows = history_raw.loc[history_raw[TIME_COLUMN].eq(timestamp)]
                for field in numeric:
                    fitted = _fit_numeric(history_raw, field, timestamp, gap_minutes)
                    row[field] = fitted.value
                    row[f"{field}__source"] = fitted.source
                    row[f"{field}__fit_span_minutes"] = fitted.span_minutes
                    invalid_col = f"qc__invalid__{field}"
                    observed_col = f"qc__observed__{field}"
                    age_col = f"qc__age_minutes__{field}"
                    exact = exact_rows.iloc[0] if not exact_rows.empty else None
                    row[invalid_col] = bool(exact.get(invalid_col, False)) if exact is not None else False
                    row[observed_col] = (
                        bool(exact.get(observed_col, True)) if exact is not None and fitted.source == "observed" else False
                    )
                    row[age_col] = (
                        float(exact.get(age_col, 0.0)) if exact is not None and fitted.source == "observed"
                        and pd.notna(exact.get(age_col, 0.0)) else fitted.span_minutes
                    )
                    history_fitted += fitted.source in {"linear", "circular"}
                    history_missing += fitted.source == "missing"
                    if fitted.source in {"linear", "circular"}:
                        sample_audit.append(_audit_row(sample_id, "history", timestamp, field, fitted))
                for field in categorical:
                    value = exact_rows.iloc[0][field] if not exact_rows.empty else np.nan
                    if pd.isna(value) or str(value).strip() == "":
                        value, source = np.nan, "missing"
                    else:
                        source = "observed"
                    row[field], row[f"{field}__source"] = value, source
                sample_history.append(row)
            observed_targets = fitted_targets = missing_targets = 0
            for lead, timestamp in enumerate(_grid(target_day), start=1):
                fitted = _fit_numeric(target_raw, "sknt", timestamp, gap_minutes)
                observed_targets += fitted.source == "observed"
                fitted_targets += fitted.source == "linear"
                missing_targets += fitted.source == "missing"
                weight = 1.0 if fitted.source == "observed" else (
                    fitted_target_weight if fitted.source == "linear" else 0.0
                )
                sample_targets.append({
                    "sample_id": sample_id, "station": station, "issue_time_utc": _iso(issue),
                    "target_time_utc": _iso(timestamp), "lead": lead,
                    "partition": partition, "development_role": role, **_calendar_fields(timestamp),
                    "wind_speed_knots": fitted.value, "target_source": fitted.source,
                    "target_fit_span_minutes": fitted.span_minutes, "target_weight": weight,
                })
                if fitted.source == "linear":
                    sample_audit.append(_audit_row(sample_id, "target", timestamp, "sknt", fitted))
            if missing_targets:
                reason = "target_wind_cannot_form_all_72_points"
                excluded.append({**base, "exclusion_reason": reason})
                daily.append({
                    **base, "history_date": history_day.strftime("%Y-%m-%d"),
                    "target_date": target_day.strftime("%Y-%m-%d"), "eligible": False,
                    "exclusion_reason": reason, "history_grid_points": 72, "target_grid_points": 72,
                    "history_fitted_cells": history_fitted, "history_missing_cells": history_missing,
                    "target_observed_points": observed_targets, "target_fitted_points": fitted_targets,
                    "target_missing_points": missing_targets,
                })
                continue
            history_out.extend(sample_history)
            targets_out.extend(sample_targets)
            audit.extend(sample_audit)
            daily.append({
                **base, "history_date": history_day.strftime("%Y-%m-%d"),
                "target_date": target_day.strftime("%Y-%m-%d"), "eligible": True,
                "exclusion_reason": "", "history_grid_points": 72, "target_grid_points": 72,
                "history_fitted_cells": history_fitted, "history_missing_cells": history_missing,
                "target_observed_points": observed_targets, "target_fitted_points": fitted_targets,
                "target_missing_points": missing_targets,
            })
    output_dir.mkdir(parents=True)
    pd.DataFrame(daily, columns=OUTPUT_COLUMNS["daily_samples.csv"]).to_csv(
        output_dir / "daily_samples.csv", index=False
    )
    pd.DataFrame(history_out, columns=history_columns).to_csv(output_dir / "history_inputs.csv", index=False)
    pd.DataFrame(targets_out, columns=target_columns).to_csv(output_dir / "future_targets.csv", index=False)
    pd.DataFrame(excluded, columns=OUTPUT_COLUMNS["excluded_samples.csv"]).to_csv(
        output_dir / "excluded_samples.csv", index=False
    )
    pd.DataFrame(audit, columns=OUTPUT_COLUMNS["interpolation_audit.csv"]).to_csv(
        output_dir / "interpolation_audit.csv", index=False
    )
    schemas = {
        **OUTPUT_COLUMNS, "history_inputs.csv": history_columns,
        "future_targets.csv": target_columns, "csv_schema.csv": ["file", "column", "description"],
    }
    pd.DataFrame(_schema_rows(schemas), columns=["file", "column", "description"]).to_csv(
        output_dir / "csv_schema.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "output_results/uncertainty_v1/screening")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output_results/uncertainty_v1/daily_training")
    parser.add_argument("--gap-minutes", type=float, default=60.0)
    parser.add_argument("--fitted-target-weight", type=float, default=0.5)
    args = parser.parse_args()
    build_daily_dataset(
        args.input_dir, args.output_dir,
        gap_minutes=args.gap_minutes,
        fitted_target_weight=args.fitted_target_weight,
    )


if __name__ == "__main__":
    main()
