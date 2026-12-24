"""Fast, resumable builder for Wind-U6 daily training CSV files.

This produces the same public CSV schema as ``build_uncertainty_training_data``
while replacing per-cell DataFrame scans with vectorized timestamp lookup. Output
is committed one station-month at a time. A progress manifest records byte-safe
checkpoints, so a rerun truncates any incomplete batch and continues.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.build_uncertainty_training_data import (
    CIRCULAR_FIELDS,
    NUMERIC_FIELDS,
    OUTPUT_COLUMNS,
    TIME_COLUMN,
    _calendar_fields,
    _grid,
    _iso,
    _max_gap_minutes,
    _partition,
    _read_screened,
    _schema_rows,
)


DATA_FILES = (
    "daily_samples.csv",
    "history_inputs.csv",
    "future_targets.csv",
    "excluded_samples.csv",
    "interpolation_audit.csv",
)


def _timestamps_ns(values: Any) -> np.ndarray:
    """Return UTC timestamps as explicit nanosecond integers.

    Pandas 3 commonly stores parsed CSV timestamps as ``datetime64[us]`` while
    ``Timestamp.value`` remains nanoseconds.  Comparing their raw integers makes
    every daily window appear empty, so all vectorized comparisons go through
    this normalization boundary.
    """
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    return parsed.to_numpy(dtype="datetime64[ns]").astype(np.int64)


def _timestamp_ns(value: pd.Timestamp) -> int:
    return int(_timestamps_ns(pd.DatetimeIndex([value]))[0])


def _fit_field_fast(
    rows: pd.DataFrame,
    field: str,
    grid: pd.DatetimeIndex,
    gap_minutes: float,
) -> dict[str, np.ndarray]:
    values = pd.to_numeric(rows[field], errors="coerce")
    keep = values.notna()
    valid_times = _timestamps_ns(rows.loc[keep, TIME_COLUMN])
    valid_values = values.loc[keep].to_numpy(dtype=float)
    grid_ns = _timestamps_ns(grid)
    n = len(grid)
    result = np.full(n, np.nan, dtype=float)
    source = np.full(n, "missing", dtype=object)
    span = np.full(n, np.nan, dtype=float)
    left_time = np.full(n, "", dtype=object)
    right_time = np.full(n, "", dtype=object)
    left_value = np.full(n, np.nan, dtype=float)
    right_value = np.full(n, np.nan, dtype=float)
    if not len(valid_times):
        return {
            "value": result, "source": source, "span": span,
            "left_time": left_time, "right_time": right_time,
            "left_value": left_value, "right_value": right_value,
        }

    right_index = np.searchsorted(valid_times, grid_ns, side="left")
    exact = right_index < len(valid_times)
    exact &= valid_times[np.minimum(right_index, len(valid_times) - 1)] == grid_ns
    if exact.any():
        indices = right_index[exact]
        result[exact] = valid_values[indices]
        source[exact] = "observed"
        span[exact] = 0.0

    candidates = ~exact
    left_index = right_index - 1
    candidates &= left_index >= 0
    candidates &= right_index < len(valid_times)
    candidate_positions = np.flatnonzero(candidates)
    if candidate_positions.size:
        li = left_index[candidate_positions]
        ri = right_index[candidate_positions]
        spans = (valid_times[ri] - valid_times[li]) / 60_000_000_000.0
        allowed = (spans > 0) & (spans <= gap_minutes)
        positions = candidate_positions[allowed]
        if positions.size:
            li = left_index[positions]
            ri = right_index[positions]
            ratios = (grid_ns[positions] - valid_times[li]) / (valid_times[ri] - valid_times[li])
            lv, rv = valid_values[li], valid_values[ri]
            if field in CIRCULAR_FIELDS:
                delta = ((rv - lv + 180.0) % 360.0) - 180.0
                fitted = (lv + ratios * delta) % 360.0
                method = "circular"
            else:
                fitted = lv + ratios * (rv - lv)
                method = "linear"
            result[positions] = fitted
            source[positions] = method
            span[positions] = (valid_times[ri] - valid_times[li]) / 60_000_000_000.0
            left_value[positions], right_value[positions] = lv, rv
            left_time[positions] = pd.to_datetime(valid_times[li], unit="ns", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
            right_time[positions] = pd.to_datetime(valid_times[ri], unit="ns", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "value": result, "source": source, "span": span,
        "left_time": left_time, "right_time": right_time,
        "left_value": left_value, "right_value": right_value,
    }


def _window_slice(rows: pd.DataFrame, timestamp_ns: np.ndarray, day: pd.Timestamp) -> pd.DataFrame:
    start = _timestamp_ns(day.normalize())
    end = _timestamp_ns(day.normalize() + pd.Timedelta(days=1))
    left = int(np.searchsorted(timestamp_ns, start, side="left"))
    right = int(np.searchsorted(timestamp_ns, end, side="right"))
    return rows.iloc[left:right]


def _bool_values(frame: pd.DataFrame, name: str, default: bool = False) -> np.ndarray:
    if name not in frame:
        return np.full(len(frame), default, dtype=bool)
    return frame[name].astype(str).str.strip().str.lower().isin({"1", "true", "yes"}).to_numpy()


def _calendar_frame(grid: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame([_calendar_fields(timestamp) for timestamp in grid])


def _build_history(
    sample_id: str,
    station: str,
    issue: pd.Timestamp,
    partition: str,
    role: str,
    rows: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    gap_minutes: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]], int, int]:
    grid = _grid(issue - pd.Timedelta(days=1))
    output = pd.DataFrame(
        {
            "sample_id": sample_id,
            "station": station,
            "issue_time_utc": _iso(issue),
            "history_time_utc": [_iso(timestamp) for timestamp in grid],
            "history_index": np.arange(1, 73),
            "partition": partition,
            "development_role": role,
        }
    )
    output = pd.concat([output, _calendar_frame(grid)], axis=1)
    exact = rows.set_index(TIME_COLUMN).reindex(grid)
    audit: list[dict[str, Any]] = []
    fitted_count = missing_count = 0
    for field in numeric:
        fitted = _fit_field_fast(rows, field, grid, gap_minutes)
        source = fitted["source"]
        output[field] = fitted["value"]
        output[f"{field}__source"] = source
        output[f"{field}__fit_span_minutes"] = fitted["span"]
        invalid = _bool_values(exact, f"qc__invalid__{field}")
        observed_qc = _bool_values(exact, f"qc__observed__{field}", default=True)
        observed = (source == "observed") & observed_qc
        output[f"qc__invalid__{field}"] = invalid
        output[f"qc__observed__{field}"] = observed
        if f"qc__age_minutes__{field}" in exact:
            exact_age = pd.to_numeric(exact[f"qc__age_minutes__{field}"], errors="coerce").to_numpy(float)
        else:
            exact_age = np.full(72, np.nan)
        output[f"qc__age_minutes__{field}"] = np.where(observed & np.isfinite(exact_age), exact_age, fitted["span"])
        fitted_positions = np.flatnonzero(np.isin(source, ["linear", "circular"]))
        fitted_count += int(len(fitted_positions))
        missing_count += int(np.sum(source == "missing"))
        for position in fitted_positions:
            audit.append(
                {
                    "sample_id": sample_id,
                    "side": "history",
                    "time_utc": _iso(grid[position]),
                    "field": field,
                    "method": source[position],
                    "left_time_utc": fitted["left_time"][position],
                    "right_time_utc": fitted["right_time"][position],
                    "span_minutes": fitted["span"][position],
                    "left_value": fitted["left_value"][position],
                    "right_value": fitted["right_value"][position],
                    "fitted_value": fitted["value"][position],
                }
            )
    for field in categorical:
        values = exact[field] if field in exact else pd.Series(np.nan, index=grid)
        present = values.notna() & values.astype(str).str.strip().ne("")
        output[field] = values.where(present).to_numpy()
        output[f"{field}__source"] = np.where(present, "observed", "missing")
    return output, audit, fitted_count, missing_count


def _build_targets(
    sample_id: str,
    station: str,
    issue: pd.Timestamp,
    partition: str,
    role: str,
    rows: pd.DataFrame,
    gap_minutes: float,
    fitted_target_weight: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]], int, int, int]:
    grid = _grid(issue)
    fitted = _fit_field_fast(rows, "sknt", grid, gap_minutes)
    source = fitted["source"]
    weight = np.where(source == "observed", 1.0, np.where(source == "linear", fitted_target_weight, 0.0))
    output = pd.DataFrame(
        {
            "sample_id": sample_id,
            "station": station,
            "issue_time_utc": _iso(issue),
            "target_time_utc": [_iso(timestamp) for timestamp in grid],
            "lead": np.arange(1, 73),
            "partition": partition,
            "development_role": role,
        }
    )
    output = pd.concat([output, _calendar_frame(grid)], axis=1)
    output["wind_speed_knots"] = fitted["value"]
    output["target_source"] = source
    output["target_fit_span_minutes"] = fitted["span"]
    output["target_weight"] = weight
    audit = []
    for position in np.flatnonzero(source == "linear"):
        audit.append(
            {
                "sample_id": sample_id,
                "side": "target",
                "time_utc": _iso(grid[position]),
                "field": "sknt",
                "method": "linear",
                "left_time_utc": fitted["left_time"][position],
                "right_time_utc": fitted["right_time"][position],
                "span_minutes": fitted["span"][position],
                "left_value": fitted["left_value"][position],
                "right_value": fitted["right_value"][position],
                "fitted_value": fitted["value"][position],
            }
        )
    return (
        output,
        audit,
        int(np.sum(source == "observed")),
        int(np.sum(source == "linear")),
        int(np.sum(source == "missing")),
    )


def _columns(source_columns: list[str]) -> dict[str, list[str]]:
    numeric = [column for column in NUMERIC_FIELDS if column in source_columns]
    categorical = [column for column in source_columns if column not in numeric and column not in {"station", "valid"}]
    history = [
        "sample_id", "station", "issue_time_utc", "history_time_utc", "history_index",
        "partition", "development_role", *_calendar_fields(pd.Timestamp("2000-01-01", tz="UTC")).keys(),
    ]
    for field in numeric:
        history += [
            field, f"{field}__source", f"{field}__fit_span_minutes",
            f"qc__observed__{field}", f"qc__invalid__{field}", f"qc__age_minutes__{field}",
        ]
    for field in categorical:
        history += [field, f"{field}__source"]
    targets = [
        "sample_id", "station", "issue_time_utc", "target_time_utc", "lead",
        "partition", "development_role", *_calendar_fields(pd.Timestamp("2000-01-01", tz="UTC")).keys(),
        "wind_speed_knots", "target_source", "target_fit_span_minutes", "target_weight",
    ]
    return {
        **OUTPUT_COLUMNS,
        "history_inputs.csv": history,
        "future_targets.csv": targets,
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _append_frame(path: Path, frame: pd.DataFrame, columns: list[str]) -> None:
    if frame.empty:
        return
    payload = frame.reindex(columns=columns).to_csv(index=False, header=False, lineterminator="\n").encode("utf-8")
    with path.open("ab") as stream:
        stream.write(payload)
        stream.flush()


def _initialize_output(
    output_dir: Path,
    columns: dict[str, list[str]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    progress_path = output_dir / ".fast_progress.json"
    if output_dir.exists():
        success = output_dir / "_SUCCESS.json"
        if success.exists():
            return json.loads(success.read_text(encoding="utf-8"))
        if not progress_path.exists():
            raise FileExistsError(f"existing output is not a resumable fast build: {output_dir}")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["settings"] != settings:
            raise ValueError("resume settings differ from the existing fast build")
        for filename, size in progress["file_sizes"].items():
            path = output_dir / filename
            with path.open("r+b") as stream:
                stream.truncate(int(size))
        return progress

    output_dir.mkdir(parents=True)
    for filename in DATA_FILES:
        pd.DataFrame(columns=columns[filename]).to_csv(output_dir / filename, index=False)
    schema_columns = {**columns, "csv_schema.csv": ["file", "column", "description"]}
    pd.DataFrame(
        _schema_rows(schema_columns), columns=["file", "column", "description"]
    ).to_csv(output_dir / "csv_schema.csv", index=False)
    progress = {
        "version": 1,
        "settings": settings,
        "completed_batches": [],
        "counts": {"daily": 0, "eligible": 0, "excluded": 0, "history_rows": 0, "target_rows": 0},
        "file_sizes": {filename: (output_dir / filename).stat().st_size for filename in DATA_FILES},
    }
    _atomic_json(progress_path, progress)
    return progress


def build_daily_dataset_fast(
    input_dir: Path,
    output_dir: Path,
    *,
    gap_minutes: float = 60.0,
    fitted_target_weight: float = 0.5,
    stop_after_batches: int | None = None,
) -> dict[str, Any]:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not 0 < gap_minutes <= 60:
        raise ValueError("gap_minutes must be >0 and <=60")
    if not 0 <= fitted_target_weight <= 1:
        raise ValueError("fitted_target_weight must be in [0,1]")
    frame, source_columns = _read_screened(input_dir)
    columns = _columns(source_columns)
    numeric = [column for column in NUMERIC_FIELDS if column in source_columns]
    categorical = [column for column in source_columns if column not in numeric and column not in {"station", "valid"}]
    settings = {
        "input_dir": str(input_dir.resolve()),
        "gap_minutes": float(gap_minutes),
        "fitted_target_weight": float(fitted_target_weight),
        "source_columns": source_columns,
    }
    progress = _initialize_output(output_dir, columns, settings)
    if progress.get("complete"):
        return progress

    station_data: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    batches: list[tuple[str, str, list[pd.Timestamp]]] = []
    for station, rows in frame.groupby("station", sort=True):
        rows = rows.sort_values(TIME_COLUMN).reset_index(drop=True)
        station_name = str(station)
        station_data[station_name] = (rows, _timestamps_ns(rows[TIME_COLUMN]))
        issues = pd.date_range(
            rows[TIME_COLUMN].min().normalize() + pd.Timedelta(days=1),
            rows[TIME_COLUMN].max().normalize(),
            freq="1D",
            tz="UTC",
        )
        grouped: dict[str, list[pd.Timestamp]] = {}
        for issue in issues:
            grouped.setdefault(issue.strftime("%Y-%m"), []).append(issue)
        batches.extend((station_name, month, month_issues) for month, month_issues in grouped.items())
    completed = set(progress["completed_batches"])
    pending = [batch for batch in batches if f"{batch[0]}|{batch[1]}" not in completed]
    started = time.monotonic()
    processed_now = 0

    for batch_number, (station, month, issues) in enumerate(pending, start=1):
        rows, timestamp_ns = station_data[station]
        daily_rows: list[dict[str, Any]] = []
        excluded_rows: list[dict[str, Any]] = []
        history_frames: list[pd.DataFrame] = []
        target_frames: list[pd.DataFrame] = []
        audit_rows: list[dict[str, Any]] = []
        eligible_count = 0
        for issue in issues:
            history_day = issue - pd.Timedelta(days=1)
            history_raw = _window_slice(rows, timestamp_ns, history_day)
            target_raw = _window_slice(rows, timestamp_ns, issue)
            if history_raw.empty and target_raw.empty:
                continue
            partition, role = _partition(issue)
            sample_id = f"{station}_{issue.strftime('%Y%m%dT%H%M%SZ')}"
            history_gap, target_gap = _max_gap_minutes(history_raw), _max_gap_minutes(target_raw)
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
                "sample_id": sample_id,
                "station": station,
                "issue_time_utc": _iso(issue),
                "partition": partition,
                "development_role": role,
                "history_observed_rows": len(history_raw),
                "target_observed_rows": len(target_raw),
                "max_history_row_gap_minutes": history_gap,
                "max_target_row_gap_minutes": target_gap,
            }
            common = {
                **base,
                "history_date": history_day.strftime("%Y-%m-%d"),
                "target_date": issue.strftime("%Y-%m-%d"),
                "history_grid_points": 72,
                "target_grid_points": 72,
            }
            if reasons:
                reason = ";".join(reasons)
                excluded_rows.append({**base, "exclusion_reason": reason})
                daily_rows.append(
                    {
                        **common, "eligible": False, "exclusion_reason": reason,
                        "history_fitted_cells": 0, "history_missing_cells": len(numeric) * 72,
                        "target_observed_points": 0, "target_fitted_points": 0,
                        "target_missing_points": 72,
                    }
                )
                continue
            history, history_audit, history_fitted, history_missing = _build_history(
                sample_id, station, issue, partition, role, history_raw,
                numeric, categorical, gap_minutes,
            )
            targets, target_audit, observed_targets, fitted_targets, missing_targets = _build_targets(
                sample_id, station, issue, partition, role, target_raw,
                gap_minutes, fitted_target_weight,
            )
            if missing_targets:
                reason = "target_wind_cannot_form_all_72_points"
                excluded_rows.append({**base, "exclusion_reason": reason})
                daily_rows.append(
                    {
                        **common, "eligible": False, "exclusion_reason": reason,
                        "history_fitted_cells": history_fitted,
                        "history_missing_cells": history_missing,
                        "target_observed_points": observed_targets,
                        "target_fitted_points": fitted_targets,
                        "target_missing_points": missing_targets,
                    }
                )
                continue
            eligible_count += 1
            history_frames.append(history)
            target_frames.append(targets)
            audit_rows.extend(history_audit)
            audit_rows.extend(target_audit)
            daily_rows.append(
                {
                    **common, "eligible": True, "exclusion_reason": "",
                    "history_fitted_cells": history_fitted,
                    "history_missing_cells": history_missing,
                    "target_observed_points": observed_targets,
                    "target_fitted_points": fitted_targets,
                    "target_missing_points": missing_targets,
                }
            )

        frames = {
            "daily_samples.csv": pd.DataFrame(daily_rows),
            "history_inputs.csv": pd.concat(history_frames, ignore_index=True) if history_frames else pd.DataFrame(),
            "future_targets.csv": pd.concat(target_frames, ignore_index=True) if target_frames else pd.DataFrame(),
            "excluded_samples.csv": pd.DataFrame(excluded_rows),
            "interpolation_audit.csv": pd.DataFrame(audit_rows),
        }
        for filename in DATA_FILES:
            _append_frame(output_dir / filename, frames[filename], columns[filename])
        key = f"{station}|{month}"
        progress["completed_batches"].append(key)
        progress["counts"]["daily"] += len(daily_rows)
        progress["counts"]["eligible"] += eligible_count
        progress["counts"]["excluded"] += len(excluded_rows)
        progress["counts"]["history_rows"] += len(frames["history_inputs.csv"])
        progress["counts"]["target_rows"] += len(frames["future_targets.csv"])
        progress["file_sizes"] = {filename: (output_dir / filename).stat().st_size for filename in DATA_FILES}
        _atomic_json(output_dir / ".fast_progress.json", progress)
        processed_now += 1
        elapsed = time.monotonic() - started
        rate = elapsed / processed_now
        remaining = max(0, len(pending) - batch_number) * rate
        print(
            f"[{len(progress['completed_batches'])}/{len(batches)}] {station} {month} "
            f"elapsed={elapsed / 60:.1f}m eta={remaining / 60:.1f}m "
            f"eligible={progress['counts']['eligible']}",
            flush=True,
        )
        if stop_after_batches is not None and processed_now >= stop_after_batches:
            return {**progress, "complete": False, "total_batches": len(batches)}

    result = {
        **progress,
        "complete": True,
        "total_batches": len(batches),
        "elapsed_seconds_this_run": time.monotonic() - started,
    }
    _atomic_json(output_dir / "_SUCCESS.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gap-minutes", type=float, default=60.0)
    parser.add_argument("--fitted-target-weight", type=float, default=0.5)
    args = parser.parse_args()
    result = build_daily_dataset_fast(
        args.input_dir,
        args.output_dir,
        gap_minutes=args.gap_minutes,
        fitted_target_weight=args.fitted_target_weight,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
