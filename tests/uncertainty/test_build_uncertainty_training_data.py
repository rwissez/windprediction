from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.build_uncertainty_training_data import build_daily_dataset


def _write_screening_dir(root: Path, rows: list[dict[str, object]]) -> Path:
    root.mkdir()
    columns = ["station", "valid", "tmpf", "drct", "sknt", "wxcodes", "metar"]
    frame = pd.DataFrame(rows, columns=columns)
    for partition, part in frame.groupby(
        np.where(pd.to_datetime(frame["valid"], utc=True).dt.year >= 2024, "test", "development")
    ):
        part.to_csv(root / f"{partition}_screened.csv", index=False)
    (root / "manifest.json").write_text(
        '{"source_columns":["station","valid","tmpf","drct","sknt","wxcodes","metar"]}',
        encoding="utf-8",
    )
    return root


def _regular_rows(start: str, periods: int, freq: str = "20min") -> list[dict[str, object]]:
    rows = []
    for i, ts in enumerate(pd.date_range(start, periods=periods, freq=freq, tz="UTC")):
        rows.append(
            {
                "station": "CNC",
                "valid": ts.strftime("%Y-%m-%d %H:%M"),
                "tmpf": float(i),
                "drct": 350.0 if i % 2 == 0 else 10.0,
                "sknt": float(5 + i % 8),
                "wxcodes": "RA" if i % 5 == 0 else "",
                "metar": "sample" if i % 5 == 0 else "",
            }
        )
    return rows


def test_builds_previous_day_history_and_next_day_72_targets(tmp_path: Path) -> None:
    rows = _regular_rows("2023-12-31 00:15", periods=145)
    source = _write_screening_dir(tmp_path / "screening", rows)
    output = tmp_path / "daily"

    build_daily_dataset(source, output, gap_minutes=60, fitted_target_weight=0.5)

    samples = pd.read_csv(output / "daily_samples.csv")
    sample = samples.loc[samples["issue_time_utc"] == "2024-01-01T00:00:00Z"].iloc[0]
    assert sample["partition"] == "test"
    assert bool(sample["eligible"])
    history = pd.read_csv(output / "history_inputs.csv")
    target = pd.read_csv(output / "future_targets.csv")
    assert len(history.loc[history.sample_id == sample.sample_id]) == 72
    assert len(target.loc[target.sample_id == sample.sample_id]) == 72
    assert target.loc[target.sample_id == sample.sample_id, "lead"].tolist() == list(range(1, 73))


def test_linear_and_circular_interpolation_and_audit(tmp_path: Path) -> None:
    rows = _regular_rows("2023-01-01 00:15", periods=145)
    # Remove 00:35. Its neighbors 00:15 and 00:55 are 40 minutes apart.
    rows = [r for r in rows if r["valid"] != "2023-01-01 00:35"]
    for row in rows:
        if row["valid"] == "2023-01-01 00:15":
            row.update(tmpf=10.0, drct=350.0)
        if row["valid"] == "2023-01-01 00:55":
            row.update(tmpf=30.0, drct=10.0)
    source = _write_screening_dir(tmp_path / "screening", rows)
    output = tmp_path / "daily"

    build_daily_dataset(source, output, gap_minutes=60, fitted_target_weight=0.5)

    history = pd.read_csv(output / "history_inputs.csv")
    row = history.loc[history["history_time_utc"] == "2023-01-01T00:35:00Z"].iloc[0]
    assert row["tmpf"] == 20.0
    assert row["tmpf__source"] == "linear"
    assert row["tmpf__fit_span_minutes"] == 40.0
    assert not bool(row["qc__observed__tmpf"])
    assert row["qc__age_minutes__tmpf"] == 40.0
    assert "qc__invalid__tmpf" in history.columns
    assert min(abs(row["drct"]), abs(row["drct"] - 360.0)) < 1e-6
    assert row["drct__source"] == "circular"
    # Text/category fields are not fabricated at fitted timestamps.
    assert pd.isna(row["wxcodes"])
    audit = pd.read_csv(output / "interpolation_audit.csv")
    assert {"tmpf", "drct"}.issubset(set(audit["field"]))


def test_gap_over_one_hour_excludes_daily_sample(tmp_path: Path) -> None:
    rows = _regular_rows("2023-01-01 00:15", periods=145)
    # 00:35 through 01:15 missing: bounding raw rows are 80 minutes apart.
    rows = [r for r in rows if r["valid"] not in {
        "2023-01-01 00:35", "2023-01-01 00:55", "2023-01-01 01:15"
    }]
    source = _write_screening_dir(tmp_path / "screening", rows)
    output = tmp_path / "daily"

    build_daily_dataset(source, output, gap_minutes=60, fitted_target_weight=0.5)

    excluded = pd.read_csv(output / "excluded_samples.csv")
    row = excluded.loc[excluded["issue_time_utc"] == "2023-01-02T00:00:00Z"].iloc[0]
    assert "history_row_gap_over_60_minutes" in row["exclusion_reason"]
    history = pd.read_csv(output / "history_inputs.csv")
    assert row["sample_id"] not in set(history.get("sample_id", []))


def test_exactly_one_hour_gap_is_allowed_and_target_fit_is_weighted(tmp_path: Path) -> None:
    rows = _regular_rows("2023-01-01 00:15", periods=145)
    # Leave 00:15 and 01:15, so row gap is exactly 60 minutes and is allowed.
    rows = [r for r in rows if r["valid"] not in {
        "2023-01-01 00:35", "2023-01-01 00:55",
        "2023-01-02 00:35", "2023-01-02 00:55",
    }]
    source = _write_screening_dir(tmp_path / "screening", rows)
    output = tmp_path / "daily"

    build_daily_dataset(source, output, gap_minutes=60, fitted_target_weight=0.25)

    samples = pd.read_csv(output / "daily_samples.csv")
    assert bool(samples.loc[samples.issue_time_utc == "2023-01-02T00:00:00Z", "eligible"].iloc[0])
    targets = pd.read_csv(output / "future_targets.csv")
    fitted = targets.loc[targets.target_source == "linear"]
    assert not fitted.empty
    assert set(fitted.target_weight) == {0.25}


def test_all_declared_csv_outputs_and_schema_are_written(tmp_path: Path) -> None:
    source = _write_screening_dir(
        tmp_path / "screening", _regular_rows("2023-01-01 00:15", periods=145)
    )
    output = tmp_path / "daily"

    build_daily_dataset(source, output, gap_minutes=60, fitted_target_weight=0.5)

    expected = {
        "daily_samples.csv", "history_inputs.csv", "future_targets.csv",
        "excluded_samples.csv", "interpolation_audit.csv", "csv_schema.csv",
    }
    assert expected == {p.name for p in output.glob("*.csv")}
    with (output / "csv_schema.csv").open(encoding="utf-8", newline="") as stream:
        schema = list(csv.DictReader(stream))
    declared_files = {row["file"] for row in schema}
    assert expected == declared_files


def test_hourly_observations_use_next_midnight_to_fill_2355(tmp_path: Path) -> None:
    rows = _regular_rows("2023-01-01 00:00", periods=49, freq="1h")
    source = _write_screening_dir(tmp_path / "screening", rows)
    output = tmp_path / "daily"

    build_daily_dataset(source, output, gap_minutes=60, fitted_target_weight=0.5)

    samples = pd.read_csv(output / "daily_samples.csv")
    sample = samples.loc[samples.issue_time_utc == "2023-01-02T00:00:00Z"].iloc[0]
    assert bool(sample.eligible)
    targets = pd.read_csv(output / "future_targets.csv")
    target = targets.loc[targets.sample_id == sample.sample_id]
    assert len(target) == 72
    assert target.iloc[-1].target_time_utc == "2023-01-02T23:55:00Z"
    assert target.iloc[-1].target_source == "linear"
