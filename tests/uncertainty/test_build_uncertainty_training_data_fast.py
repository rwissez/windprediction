from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from src.build_uncertainty_training_data import build_daily_dataset
from src.build_uncertainty_training_data_fast import build_daily_dataset_fast


def test_fast_builder_cli_help_runs_from_project_root() -> None:
    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, "src/build_uncertainty_training_data_fast.py", "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--input-dir" in completed.stdout


def _rows(station: str, start: str, periods: int) -> list[dict[str, object]]:
    result = []
    for i, timestamp in enumerate(pd.date_range(start, periods=periods, freq="20min", tz="UTC")):
        result.append(
            {
                "station": station,
                "valid": timestamp.strftime("%Y-%m-%d %H:%M"),
                "tmpf": float(50 + i % 10),
                "drct": 350.0 if i % 2 == 0 else 10.0,
                "sknt": float(5 + i % 8),
                "wxcodes": "RA" if i % 9 == 0 else "",
                "metar": "sample" if i % 9 == 0 else "",
                "qc__time": timestamp,
                "qc__observed__tmpf": True,
                "qc__observed__drct": True,
                "qc__observed__sknt": True,
                "qc__invalid__tmpf": False,
                "qc__invalid__drct": False,
                "qc__invalid__sknt": False,
                "qc__age_minutes__tmpf": 0.0,
                "qc__age_minutes__drct": 0.0,
                "qc__age_minutes__sknt": 0.0,
            }
        )
    return result


def _screening(root: Path, rows: list[dict[str, object]]) -> Path:
    root.mkdir()
    pd.DataFrame(rows).to_csv(root / "development_screened.csv", index=False)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "source_columns": [
                    "station", "valid", "tmpf", "drct", "sknt", "wxcodes", "metar"
                ]
            }
        ),
        encoding="utf-8",
    )
    return root


def test_fast_builder_matches_reference_history_targets_and_eligibility(tmp_path: Path) -> None:
    rows = _rows("CNC", "2023-01-01 00:15", 145)
    rows = [row for row in rows if row["valid"] != "2023-01-01 00:35"]
    source = _screening(tmp_path / "screening", rows)
    reference = tmp_path / "reference"
    fast = tmp_path / "fast"

    build_daily_dataset(source, reference, gap_minutes=60, fitted_target_weight=0.5)
    result = build_daily_dataset_fast(source, fast, gap_minutes=60, fitted_target_weight=0.5)

    assert result["complete"] is True
    assert (fast / "_SUCCESS.json").is_file()
    reference_samples = pd.read_csv(reference / "daily_samples.csv")
    fast_samples = pd.read_csv(fast / "daily_samples.csv")
    assert fast_samples[["sample_id", "eligible", "exclusion_reason"]].fillna("").to_dict("records") == reference_samples[["sample_id", "eligible", "exclusion_reason"]].fillna("").to_dict("records")
    reference_history = pd.read_csv(reference / "history_inputs.csv")
    fast_history = pd.read_csv(fast / "history_inputs.csv")
    columns = ["sample_id", "history_time_utc", "tmpf", "tmpf__source", "drct", "drct__source", "sknt"]
    pd.testing.assert_frame_equal(fast_history[columns], reference_history[columns], check_dtype=False)
    reference_targets = pd.read_csv(reference / "future_targets.csv")
    fast_targets = pd.read_csv(fast / "future_targets.csv")
    pd.testing.assert_frame_equal(fast_targets, reference_targets, check_dtype=False)


def test_fast_builder_resumes_committed_batches_without_duplicates(tmp_path: Path) -> None:
    rows = _rows("CNC", "2023-01-01 00:15", 145) + _rows("SECOND", "2023-01-01 00:15", 145)
    source = _screening(tmp_path / "screening", rows)
    output = tmp_path / "fast"

    partial = build_daily_dataset_fast(source, output, stop_after_batches=1)
    assert partial["complete"] is False
    progress = json.loads((output / ".fast_progress.json").read_text())
    assert len(progress["completed_batches"]) == 1
    assert not (output / "_SUCCESS.json").exists()

    complete = build_daily_dataset_fast(source, output)
    assert complete["complete"] is True
    samples = pd.read_csv(output / "daily_samples.csv")
    assert not samples.sample_id.duplicated().any()
    assert set(samples.station) == {"CNC", "SECOND"}
