from pathlib import Path

import pandas as pd

from src.prepare_uncertainty_data import prepare


def test_screening_writes_declared_csv_schema(tmp_path: Path) -> None:
    source = tmp_path / "raw.csv"
    pd.DataFrame(
        [
            {"station": "CNC", "valid": "2023-01-01 00:15", "sknt": "5", "drct": "350"},
            {"station": "CNC", "valid": "2024-01-01 00:15", "sknt": "6", "drct": "10"},
        ]
    ).to_csv(source, index=False)
    output = tmp_path / "screened"

    prepare(source, output, gap_minutes=60)

    schema = pd.read_csv(output / "csv_schema.csv")
    assert {"file", "column", "description"}.issubset(schema.columns)
    assert {
        "development_screened.csv", "test_screened.csv", "quarantined_rows.csv",
        "segments.csv", "year_field_coverage.csv", "csv_schema.csv",
    }.issubset(set(schema["file"]))


def test_screening_breaks_only_when_gap_exceeds_one_hour(tmp_path: Path) -> None:
    source = tmp_path / "raw.csv"
    pd.DataFrame(
        [
            {"station": "CNC", "valid": "2023-01-01 00:00", "sknt": "5"},
            {"station": "CNC", "valid": "2023-01-01 01:00", "sknt": "6"},
            {"station": "CNC", "valid": "2023-01-01 02:01", "sknt": "7"},
        ]
    ).to_csv(source, index=False)
    output = tmp_path / "screened"

    prepare(source, output, gap_minutes=60)

    screened = pd.read_csv(output / "development_screened.csv")
    assert screened["qc__segment"].tolist() == [1, 1, 2]
