from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from src.predict_uncertainty_day import build_inference_frames, predict_day
from src.uncertainty.model import WindU6
from src.uncertainty.schema import FeatureSchema


def _schema() -> FeatureSchema:
    return FeatureSchema(
        numeric_fields=["drct", "sknt", "tmpf"],
        categorical_fields=["wxcodes"],
        numeric_center={"drct": 180.0, "sknt": 5.0, "tmpf": 60.0},
        numeric_scale={"drct": 90.0, "sknt": 3.0, "tmpf": 10.0},
        category_vocab={"wxcodes": {"RA": 2}},
        metar_vocab={"sample": 2},
        circular_fields=["drct"],
    )


def _partial_raw() -> pd.DataFrame:
    rows = []
    times = list(pd.date_range("2026-10-09 00:15", "2026-10-09 08:15", freq="20min", tz="UTC"))
    times.remove(pd.Timestamp("2026-10-09 00:35", tz="UTC"))
    for i, timestamp in enumerate(times):
        rows.append(
            {
                "station": "CNC",
                "valid": timestamp.strftime("%Y-%m-%d %H:%M"),
                "sknt": str(5 + i % 4),
                "tmpf": str(60 + i),
                "drct": "350" if timestamp.minute == 15 else "10",
                "wxcodes": "RA" if i == 0 else "",
                "metar": "sample" if i == 0 else "",
            }
        )
    return pd.DataFrame(rows)


def test_incomplete_history_keeps_72_grid_points_and_masks_long_tail() -> None:
    prepared = build_inference_frames(
        _partial_raw(), _schema(), "2026-10-10T00:00:00Z", station="CNC", max_gap_minutes=60
    )

    assert len(prepared.history) == 72
    assert len(prepared.targets) == 72
    fitted = prepared.history.loc[
        prepared.history.history_time_utc.eq("2026-10-09T00:35:00Z")
    ].iloc[0]
    assert fitted["sknt__source"] == "linear"
    assert fitted["drct__source"] == "circular"
    assert prepared.history.iloc[-1]["sknt__source"] == "missing"
    assert prepared.targets.target_weight.eq(0).all()
    assert prepared.targets.iloc[0].target_time_utc == "2026-10-10T00:15:00Z"
    assert prepared.targets.iloc[-1].target_time_utc == "2026-10-10T23:55:00Z"
    assert prepared.manifest["low_coverage_warning"] is True


def test_prediction_writes_72_forecasts_and_coverage_artifacts(tmp_path: Path) -> None:
    schema = _schema()
    config = {
        "model": {"dimension": 8, "heads": 2, "layers": 6, "dropout": 0.1, "uem_samples": 2},
        "inference": {"mc_passes": 2},
    }
    model = WindU6(schema, **config["model"])
    checkpoint = tmp_path / "calibrated.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "schema": schema.to_dict(),
            "config": config,
            "calibration_coefficient": 0.25,
        },
        checkpoint,
    )
    raw_path = tmp_path / "recent.csv"
    _partial_raw().to_csv(raw_path, index=False)
    output = tmp_path / "prediction"

    manifest = predict_day(
        checkpoint,
        raw_path,
        output,
        issue_time="2026-10-10T00:00:00Z",
        station="CNC",
        max_gap_minutes=60,
        mc_passes=2,
        device_name="cpu",
    )

    forecast = pd.read_csv(output / "wind_forecast_20261010.csv")
    assert len(forecast) == 72
    assert {
        "predicted_mean_knots", "data_std_knots", "model_std_knots",
        "total_std_knots", "p05_knots", "p50_knots", "p95_knots",
        "history_available_fraction", "low_coverage_warning",
    }.issubset(forecast.columns)
    assert (output / "repair_predictions_20261009.csv").is_file()
    assert (output / "input_coverage.csv").is_file()
    assert json.loads((output / "prediction_manifest.json").read_text())["forecast_rows"] == 72
    assert manifest["calibrated_checkpoint"] is True
