from __future__ import annotations

import numpy as np
import pandas as pd

from src.uncertainty.atlas import save_calibration_atlas, save_test_comparison_atlas


def _forecast(offset: float) -> pd.DataFrame:
    lead = np.arange(1, 73)
    truth = 5.0 + np.sin(lead / 8.0)
    pred = truth + offset
    return pd.DataFrame(
        {
            "issue_time_utc": "2025-01-01T00:00:00Z",
            "target_time_utc": [f"t{i}" for i in lead],
            "lead": lead,
            "true_wind_knots": truth,
            "target_valid": True,
            "predicted_mean_knots": pred,
            "p05_knots": pred - 1.5,
            "p95_knots": pred + 1.5,
            "confidence_within_1kn": np.clip(0.75 - abs(offset) * 0.1, 0, 1),
            "data_std_knots": 0.8,
            "model_std_knots": 0.4,
            "total_std_knots": 0.9,
        }
    )


def test_test_atlas_writes_metrics_tables_and_figures(tmp_path):
    metrics = save_test_comparison_atlas(_forecast(0.8), _forecast(0.3), tmp_path)

    assert set(metrics.model) == {"before_calibration", "after_calibration"}
    assert (tmp_path / "test_before_after_metrics.csv").is_file()
    assert (tmp_path / "test_reliability_before_after.csv").is_file()
    assert (tmp_path / "test_metrics_before_after.png").is_file()
    assert (tmp_path / "test_reliability_before_after.png").is_file()
    assert (tmp_path / "test_fit_before_after.png").is_file()
    assert (tmp_path / "test_lead_band_before_after.png").is_file()


def test_calibration_atlas_writes_candidate_and_epoch_artifacts(tmp_path):
    reliability = {
        "count": [10, 10],
        "average_confidence": [0.25, 0.75],
        "accuracy": [0.2, 0.8],
    }
    manifest = {
        "base_metrics": {"ece": 0.12, "rece": 0.03, "mae": 1.4, "crps": 0.9, "width90": 4.2, "coverage90": 0.82, "reliability": reliability},
        "best_coefficient": 0.4,
        "select_metrics": {"ece": 0.05, "rece": 0.01, "mae": 1.41, "crps": 0.88, "width90": 4.4, "coverage90": 0.89, "reliability": reliability},
        "audit_metrics": {"ece": 0.06, "rece": 0.02, "mae": 1.45, "crps": 0.92, "width90": 4.5, "coverage90": 0.88, "reliability": reliability},
        "candidates": [
            {"coefficient": 0.0, "eligible": True, "metrics": {"ece": 0.12, "rece": 0.03, "mae": 1.4, "crps": 0.9, "width90": 4.2, "coverage90": 0.82}},
            {"coefficient": 0.4, "eligible": True, "metrics": {"ece": 0.05, "rece": 0.01, "mae": 1.41, "crps": 0.88, "width90": 4.4, "coverage90": 0.89}},
        ],
    }
    epochs = pd.DataFrame(
        {
            "coefficient": [0.4, 0.4],
            "epoch": [1, 2],
            "nll": [1.2, 1.0],
            "soft_ece": [0.15, 0.1],
            "mean_confidence": [0.7, 0.68],
            "objective": [1.3, 1.1],
        }
    )

    save_calibration_atlas(manifest, epochs, tmp_path)

    assert (tmp_path / "calibration_candidates.csv").is_file()
    assert (tmp_path / "calibration_candidate_metrics.png").is_file()
    assert (tmp_path / "calibration_epoch_curves.png").is_file()
    assert (tmp_path / "calibration_reliability_before_after.png").is_file()
    assert (tmp_path / "calibration_metrics_before_after.png").is_file()
