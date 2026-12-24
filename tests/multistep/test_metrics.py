import numpy as np
import pytest
import torch

from src.multistep.metrics import masked_mse_per_lead, score_by_lead, selection_score


def test_masked_mse_averages_valid_labels_per_lead():
    pred = torch.tensor([[1., 4.], [3., 8.]])
    true = torch.tensor([[0., 2.], [1., 0.]])
    mask = torch.tensor([[True, True], [True, False]])
    got = masked_mse_per_lead(pred, true, mask)
    assert torch.allclose(got, torch.tensor([2.5, 4.]))


def test_band_metrics_and_selection_are_equal_weight():
    true = np.tile(np.arange(1, 73, dtype=float), (2, 1))
    pred = true + 1
    mask = np.ones_like(true, dtype=bool)
    scores = score_by_lead(pred, true, mask)
    assert scores["1-12"]["mae"] == 1
    assert scores["49-72"]["valid_count"] == 48
    assert selection_score(scores) == 1


def test_empty_band_and_nonfinite_prediction_invalidate_metrics():
    true = np.ones((1, 72))
    mask = np.ones_like(true, dtype=bool)
    mask[:, 48:] = False
    with pytest.raises(ValueError, match="empty"):
        score_by_lead(true, true, mask)
    mask[:, 48:] = True
    bad = true.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        score_by_lead(bad, true, mask)


def test_reports_high_wind_mae_bias_and_coverage():
    true = np.tile(np.array([10., 20.] * 36), (1, 1))
    pred = true + 2
    result = score_by_lead(pred, true, np.ones_like(true, dtype=bool))["all"]
    assert result["high_wind_mae"] == 2
    assert result["high_wind_bias"] == 2
    assert result["coverage"] == 1
