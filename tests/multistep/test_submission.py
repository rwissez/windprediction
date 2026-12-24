from datetime import datetime, timezone, timedelta

import numpy as np
import pytest

from src.multistep.submission import issue_history_times, prepare_issue_features, validate_prediction_values


def test_issue_time_maps_to_exact_last_72_training_grid_rows():
    times = issue_history_times(datetime(2026,10,10,0,0,tzinfo=timezone.utc))
    assert len(times) == 72
    assert times[0].isoformat() == "2026-10-09T00:15:00+00:00"
    assert times[-1].isoformat() == "2026-10-09T23:55:00+00:00"
    assert times[-1] + timedelta(minutes=5) == datetime(2026,10,10,0,0,tzinfo=timezone.utc)


def test_issue_input_accepts_short_internal_gaps_only():
    raw = np.ones((72,6),np.float32)
    raw[:,1] = 180
    raw[20:22,2] = np.nan
    x, stats = prepare_issue_features(raw, issue_history_times(datetime(2026,10,10,0,0,tzinfo=timezone.utc)))
    assert x.shape == (72,11) and np.isfinite(x).all()
    assert stats["interpolated_feature_points"] > 0


def test_stale_edges_long_gaps_and_missing_fraction_block_input():
    times = issue_history_times(datetime(2026,10,10,0,0,tzinfo=timezone.utc))
    raw = np.ones((72,6),np.float32); raw[:,1] = 180
    raw[0,2] = np.nan
    with pytest.raises(ValueError, match="edge"):
        prepare_issue_features(raw,times)
    raw = np.ones((72,6),np.float32); raw[:,1] = 180; raw[10:13,2] = np.nan
    with pytest.raises(ValueError, match="three"):
        prepare_issue_features(raw,times)
    raw = np.ones((72,6),np.float32); raw[:,1] = 180; raw[:20,:] = np.nan
    with pytest.raises(ValueError, match="20%"):
        prepare_issue_features(raw,times)


def test_prediction_validation_requires_72_finite_nonnegative_values():
    validate_prediction_values(np.zeros(72))
    with pytest.raises(ValueError):
        validate_prediction_values(np.full(71,1.0))
    with pytest.raises(ValueError):
        validate_prediction_values(np.full(72,np.nan))
    with pytest.raises(ValueError):
        validate_prediction_values(np.full(72,-1.0))
