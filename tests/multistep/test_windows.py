import numpy as np

from src.multistep.windows import build_origins


def make_data(n=180):
    raw = np.ones((n, 6), dtype=np.float32)
    raw[:, 0] = np.arange(n, dtype=np.float32)
    raw[:, 1] = 180.0
    weather = np.ones((n, 7), dtype=np.float32)
    weather[:, 0] = np.arange(n, dtype=np.float32)
    direction = np.deg2rad(raw[:, 1])
    weather[:, 1] = np.sin(direction)
    weather[:, 2] = np.cos(direction)
    time_features = np.zeros((n, 4), dtype=np.float32)
    times = np.arange(n, dtype=np.int64) * 20 + 1_000_000
    return {"raw": raw, "weather": weather, "time_features": time_features,
            "epoch_minutes": times, "source_labels": np.full(n, "raw_20min", dtype="U24")}


def test_builds_exact_history_and_72_future_rows():
    batch = build_origins(make_data(), 72, 72, origin_indices=[72])
    assert batch.X.shape == (1, 72, 11)
    assert batch.y_knots.shape == (1, 72)
    assert batch.target_mask.all()
    assert batch.X[0, 0, 0] == 0
    assert batch.X[0, -1, 0] == 71
    assert batch.y_knots[0, 0] == 72
    assert batch.y_knots[0, -1] == 143


def test_future_missing_labels_are_masked_not_used_for_origin_eligibility():
    data = make_data()
    data["raw"][80:100, 0] = np.nan
    data["weather"][80:100, 0] = np.nan
    batch = build_origins(data, 72, 72, origin_indices=[72])
    assert len(batch.X) == 1
    assert not batch.target_mask[0, 8:28].any()
    assert batch.target_mask[0].sum() == 52


def test_rejects_irregular_time_and_input_gaps():
    data = make_data()
    data["epoch_minutes"][40:] += 1
    assert len(build_origins(data, 72, 72, origin_indices=[72])) == 0

    data = make_data()
    data["raw"][20:23, 2] = np.nan
    data["weather"][20:23, 3] = np.nan
    assert len(build_origins(data, 72, 72, origin_indices=[72])) == 0


def test_short_internal_input_gap_is_interpolated():
    data = make_data()
    data["raw"][20:22, 2] = np.nan
    data["weather"][20:22, 3] = np.nan
    batch = build_origins(data, 72, 72, origin_indices=[72])
    assert len(batch.X) == 1
    assert np.isfinite(batch.X).all()


def test_excludes_all_missing_future_targets_and_edges():
    data = make_data()
    data["raw"][72:144, 0] = np.nan
    data["weather"][72:144, 0] = np.nan
    assert len(build_origins(data, 72, 72, origin_indices=[72])) == 0

    data = make_data()
    data["raw"][0, 2] = np.nan
    data["weather"][0, 3] = np.nan
    assert len(build_origins(data, 72, 72, origin_indices=[72])) == 0
