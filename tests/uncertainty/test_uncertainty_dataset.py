import numpy as np
import pandas as pd
import pytest
import torch

from src.uncertainty.dataset import WindDailyDataset, collate_wind_batches, load_daily_index
from src.uncertainty.schema import FeatureSchema


def _write_tables(root, missing=False):
    sid = "AAA_20200102T000000Z"
    times = pd.date_range("2020-01-01 00:15", periods=72, freq="20min", tz="UTC")
    history = pd.DataFrame({
        "sample_id": sid, "station": "AAA", "issue_time_utc": "2020-01-02T00:00:00Z",
        "history_time_utc": times.astype(str), "history_index": np.arange(1, 73),
        "tmpf": np.nan if missing else np.arange(72, dtype=float),
        "tmpf__source": "missing" if missing else "observed", "skyc1": "CLR", "metar": "AAA WIND",
        "drct": np.nan if missing else np.where(np.arange(72)%2==0,350.0,10.0),
        "drct__source":"missing" if missing else "observed",
        "year": times.year, "month": times.month, "day": times.day, "day_of_year": times.dayofyear,
        "month_sin": 0.0, "month_cos": 1.0, "day_of_year_sin": 0.0,
        "day_of_year_cos": 1.0, "time_of_day_sin": 0.0, "time_of_day_cos": 1.0,
    })
    future = pd.date_range("2020-01-02 00:15", periods=72, freq="20min", tz="UTC")
    targets = pd.DataFrame({"sample_id": sid, "target_time_utc": future.astype(str), "lead": np.arange(1,73),
                            "wind_speed_knots": np.arange(72), "target_weight": 1.0,
                            "year": future.year, "month": future.month, "day": future.day,
                            "day_of_year": future.dayofyear, "month_sin":0.0,"month_cos":1.0,
                            "day_of_year_sin":0.0,"day_of_year_cos":1.0,"time_of_day_sin":0.0,"time_of_day_cos":1.0})
    daily = pd.DataFrame({"sample_id":[sid], "issue_time_utc":["2020-01-02T00:00:00Z"],
                          "eligible":[True], "partition":["development"], "development_role":["train"]})
    history.to_csv(root/"history_inputs.csv", index=False)
    targets.to_csv(root/"future_targets.csv", index=False)
    daily.to_csv(root/"daily_samples.csv", index=False)
    return history, sid


def test_daily_dataset_builds_ordered_72_point_tensors(tmp_path):
    history, sid = _write_tables(tmp_path)
    schema = FeatureSchema.fit(history, {sid})
    index = load_daily_index(tmp_path, roles={"train"})
    item = WindDailyDataset(tmp_path, schema, index)[0]
    assert item.numeric.shape == (1,72,2)
    assert schema.circular_fields == ["drct"]
    assert item.circular.shape == (1,72,2)
    assert torch.isfinite(item.circular).all()
    assert item.target.shape == (1,72)
    assert item.target[0, -1] == 71
    assert item.observed_mask.all()
    assert item.calendar_history.shape[-1] == item.calendar_future.shape[-1]
    assert collate_wind_batches([item, item]).numeric.shape == (2,72,2)


def test_daily_dataset_rejects_all_missing_history(tmp_path):
    history, sid = _write_tables(tmp_path, missing=True)
    schema = FeatureSchema.fit(history.assign(tmpf=1.0), {sid})
    ds = WindDailyDataset(tmp_path, schema, load_daily_index(tmp_path))
    with pytest.raises(ValueError, match="all history fields are missing"):
        ds[0]


def test_daily_dataset_reuses_preloaded_tables_and_cached_sample(tmp_path):
    history, sid = _write_tables(tmp_path)
    targets = pd.read_csv(tmp_path / "future_targets.csv", low_memory=False)
    schema = FeatureSchema.fit(history, {sid})
    index = load_daily_index(tmp_path)

    ds = WindDailyDataset(
        tmp_path,
        schema,
        index,
        history=history,
        targets=targets,
    )

    assert ds.history is history
    assert ds.targets is targets
    assert len(ds._history_positions[sid]) == 72
    assert len(ds._target_positions[sid]) == 72
    first = ds[0]
    assert ds[0] is first
