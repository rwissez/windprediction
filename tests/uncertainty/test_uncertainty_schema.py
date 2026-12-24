from pathlib import Path

import pandas as pd
import pytest

from src.uncertainty.schema import FeatureSchema


def _history():
    return pd.DataFrame({
        "sample_id": ["train", "train", "test"],
        "tmpf": [10.0, 14.0, 1000.0],
        "tmpf__source": ["observed"] * 3,
        "skyc1": ["CLR", "BKN", "OVC"],
        "metar": ["A B", "A C", "SECRET"],
    })


def test_schema_is_fit_on_training_ids_only_and_round_trips(tmp_path: Path):
    schema = FeatureSchema.fit(_history(), {"train"})
    assert schema.numeric_center["tmpf"] == 12.0
    assert schema.numeric_scale["tmpf"] == 2.0
    assert schema.category_id("skyc1", "OVC") == 1
    assert schema.token_id("SECRET") == 1
    path = tmp_path / "schema.json"
    schema.save(path)
    assert FeatureSchema.load(path).to_dict() == schema.to_dict()


def test_schema_rejects_missing_training_ids():
    with pytest.raises(ValueError, match="training sample"):
        FeatureSchema.fit(_history(), {"absent"})
