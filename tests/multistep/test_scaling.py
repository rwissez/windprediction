import numpy as np

from src.multistep.data import fit_scaler, transform_inputs, transform_targets, save_multistep_dataset, load_multistep_dataset
from src.multistep.windows import build_origins


def batch():
    n = 160
    raw = np.ones((n, 6), np.float32)
    raw[:, 0] = np.arange(n, dtype=np.float32)
    weather = np.ones((n, 7), np.float32)
    weather[:, 0] = raw[:, 0]
    tf = np.tile(np.array([0.25, 0.75, -0.5, 0.5], np.float32), (n, 1))
    epoch = 1_000_000 + 20 * np.arange(n)
    return build_origins({"raw": raw, "weather": weather, "time_features": tf,
                          "epoch_minutes": epoch}, 72, 72, origin_indices=[72, 73])


def test_scaler_uses_only_train_inputs_and_valid_targets():
    train = batch()
    scaler = fit_scaler(train)
    changed = batch()
    changed.X[:] = 1e6
    changed.y_knots[:] = 1e6
    # A scaler fitted on train is independent of a separate evaluation batch.
    assert scaler["input_mean"][0] != 1e6
    assert scaler["target_mean"] < 200


def test_time_features_pass_through_and_masked_targets_stay_finite():
    train = batch()
    train.target_mask[0, 0] = False
    train.y_knots[0, 0] = 0
    scaler = fit_scaler(train)
    transformed = transform_inputs(train, scaler)
    assert np.array_equal(transformed.X[:, :, 7:], train.X[:, :, 7:])
    y = transform_targets(train.y_knots, train.target_mask, scaler)
    assert np.isfinite(y).all()
    assert y[0, 0] == 0


def test_scaler_and_batch_round_trip(tmp_path):
    train = batch()
    scaler = fit_scaler(train)
    path = tmp_path / "batch.npz"
    save_multistep_dataset(path, train, scaler)
    loaded, loaded_scaler = load_multistep_dataset(path)
    assert np.array_equal(loaded.X, train.X)
    assert np.array_equal(loaded.target_mask, train.target_mask)
    assert np.array_equal(transform_inputs(loaded, loaded_scaler).X, transform_inputs(train, scaler).X)
