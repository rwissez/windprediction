from src.multistep.runner import build_model, generate_candidates, train_candidate
from src.multistep.manifest import build_selection_manifest, validate_selection_manifest


def test_search_configs_are_deterministic_and_transformer_dimensions_legal():
    first = generate_candidates(seed=42)
    second = generate_candidates(seed=42)
    assert first == second
    assert all(len(first[name]) == 8 for name in ("fcnn", "gru", "lstm", "tcn", "transformer"))
    assert all(c["d_model"] % c["nhead"] == 0 for c in first["transformer"])


def test_model_factory_output_contract():
    import torch
    for name in ("fcnn", "gru", "lstm", "tcn", "transformer"):
        model = build_model(name, {"output_size": 72, "hidden_size_1": 8, "hidden_size_2": 4,
                                   "channels": 8, "d_model": 16, "nhead": 4,
                                   "num_layers": 1, "dim_feedforward": 32})
        x = torch.randn(2, 72, 11)
        if name == "tcn":
            x = x.transpose(1, 2)
        assert model(x).shape == (2, 72)


def test_selection_manifest_requires_lineage_and_test_blind_flag():
    models = ("fcnn", "gru", "lstm", "tcn", "transformer")
    candidate = {"candidate_id":"c01", "config":{}, "status":"completed", "selection_score":1.0,
        "band_metrics":{}, "valid_label_counts":{}, "best_epoch":1, "runtime_seconds":1.0,
        "checkpoint_path":"best.pt", "checkpoint_sha256":"checkpoint", "optimizer":"Adam",
        "earlystop_score":1.0, "log_path":"training.csv", "log_sha256":"log", "parameter_count":10}
    candidates = {name:[dict(candidate, candidate_id=f"{name}_{i:02d}") for i in range(1,9)] for name in models}
    selected = {name:{"candidate_id":f"{name}_01", "config":{}, "score":1.0, "tie_break":"lowest MAE",
        "optimizer":"Adam", "checkpoint_path":"best.pt", "checkpoint_sha256":"checkpoint"} for name in models}
    manifest = build_selection_manifest(experiment_id="smoke", selected=selected, candidates=candidates,
        code_snapshot_sha256="code", data_manifest_sha256="data", origin_manifest_sha256="origins",
        search_space_sha256="space", issue_time_utc="2026-10-10T00:00:00Z")
    assert validate_selection_manifest(manifest)
    bad = dict(manifest)
    bad["test_metrics_loaded"] = True
    try:
        validate_selection_manifest(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("selection manifest must remain test-blind")
    incomplete = {**manifest, "candidates":dict(manifest["candidates"])}
    incomplete["candidates"] = {**incomplete["candidates"], "fcnn":[{}]}
    try:
        validate_selection_manifest(incomplete)
    except ValueError as exc:
        assert "eight" in str(exc) or "missing fields" in str(exc)
    else:
        raise AssertionError("incomplete candidate lineage must be rejected")
import numpy as np

from src.multistep.runner import train_candidate
from src.multistep.windows import OriginBatch


def make_batch(n, start):
    rng = np.random.default_rng(start)
    x = rng.normal(size=(n, 72, 11)).astype(np.float32)
    y = np.maximum(0, rng.normal(8, 2, size=(n, 72))).astype(np.float32)
    mask = np.ones_like(y, dtype=bool)
    origins = np.asarray([f"2020-01-{i+1:02d}T00:15:00Z" for i in range(n)], dtype="U32")
    targets = np.tile(origins[:, None], (1, 72))
    return OriginBatch(x, y, mask, origins, targets, np.ones((n,72), np.uint8), np.arange(n))


def test_tiny_training_writes_checkpoint_log_and_finite_score(tmp_path):
    result = train_candidate("fcnn", {"candidate_id":"smoke", "hidden_dims":[16,8], "dropout":0.0,
        "batch_size":8, "learning_rate":0.001}, make_batch(16, 1), make_batch(8, 2),
        tmp_path, seed=42, max_epochs=1, patience=1, device="cpu")
    assert result["status"] == "completed"
    assert result["best_epoch"] == 1
    assert result["best_earlystop_score"] >= 0
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "training.csv").is_file()
import numpy as np

from src.multistep.runner import train_fixed_epochs
from src.multistep.windows import OriginBatch


def test_final_refit_uses_fixed_epoch_count_and_saves_final_scaler(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(8,72,11)).astype(np.float32)
    y = np.full((8,72),7,dtype=np.float32)
    mask = np.ones_like(y,dtype=bool)
    times = np.asarray([f"2010-01-{i+1:02d}T00:15:00Z" for i in range(8)],dtype="U32")
    batch = OriginBatch(x,y,mask,times,np.tile(times[:,None],(1,72)),np.ones_like(y,dtype=np.uint8),np.arange(8))
    result = train_fixed_epochs("fcnn", {"hidden_dims":[8],"dropout":0.0,"batch_size":8}, batch,
                               tmp_path, epochs=1, seed=42, device="cpu")
    assert result["epochs"] == 1
    assert result["scaler"]["fit_role"] == "final_train_2007_2018"
    assert (tmp_path / "final.pt").exists()
    assert (tmp_path / "training.csv").exists()
