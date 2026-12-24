"""Bounded CPU plumbing smoke test for all direct 72-step architectures."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .runner import build_model, generate_candidates, train_candidate
from .windows import OriginBatch


def _synthetic_batch(count: int, seed: int) -> OriginBatch:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, 72, 11)).astype(np.float32)
    y = np.maximum(0, rng.normal(8, 2, size=(count, 72))).astype(np.float32)
    mask = np.ones((count, 72), dtype=bool)
    base = datetime(2020, 1, 1, tzinfo=timezone.utc)
    origins = np.asarray([base.isoformat().replace("+00:00", "Z") for _ in range(count)], dtype="U32")
    targets = np.tile(origins[:, None], (1, 72))
    return OriginBatch(x, y, mask, origins, targets, np.ones((count, 72), np.uint8), np.arange(count))


def run_smoke(output_dir: str | Path | None = None) -> dict:
    torch.set_num_threads(2)
    root = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="multistep-smoke-"))
    root.mkdir(parents=True, exist_ok=True)
    configs_a = generate_candidates(42)
    configs_b = generate_candidates(42)
    deterministic = json.dumps(configs_a, sort_keys=True) == json.dumps(configs_b, sort_keys=True)
    if not deterministic:
        raise AssertionError("Fixed-seed candidate generation changed between runs")
    train = _synthetic_batch(16, 11)
    validation = _synthetic_batch(8, 12)
    records = {}
    for name in ("fcnn", "gru", "lstm", "tcn", "transformer"):
        config = {"candidate_id": f"{name}_smoke", "batch_size": 8, "learning_rate": 1e-3,
                  "dropout": 0.0, "hidden_dims": [16, 8], "hidden_size_1": 8, "hidden_size_2": 4,
                  "channels": 8, "kernel_size": 3, "dilations": [1], "d_model": 16,
                  "nhead": 4, "num_layers": 1, "dim_feedforward": 32, "weight_decay": 0.0}
        folder = root / name
        result = train_candidate(name, config, train, validation, folder, seed=42,
                                 max_epochs=1, patience=1, device="cpu")
        checkpoint = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
        model = build_model(name, checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        assert np.isfinite(result["best_earlystop_score"])
        assert Path(result["checkpoint"]).is_file() and Path(result["log"]).is_file()
        with Path(result["log"]).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 1 and float(rows[0]["train_masked_mse"]) >= 0
        records[name] = {"candidate_id": result["candidate_id"], "best_epoch": result["best_epoch"],
                         "score": result["best_earlystop_score"], "runtime_seconds": result["runtime_seconds"],
                         "checkpoint_sha256": result["checkpoint_sha256"], "log_exists": True}
    report = {"schema_version": 1, "smoke_type": "CPU, five architectures, horizon=72, 16 train/8 validation origins, batch=8, one epoch",
              "candidate_generation_deterministic": deterministic, "model_runs": records,
              "status": "passed", "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}
    out_path = root / "smoke_manifest.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["manifest_sha256"] = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return report


if __name__ == "__main__":
    result = run_smoke(Path("output_results") / "smoke")
    print(json.dumps(result, ensure_ascii=False, indent=2))
