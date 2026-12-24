"""Fine-tune an existing Wind-U6 checkpoint on an adaptation corpus."""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train_uncertainty_model import _filter_index_for_usable_history, _loader, _record_epoch
from src.uncertainty.corruption import CorruptionConfig, corrupt_history
from src.uncertainty.dataset import WindDailyDataset, load_daily_index
from src.uncertainty.losses import JointLossConfig, compute_joint_loss
from src.uncertainty.model import WindU6
from src.uncertainty.schema import FeatureSchema
from src.uncertainty.weibull import hurdle_weibull_nll


def _seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def finetune(checkpoint: Path, config_path: Path, data_dir: Path, output_dir: Path,
             *, epochs: int = 12, patience: int = 4, learning_rate: float | None = None,
             batch_size: int | None = None) -> dict:
    checkpoint, config_path, data_dir, output_dir = map(Path, (checkpoint, config_path, data_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"refusing existing output directory: {output_dir}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    seed = int(config["training"].get("seed", 20261007)); _seed(seed)
    # Adaptation data is explicitly included in the training role set. The
    # corpus manifest records whether test_adaptation was enabled.
    train_roles = {"train", "finetune_recent", "test_adaptation"}
    train_index = load_daily_index(data_dir, train_roles)
    valid_index = load_daily_index(data_dir, {"validation"})
    history = pd.read_csv(data_dir / "history_inputs.csv", low_memory=False)
    targets = pd.read_csv(data_dir / "future_targets.csv", low_memory=False)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # Reuse the parent schema exactly; refitting it could reorder fields or
    # change normalization statistics and make checkpoint weights incompatible.
    schema = FeatureSchema(**saved["schema"])
    train_index, train_excluded = _filter_index_for_usable_history(train_index, history, schema.numeric_fields)
    valid_index, valid_excluded = _filter_index_for_usable_history(valid_index, history, schema.numeric_fields)
    train_set = WindDailyDataset(data_dir, schema, train_index, history=history, targets=targets)
    valid_set = WindDailyDataset(data_dir, schema, valid_index, history=history, targets=targets)
    if not len(train_set): raise ValueError("no usable fine-tuning samples")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = WindU6(schema, **config["model"]).to(device)
    model.load_state_dict(saved["model_state"])
    lr = float(learning_rate if learning_rate is not None else config["training"].get("learning_rate", 5e-4) * 0.2)
    bs = int(batch_size if batch_size is not None else config["training"].get("batch_size", 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(config["training"].get("weight_decay", 1e-4)))
    loss_cfg = JointLossConfig(**config["loss"])
    generator = torch.Generator(device=device).manual_seed(seed)
    output_dir.mkdir(parents=True); (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    schema.save(output_dir / "feature_schema.json")
    pd.concat([train_excluded, valid_excluded], ignore_index=True).to_csv(output_dir / "pretraining_exclusions.csv", index=False)
    best = float("inf"); wait = 0; logs: list[dict] = []
    train_loader = _loader(train_set, min(bs, len(train_set)), True)
    valid_loader = _loader(valid_set, min(bs, len(valid_set)), False) if len(valid_set) else []
    for epoch in range(1, epochs + 1):
        model.train(); losses = []
        for batch in train_loader:
            batch = batch.to(device); optimizer.zero_grad(set_to_none=True)
            corr = corrupt_history(batch, CorruptionConfig(), generator)
            out = model(replace(batch, numeric=corr.corrupted_numeric))
            breakdown = compute_joint_loss(out, batch.target, batch.target_mask, batch.target_weight,
                corr.clean_numeric, batch.numeric_mask, corr.repair_mask,
                batch.observed_mask & ~corr.repair_mask, loss_cfg)
            breakdown.total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"].get("gradient_clip", 1.0)))
            optimizer.step(); losses.append(float(breakdown.total.detach().cpu()))
        model.eval(); vals = []
        with torch.no_grad():
            for batch in valid_loader:
                batch = batch.to(device); out = model(batch); w = batch.target_mask.float() * batch.target_weight
                vals.append(float((hurdle_weibull_nll(out.forecast, batch.target) * w).sum().div(w.sum().clamp_min(1)).cpu()))
        val = float(np.mean(vals)) if vals else float(np.mean(losses))
        _record_epoch(logs, output_dir, {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_nll": val})
        if val < best:
            best = val; wait = 0
            torch.save({"model_state": model.state_dict(), "schema": schema.to_dict(), "config": config,
                        "epoch": epoch, "validation_nll": val, "base_checkpoint": str(checkpoint.resolve())}, output_dir / "best.pt")
        else:
            wait += 1
            if wait >= patience: break
    manifest = {"base_checkpoint": str(checkpoint.resolve()), "data_dir": str(data_dir.resolve()),
                "train_samples": len(train_set), "validation_samples": len(valid_set),
                "best_validation_nll": best, "epochs_completed": len(logs), "learning_rate": lr,
                "include_test_adaptation": bool((data_dir / "finetune_corpus_manifest.json").exists() and
                    json.loads((data_dir / "finetune_corpus_manifest.json").read_text()).get("include_base_test", False))}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    print(json.dumps(finetune(args.checkpoint, args.config, args.data_dir, args.output_dir,
                               epochs=args.epochs, patience=args.patience,
                               learning_rate=args.learning_rate, batch_size=args.batch_size),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
