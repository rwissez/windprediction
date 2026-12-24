"""Train the Transformer model on the prepared 20-minute windows."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .model import TransformerRegressor
except ImportError:  # Support direct execution: python src/models/transformer/train.py
    from model import TransformerRegressor

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_config() -> dict:
    from yaml_config import load_yaml_config
    return load_yaml_config(CONFIG_PATH)


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def load_npz(path: Path, expected_features: list[str]):
    with np.load(path, allow_pickle=False) as data:
        required = {"X", "y"}
        if not required.issubset(data.files):
            raise ValueError(f"{path} must contain X and y; found {data.files}")
        x = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32).reshape(-1)
        if "feature_names" in data.files:
            names = data["feature_names"].astype(str).tolist()
            if names != expected_features:
                raise ValueError(f"Feature order mismatch in {path}: {names}")
    if x.ndim != 3 or x.shape[1:] != (72, len(expected_features)):
        raise ValueError(f"Unexpected X shape in {path}: {x.shape}")
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid or non-finite samples in {path}")
    return x, y


def make_loader(x, y, batch_size: int, shuffle: bool, device: torch.device, workers: int):
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = criterion(prediction, y)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            count = y.shape[0]
            total_loss += float(loss.detach()) * count
            total_count += count
    return total_loss / max(total_count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    args = parser.parse_args()

    config = load_config()
    mode_cfg = config["modes"][args.mode]
    device = select_device(args.device)
    print(f"Mode: {args.mode}")
    seed = int(config["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    feature_order = json.loads(resolve(config["data"]["feature_order"]).read_text(encoding="utf-8"))["feature_order"]
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    x_train, y_train = load_npz(resolve(config["data"]["train"]), feature_order)
    x_val, y_val = load_npz(resolve(config["data"]["validation"]), feature_order)
    if mode_cfg["max_train_samples"] is not None:
        count = int(mode_cfg["max_train_samples"])
        x_train, y_train = x_train[:count], y_train[:count]
    if mode_cfg["max_validation_samples"] is not None:
        count = int(mode_cfg["max_validation_samples"])
        x_val, y_val = x_val[:count], y_val[:count]
    tc = config["training"]
    train_loader = make_loader(x_train, y_train, int(tc["batch_size"]), True, device, int(tc["num_workers"]))
    val_loader = make_loader(x_val, y_val, int(tc["batch_size"]), False, device, int(tc["num_workers"]))
    model = TransformerRegressor(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(tc["learning_rate"]), weight_decay=float(tc["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    criterion = nn.MSELoss()

    checkpoint_path = resolve(config["outputs"]["checkpoint"])
    log_path = resolve(config["outputs"]["log"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=["epoch", "train_loss", "validation_loss", "learning_rate"])
        writer.writeheader()
        epochs = int(mode_cfg["epochs"])
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss = run_epoch(model, val_loader, criterion, device)
            scheduler.step(val_loss)
            lr = float(optimizer.param_groups[0]["lr"])
            writer.writerow({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss, "learning_rate": lr})
            log_file.flush()
            print(f"epoch={epoch:03d}/{epochs} train_loss={train_loss:.6f} validation_loss={val_loss:.6f} lr={lr:.2g}")
            if val_loss < best_val - float(tc["min_delta"]):
                best_val = val_loss
                best_epoch = epoch
                stale_epochs = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "model_config": config["model"],
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_val,
                    "feature_order": feature_order,
                    "target_mean_knots": json.loads(resolve(config["data"]["scaler"]).read_text(encoding="utf-8"))["target"]["mean_knots"],
                    "target_scale_knots": json.loads(resolve(config["data"]["scaler"]).read_text(encoding="utf-8"))["target"]["scale_knots"],
                }, checkpoint_path)
            else:
                stale_epochs += 1
                if stale_epochs >= int(tc["patience"]):
                    print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                    break
    print(f"Best checkpoint: {checkpoint_path} (epoch {best_epoch}, validation MSE={best_val:.6f})")


if __name__ == "__main__":
    main()
