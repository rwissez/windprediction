"""Train the FCNN model using the prepared flattened window NPZ files."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

try:
    from .model import FCNN
except ImportError:  # Support `python src/models/fcnn/train.py`.
    from model import FCNN

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    return torch.device(requested)


def load_config(path: Path) -> dict:
    # The project config is YAML-compatible JSON, so no PyYAML dependency is needed.
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} must contain valid JSON-compatible YAML.") from exc


def load_feature_order(path: Path) -> list[str]:
    feature_order = json.loads(path.read_text(encoding="utf-8"))["feature_order"]
    if not isinstance(feature_order, list) or len(feature_order) != 11:
        raise ValueError(f"Expected 11 ordered features in {path}; got {feature_order!r}.")
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    return feature_order


def load_split(path: Path, limit: int | None = None) -> TensorDataset:
    if not path.is_file():
        raise FileNotFoundError(f"Prepared data file not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "X" not in data or "y" not in data:
            raise ValueError(f"{path} must contain X and y arrays.")
        x = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32).reshape(-1)
    if x.ndim != 2 or x.shape[1] != 792 or len(x) != len(y):
        raise ValueError(f"Invalid arrays in {path}: X={x.shape}, y={y.shape}; expected (N,792) and (N,).")
    if limit is not None:
        x, y = x[:limit], y[:limit]
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def mean_epoch_loss(model, loader, loss_fn, device, optimizer=None, description="") -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        progress = tqdm(loader, desc=description, leave=False)
        for features, target in progress:
            features, target = features.to(device), target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = loss_fn(prediction, target)
            if training:
                loss.backward()
                optimizer.step()
            batch_count = len(target)
            total_loss += float(loss.detach().item()) * batch_count
            total_count += batch_count
            progress.set_postfix(loss=f"{total_loss / total_count:.6f}")
    return total_loss / total_count


def save_checkpoint(path: Path, model, optimizer, epoch: int, val_loss: float, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "model_config": config["model"],
        "seed": config["training"]["seed"],
    }, path)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    training_cfg = config["training"]
    mode_cfg = config["modes"][args.mode]
    seed = int(training_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = resolve_device(args.device)
    print(f"Device: {device} | mode: {args.mode}")
    data_dir = ROOT / "data" / "processed"
    feature_order = load_feature_order(data_dir / "feature_order.json")
    if int(config["model"]["input_dim"]) != len(feature_order) * 72:
        raise ValueError("FCNN input_dim must equal 72 times the feature_order length.")
    train_data = load_split(data_dir / "train_windows_20min_flat.npz", mode_cfg["max_train_samples"])
    val_data = load_split(data_dir / "validation_windows_20min_flat.npz", mode_cfg["max_validation_samples"])
    batch_size = int(training_cfg["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              generator=generator, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False,
                            pin_memory=device.type == "cuda")
    model = FCNN(int(config["model"]["input_dim"]), float(config["model"]["dropout"])).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training_cfg["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=int(training_cfg["scheduler_patience"]),
        factor=float(training_cfg["scheduler_factor"]),
    )
    output_models = ROOT / "output" / "models"
    output_logs = ROOT / "output" / "logs"
    output_models.mkdir(parents=True, exist_ok=True)
    output_logs.mkdir(parents=True, exist_ok=True)
    log_path = output_logs / "fcnn_log.csv"
    best_path = output_models / "fcnn_best.pt"
    best_loss = float("inf")
    epochs_without_improvement = 0
    max_epochs = int(mode_cfg["epochs"])
    patience = int(training_cfg["early_stopping_patience"])

    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=("epoch", "train_loss", "val_loss", "lr"))
        writer.writeheader()
        for epoch in range(1, max_epochs + 1):
            train_loss = mean_epoch_loss(model, train_loader, loss_fn, device, optimizer,
                                         description=f"Epoch {epoch}/{max_epochs} train")
            val_loss = mean_epoch_loss(model, val_loader, loss_fn, device,
                                       description=f"Epoch {epoch}/{max_epochs} validation")
            scheduler.step(val_loss)
            learning_rate = float(optimizer.param_groups[0]["lr"])
            writer.writerow({"epoch": epoch, "train_loss": train_loss,
                             "val_loss": val_loss, "lr": learning_rate})
            log_file.flush()
            print(f"Epoch {epoch:03d}/{max_epochs}: train_loss={train_loss:.6f}, "
                  f"val_loss={val_loss:.6f}, lr={learning_rate:.2g}")

            if val_loss < best_loss:
                best_loss = val_loss
                epochs_without_improvement = 0
                save_checkpoint(best_path, model, optimizer, epoch, val_loss, config)
            else:
                epochs_without_improvement += 1
            if epoch % int(training_cfg["checkpoint_interval"]) == 0:
                save_checkpoint(output_models / f"fcnn_checkpoint_epoch{epoch}.pt",
                                model, optimizer, epoch, val_loss, config)
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch}; best validation loss={best_loss:.6f}.")
                break
    print(f"Best model saved to {best_path}")
    print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    main()
