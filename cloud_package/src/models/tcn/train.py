"""Train the TCN on the prepared 20-minute windows."""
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
from tqdm.auto import tqdm

try:
    from .model import TCN
except ImportError:  # Support running this file directly.
    from model import TCN

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 10


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def load_dataset(path: Path, limit: int | None = None) -> TensorDataset:
    with np.load(path, allow_pickle=False) as data:
        if "X" not in data or "y" not in data:
            raise ValueError(f"{path} must contain X and y arrays")
        x = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32).reshape(-1)
    if x.ndim != 3 or x.shape[1:] != (11, 72) or len(x) != len(y):
        raise ValueError(f"Unexpected dataset shapes: X={x.shape}, y={y.shape}")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Non-finite values found in {path}")
    if limit is not None:
        x, y = x[:limit], y[:limit]
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def load_config(path: Path) -> dict:
    from yaml_config import load_yaml_config
    return load_yaml_config(path)


def save_checkpoint(path: Path, model: TCN, epoch: int, val_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, path)


def train(device: torch.device, mode: str) -> Path:
    config = load_config(Path(__file__).resolve().with_name("config.yaml"))
    mode_cfg = config["modes"][mode]
    feature_path = ROOT / "data/processed/feature_order.json"
    feature_order = json.loads(feature_path.read_text(encoding="utf-8"))["feature_order"]
    if not isinstance(feature_order, list) or len(feature_order) != 11:
        raise ValueError(f"Expected 11 ordered features in {feature_path}; got {feature_order!r}.")
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    train_data = load_dataset(ROOT / "data/processed/train_windows_20min_tcn.npz", mode_cfg["max_train_samples"])
    val_data = load_dataset(ROOT / "data/processed/validation_windows_20min_tcn.npz", mode_cfg["max_validation_samples"])
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True,
                              generator=generator, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda")

    model = TCN().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    model_dir = ROOT / "output" / "models"
    log_path = ROOT / "output" / "logs" / "tcn_log.csv"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = ROOT / "output" / "models" / "tcn_best.pt"
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    epochs = int(mode_cfg["epochs"])
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            train_sum = 0.0
            train_count = 0
            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} train", leave=False)
            for xb, yb in progress:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                train_sum += loss.item() * len(xb)
                train_count += len(xb)
                progress.set_postfix(loss=f"{loss.item():.5f}")
            train_loss = train_sum / train_count

            model.eval()
            val_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for xb, yb in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} validation", leave=False):
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    val_sum += criterion(model(xb), yb).item() * len(xb)
                    val_count += len(xb)
            val_loss = val_sum / val_count
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]["lr"]
            writer.writerow({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": current_lr})
            log_file.flush()
            print(f"Epoch {epoch:03d}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}, lr={current_lr:.3g}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                save_checkpoint(best_path, model, epoch, val_loss)
            else:
                epochs_without_improvement += 1
            if epoch % 10 == 0:
                save_checkpoint(model_dir / f"tcn_checkpoint_epoch{epoch}.pt", model, epoch, val_loss)
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after {epoch} epochs; best validation loss={best_val_loss:.6f}")
                break
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device such as cuda:0")
    args = parser.parse_args()
    device = select_device(args.device)
    print(f"Using device: {device}")
    print(f"Mode: {args.mode}")
    path = train(device, args.mode)
    print(f"Best model saved to {path}")


if __name__ == "__main__":
    main()
