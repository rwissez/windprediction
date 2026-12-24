"""Train the LSTM on prebuilt 20-minute windows."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

try:  # Supports both `python -m src.models.lstm.train` and direct execution.
    from .model import LSTMRegressor
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.models.lstm.model import LSTMRegressor


ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(__file__).resolve().parent
CONFIG_PATH = MODEL_DIR / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    from src.models.yaml_config import load_yaml_config
    return load_yaml_config(path)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_windows(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if not path.exists():
        raise FileNotFoundError(f"Window data not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "X" not in archive or "y" not in archive:
            raise ValueError(f"{path} must contain X and y arrays.")
        x = np.asarray(archive["X"], dtype=np.float32)
        y = np.asarray(archive["y"], dtype=np.float32).reshape(-1)
    if x.ndim != 3 or x.shape[1:] != (72, 11):
        raise ValueError(f"{path}: expected X shape (N, 72, 11), got {x.shape}.")
    if len(x) != len(y) or not len(y):
        raise ValueError(f"{path}: X and y must have matching, nonzero sample counts.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{path}: found NaN or infinite values.")
    return torch.from_numpy(x), torch.from_numpy(y)


def load_feature_order(path: Path) -> list[str]:
    feature_order = json.loads(path.read_text(encoding="utf-8"))["feature_order"]
    if not isinstance(feature_order, list) or len(feature_order) != 11:
        raise ValueError(f"Expected 11 ordered features in {path}; got {feature_order!r}.")
    print(f"Feature order ({len(feature_order)}): {feature_order}")
    return feature_order


def save_checkpoint(path: Path, epoch: int, model: nn.Module, optimizer: torch.optim.Optimizer,
                    best_val_loss: float, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "config": config,
    }, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    args = parser.parse_args()

    config = load_config()
    train_cfg = config["training"]
    mode_cfg = config["modes"][args.mode]
    seed_everything(int(train_cfg["seed"]))
    device = choose_device(args.device)
    processed = ROOT / config["data"]["processed_dir"]
    feature_order = load_feature_order(processed / config["data"]["feature_order_file"])
    if len(feature_order) != int(config["model"]["input_size"]):
        raise ValueError("feature_order length does not match model.input_size.")
    train_x, train_y = load_windows(processed / config["data"]["train_file"])
    val_x, val_y = load_windows(processed / config["data"]["validation_file"])
    if train_x.shape[-1] != int(config["model"]["input_size"]):
        raise ValueError("Dataset feature count does not match config model.input_size.")

    if args.mode == "quick":
        train_count = min(len(train_x), int(mode_cfg["max_train_samples"]))
        val_count = min(len(val_x), int(mode_cfg["max_validation_samples"]))
        train_x, train_y = train_x[:train_count], train_y[:train_count]
        val_x, val_y = val_x[:val_count], val_y[:val_count]
    batch_size = int(train_cfg["batch_size"])
    generator = torch.Generator().manual_seed(int(train_cfg["seed"]))
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size,
                              shuffle=True, generator=generator, num_workers=0,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    model_cfg = config["model"]
    model = LSTMRegressor(
        input_size=int(model_cfg["input_size"]),
        hidden_size_1=int(model_cfg["hidden_dimensions"][0]),
        hidden_size_2=int(model_cfg["hidden_dimensions"][1]),
        dropout=float(model_cfg["dropout"]),
        output_size=int(model_cfg["output_size"]),
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=int(train_cfg["scheduler_patience"]),
        factor=float(train_cfg["scheduler_factor"]),
    )

    output = ROOT / config["output"]["root"]
    best_path = output / config["output"]["best_model"]
    checkpoint_dir = output / config["output"]["checkpoint_dir"]
    log_path = output / config["output"]["log"]
    best_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    max_epochs = min(int(train_cfg["epochs"]), int(mode_cfg["epochs"]))
    patience = int(train_cfg["early_stopping_patience"])
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    log_fields = ["epoch", "train_mse_scaled", "validation_mse_scaled", "learning_rate", "elapsed_seconds"]
    import time
    started = time.perf_counter()
    with log_path.open("w", newline="", encoding="utf-8-sig") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=log_fields)
        writer.writeheader()
        for epoch in range(1, max_epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_sample_count = 0
            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} train", leave=False)
            for batch_x, batch_y in progress:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(batch_x)
                loss = criterion(prediction, batch_y)
                loss.backward()
                optimizer.step()
                count = len(batch_y)
                train_loss_sum += loss.item() * count
                train_sample_count += count
                progress.set_postfix(mse=f"{loss.item():.5f}")
            train_loss = train_loss_sum / train_sample_count

            model.eval()
            val_loss_sum = 0.0
            val_sample_count = 0
            with torch.inference_mode():
                for batch_x, batch_y in tqdm(val_loader, desc=f"Epoch {epoch}/{max_epochs} validation", leave=False):
                    batch_x = batch_x.to(device, non_blocking=True)
                    batch_y = batch_y.to(device, non_blocking=True)
                    loss = criterion(model(batch_x), batch_y)
                    count = len(batch_y)
                    val_loss_sum += loss.item() * count
                    val_sample_count += count
            val_loss = val_loss_sum / val_sample_count
            scheduler.step(val_loss)
            current_lr = float(optimizer.param_groups[0]["lr"])
            elapsed = time.perf_counter() - started
            writer.writerow({"epoch": epoch, "train_mse_scaled": f"{train_loss:.10g}",
                             "validation_mse_scaled": f"{val_loss:.10g}",
                             "learning_rate": f"{current_lr:.10g}", "elapsed_seconds": f"{elapsed:.3f}"})
            log_file.flush()
            print(f"Epoch {epoch:03d}/{max_epochs} - train MSE: {train_loss:.6f} - "
                  f"validation MSE: {val_loss:.6f} - lr: {current_lr:.3g}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                            "best_val_loss": best_val_loss, "config": config}, best_path)
            else:
                epochs_without_improvement += 1

            if epoch % int(train_cfg["checkpoint_every_epochs"]) == 0:
                save_checkpoint(checkpoint_dir / f"lstm_epoch_{epoch:03d}.pt", epoch,
                                model, optimizer, best_val_loss, config)
            if epochs_without_improvement >= patience:
                print(f"Early stopping: validation loss did not improve for {patience} epochs.")
                break

    print(f"Training complete. Best validation MSE (scaled): {best_val_loss:.6f}")
    print(f"Best model: {best_path}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()
