"""Train the GRU on prebuilt 20-minute windows."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

try:
    from .model import GRURegressor
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.models.gru.model import GRURegressor

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(__file__).resolve().parent
CONFIG_PATH = MODEL_DIR / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    # JSON is a valid YAML subset, so the config stays readable without PyYAML.
    try:
        import yaml
    except ImportError:
        import json
        with path.open("r", encoding="utf-8-sig") as file:
            config = json.load(file)
    else:
        with path.open("r", encoding="utf-8-sig") as file:
            config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid model config: {path}")
    return config

def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"{requested} was requested, but CUDA is not available.")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    args = parser.parse_args()
    config = load_config()
    train_cfg = config["training"]
    feature_order = load_feature_order(ROOT / config["data"]["processed_dir"] / Path(config["data"]["feature_order_file"]))
    if len(feature_order) != int(config["model"]["input_size"]):
        raise ValueError("feature_order length does not match model.input_size.")
    mode_cfg = config["modes"][args.mode]
    seed_everything(int(train_cfg["seed"]))
    device = choose_device(args.device)
    processed = ROOT / config["data"]["processed_dir"]
    train_x, train_y = load_windows(processed / config["data"]["train_file"])
    val_x, val_y = load_windows(processed / config["data"]["validation_file"])
    if train_x.shape[-1] != int(config["model"]["input_size"]):
        raise ValueError("Dataset feature count does not match config model.input_size.")
    if args.mode == "quick":
        train_n = min(len(train_x), int(mode_cfg["max_train_samples"]))
        val_n = min(len(val_x), int(mode_cfg["max_validation_samples"]))
        train_x, train_y = train_x[:train_n], train_y[:train_n]
        val_x, val_y = val_x[:val_n], val_y[:val_n]
    batch_size = int(train_cfg["batch_size"])
    generator = torch.Generator().manual_seed(int(train_cfg["seed"]))
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size,
                              shuffle=True, generator=generator, num_workers=0,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    model_cfg = config["model"]
    model = GRURegressor(input_size=int(model_cfg["input_size"]),
                         hidden_size_1=int(model_cfg["hidden_dimensions"][0]),
                         hidden_size_2=int(model_cfg["hidden_dimensions"][1]),
                         dropout=float(model_cfg["dropout"]),
                         output_size=int(model_cfg["output_size"])).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    scheduler_cfg = train_cfg["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=scheduler_cfg["mode"], patience=int(train_cfg["scheduler_patience"]),
        factor=float(train_cfg["scheduler_factor"]))
    output = ROOT / config["output"]["root"]
    best_path = output / config["output"]["best_model"]
    checkpoint_dir = output / config["output"]["checkpoint_dir"]
    log_path = output / config["output"]["log"]
    best_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    max_epochs = int(mode_cfg["epochs"])
    patience = int(train_cfg["early_stopping_patience"])
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    fields = ["epoch", "train_mse_scaled", "validation_mse_scaled", "learning_rate", "elapsed_seconds"]
    started = time.perf_counter()
    with log_path.open("w", newline="", encoding="utf-8-sig") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, max_epochs + 1):
            model.train()
            train_sum = train_count = 0
            for batch_x, batch_y in tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} train", leave=False):
                batch_x, batch_y = batch_x.to(device, non_blocking=True), batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                count = len(batch_y)
                train_sum += loss.item() * count
                train_count += count
            model.eval()
            val_sum = val_count = 0
            with torch.inference_mode():
                for batch_x, batch_y in tqdm(val_loader, desc=f"Epoch {epoch}/{max_epochs} validation", leave=False):
                    batch_x, batch_y = batch_x.to(device, non_blocking=True), batch_y.to(device, non_blocking=True)
                    val_sum += criterion(model(batch_x), batch_y).item() * len(batch_y)
                    val_count += len(batch_y)
            train_loss, val_loss = train_sum / train_count, val_sum / val_count
            scheduler.step(val_loss)
            lr = float(optimizer.param_groups[0]["lr"])
            elapsed = time.perf_counter() - started
            writer.writerow({"epoch": epoch, "train_mse_scaled": f"{train_loss:.10g}",
                             "validation_mse_scaled": f"{val_loss:.10g}",
                             "learning_rate": f"{lr:.10g}", "elapsed_seconds": f"{elapsed:.3f}"})
            log_file.flush()
            print(f"Epoch {epoch:03d}/{max_epochs} - train MSE: {train_loss:.6f} - validation MSE: {val_loss:.6f} - lr: {lr:.3g}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                            "best_val_loss": best_val_loss, "config": config}, best_path)
            else:
                epochs_without_improvement += 1
            every = int(train_cfg["checkpoint_every_epochs"])
            if epoch % every == 0:
                torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                            "epoch": epoch, "best_val_loss": best_val_loss, "config": config},
                           checkpoint_dir / f"gru_epoch_{epoch:03d}.pt")
            if epochs_without_improvement >= patience:
                print(f"Early stopping: validation loss did not improve for {patience} epochs.")
                break
    print(f"Training complete. Best validation MSE (scaled): {best_val_loss:.6f}")
    print(f"Best model: {best_path}\nTraining log: {log_path}")


if __name__ == "__main__":
    main()


