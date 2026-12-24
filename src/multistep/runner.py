"""Shared deterministic search, training, and early-stopping runner."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.models.fcnn.model import FCNN
from src.models.gru.model import GRURegressor
from src.models.lstm.model import LSTMRegressor
from src.models.tcn.model import TCN
from src.models.transformer.model import TransformerRegressor
from .data import fit_scaler, transform_inputs, transform_targets
from .metrics import masked_mse, score_by_lead, selection_score


ROOT = Path(__file__).resolve().parents[2]
SEARCH_SPACE_PATH = Path(__file__).parent / "configs" / "search_spaces.yaml"
MODEL_NAMES = ("fcnn", "gru", "lstm", "tcn", "transformer")


def load_search_space(path=SEARCH_SPACE_PATH):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def generate_candidates(seed=42, path=SEARCH_SPACE_PATH):
    space = load_search_space(path)
    count = int(space["candidate_count"])
    result = {}
    for model_index, name in enumerate(MODEL_NAMES):
        choices = space["models"][name]
        rng = random.Random(seed + model_index * 1009)
        candidates = []
        seen = set()
        attempts = 0
        while len(candidates) < count and attempts < 10000:
            attempts += 1
            config = {key: rng.choice(values) for key, values in choices.items()}
            if name == "transformer" and config["d_model"] % config["nhead"]:
                continue
            fingerprint = json.dumps(config, sort_keys=True)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            config.update({"candidate_id": f"{name}_{len(candidates)+1:02d}", "seed": seed})
            candidates.append(config)
        if len(candidates) != count:
            raise RuntimeError(f"Could not sample {count} unique configurations for {name}")
        result[name] = candidates
    return result


def build_model(model_name, config):
    cfg = dict(config)
    if model_name == "fcnn":
        return FCNN(dropout=float(cfg.get("dropout", .2)), output_size=int(cfg.get("output_size", 1)),
                    hidden_dims=tuple(cfg.get("hidden_dims", (256, 128, 64))))
    if model_name == "gru":
        return GRURegressor(hidden_size_1=int(cfg.get("hidden_size_1", 64)),
                            hidden_size_2=int(cfg.get("hidden_size_2", 32)),
                            dropout=float(cfg.get("dropout", .2)), output_size=int(cfg.get("output_size", 1)))
    if model_name == "lstm":
        return LSTMRegressor(hidden_size_1=int(cfg.get("hidden_size_1", 64)),
                             hidden_size_2=int(cfg.get("hidden_size_2", 32)),
                             dropout=float(cfg.get("dropout", .2)), output_size=int(cfg.get("output_size", 1)))
    if model_name == "tcn":
        return TCN(channels=int(cfg.get("channels", 64)), kernel_size=int(cfg.get("kernel_size", 3)),
                   dilations=tuple(cfg.get("dilations", (1, 2, 4))), dropout=float(cfg.get("dropout", .2)),
                   output_size=int(cfg.get("output_size", 1)))
    if model_name == "transformer":
        return TransformerRegressor(d_model=int(cfg.get("d_model", 64)), nhead=int(cfg.get("nhead", 4)),
                                    num_layers=int(cfg.get("num_layers", 2)),
                                    dim_feedforward=int(cfg.get("dim_feedforward", 128)),
                                    dropout=float(cfg.get("dropout", .1)), output_size=int(cfg.get("output_size", 1)))
    raise ValueError(f"Unknown model {model_name!r}")


def _network_input(model_name, x):
    return x.transpose(1, 2).contiguous() if model_name == "tcn" else x


def _predict(model, model_name, x, device, batch_size=512):
    model.eval()
    preds = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            tx = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=device)
            preds.append(model(_network_input(model_name, tx)).detach().cpu().numpy())
    return np.concatenate(preds) if preds else np.empty((0, 72), np.float32)


def train_candidate(model_name, config, train_batch, earlystop_origins, output_dir,
                    seed=42, max_epochs=100, patience=10, device="cpu", scaler=None):
    """Train one direct model. The API accepts no tuning/test partition by design."""
    from src.multistep.windows import OriginBatch
    if not isinstance(train_batch, OriginBatch) or not isinstance(earlystop_origins, OriginBatch):
        raise TypeError("train_batch and earlystop_origins must be OriginBatch instances")
    if not len(train_batch) or not len(earlystop_origins):
        raise ValueError("training and early-stop batches must be nonempty")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device_obj = torch.device(device)
    scaler = scaler or fit_scaler(train_batch)
    train_x = transform_inputs(train_batch, scaler).X
    val_x = transform_inputs(earlystop_origins, scaler).X
    train_y = transform_targets(train_batch.y_knots, train_batch.target_mask, scaler)
    val_y = transform_targets(earlystop_origins.y_knots, earlystop_origins.target_mask, scaler)
    model_config = dict(config)
    model_config["output_size"] = 72
    model = build_model(model_name, model_config).to(device_obj)
    batch_size = int(config.get("batch_size", 128))
    dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y),
                           torch.from_numpy(train_batch.target_mask.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    lr = float(config.get("learning_rate", 0.001))
    if model_name == "transformer":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(config.get("weight_decay", 1e-5)))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=4, factor=0.5)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "best.pt"
    log_path = out / "training.csv"
    log_fields = ["epoch", "train_masked_mse", "earlystop_selection_score", "earlystop_metrics_json", "learning_rate", "elapsed_seconds"]
    best_score, best_epoch, stale = float("inf"), 0, 0
    started = time.perf_counter()
    with log_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=log_fields); writer.writeheader()
        for epoch in range(1, max_epochs + 1):
            model.train(); loss_total = 0.0; batches = 0
            for bx, by, bm in loader:
                bx, by, bm = bx.to(device_obj), by.to(device_obj), bm.to(device_obj).bool()
                optimizer.zero_grad(set_to_none=True)
                prediction = model(_network_input(model_name, bx))
                loss = masked_mse(prediction, by, bm)
                loss.backward(); optimizer.step()
                loss_total += float(loss.detach().cpu()); batches += 1
            train_loss = loss_total / max(batches, 1)
            val_scaled = _predict(model, model_name, val_x, device_obj)
            val_knots = val_scaled * float(scaler["target_scale"]) + float(scaler["target_mean"])
            metrics = score_by_lead(val_knots, earlystop_origins.y_knots, earlystop_origins.target_mask)
            val_score = selection_score(metrics)
            scheduler.step(val_score)
            elapsed = time.perf_counter() - started
            writer.writerow({"epoch": epoch, "train_masked_mse": f"{train_loss:.10g}",
                             "earlystop_selection_score": f"{val_score:.10g}",
                             "earlystop_metrics_json": json.dumps(metrics, allow_nan=True),
                             "learning_rate": optimizer.param_groups[0]["lr"], "elapsed_seconds": round(elapsed, 3)})
            stream.flush()
            if val_score < best_score:
                best_score, best_epoch, stale = val_score, epoch, 0
                torch.save({"model_state_dict": model.state_dict(), "model_name": model_name,
                            "config": model_config, "scaler": scaler, "epoch": epoch,
                            "earlystop_selection_score": best_score, "seed": seed}, checkpoint_path)
            else:
                stale += 1
            if stale >= patience:
                break
    return {"model": model_name, "candidate_id": config.get("candidate_id", "candidate"),
            "status": "completed", "best_epoch": best_epoch, "best_earlystop_score": best_score,
            "runtime_seconds": time.perf_counter() - started, "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "log": str(log_path), "scaler": scaler}


def evaluate_candidate(model_name, checkpoint_path, batch, device="cpu"):
    """Score a frozen candidate on a named non-test selection batch."""
    from src.multistep.windows import OriginBatch
    if not isinstance(batch, OriginBatch):
        raise TypeError("batch must be an OriginBatch")
    device_obj = torch.device(device)
    checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)
    model = build_model(model_name, checkpoint["config"]).to(device_obj)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    scaler = checkpoint["scaler"]
    x = transform_inputs(batch, scaler).X
    pred_scaled = _predict(model, model_name, x, device_obj)
    pred = pred_scaled * float(scaler["target_scale"]) + float(scaler["target_mean"])
    metrics = score_by_lead(pred, batch.y_knots, batch.target_mask)
    return {"metrics": metrics, "selection_score": selection_score(metrics),
            "prediction_knots": pred}


def model_parameter_count(model_name, config):
    model_config = {**config, "output_size": 72}
    return sum(parameter.numel() for parameter in build_model(model_name, model_config).parameters())


def train_fixed_epochs(model_name, config, train_batch, output_dir, *, epochs, seed=42, device="cuda"):
    """Final refit on the combined 2007-2018 pool with no validation peeking."""
    from src.multistep.windows import OriginBatch
    if not isinstance(train_batch, OriginBatch) or not len(train_batch):
        raise ValueError("train_batch must be a nonempty OriginBatch")
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    device_obj = torch.device(device)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scaler = fit_scaler(train_batch)
    scaler["fit_role"] = "final_train_2007_2018"
    transformed = transform_inputs(train_batch, scaler)
    y = transform_targets(train_batch.y_knots, train_batch.target_mask, scaler)
    model_config = {**config, "output_size": 72}
    model = build_model(model_name, model_config).to(device_obj)
    dataset = TensorDataset(torch.from_numpy(transformed.X), torch.from_numpy(y),
                           torch.from_numpy(train_batch.target_mask.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=int(config.get("batch_size", 128)), shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    lr = float(config.get("learning_rate", 0.001))
    optimizer = (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(config.get("weight_decay", 1e-5)))
                 if model_name == "transformer" else torch.optim.Adam(model.parameters(), lr=lr))
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    checkpoint_path, log_path = out / "final.pt", out / "training.csv"
    start = time.perf_counter()
    with log_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_masked_mse", "elapsed_seconds"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train(); total = 0.0; count = 0
            for bx, by, bm in loader:
                bx, by, bm = bx.to(device_obj), by.to(device_obj), bm.to(device_obj).bool()
                optimizer.zero_grad(set_to_none=True)
                loss = masked_mse(model(_network_input(model_name, bx)), by, bm)
                loss.backward(); optimizer.step()
                total += float(loss.detach().cpu()); count += 1
            writer.writerow({"epoch": epoch, "train_masked_mse": total / max(count, 1),
                             "elapsed_seconds": round(time.perf_counter() - start, 3)})
            stream.flush()
    torch.save({"model_state_dict": model.state_dict(), "model_name": model_name,
                "config": model_config, "scaler": scaler, "epoch": epochs, "seed": seed}, checkpoint_path)
    return {"checkpoint": str(checkpoint_path), "log": str(log_path), "epochs": epochs,
            "runtime_seconds": time.perf_counter() - start, "scaler": scaler,
            "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()}
