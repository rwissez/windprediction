"""Masked direct multi-step losses and horizon-stratified scores."""
from __future__ import annotations

import numpy as np
import torch


DEFAULT_LEAD_BANDS = {"1-12": (1, 12), "13-24": (13, 24), "25-48": (25, 48), "49-72": (49, 72)}


def masked_mse_per_lead(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape != target.shape or pred.shape != mask.shape or pred.ndim != 2:
        raise ValueError("pred, target, and mask must share shape (batch, horizon)")
    valid = mask.bool()
    if not torch.isfinite(pred[valid]).all() or not torch.isfinite(target[valid]).all():
        raise ValueError("Valid targets and predictions must be finite")
    count = valid.sum(dim=0)
    sq = torch.where(valid, (pred - target).square(), torch.zeros_like(pred))
    means = sq.sum(dim=0) / count.clamp_min(1)
    return torch.where(count > 0, means, torch.full_like(means, float("nan")))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    by_lead = masked_mse_per_lead(pred, target, mask)
    valid_leads = torch.isfinite(by_lead)
    if not valid_leads.any():
        raise ValueError("Batch contains no valid target labels")
    return by_lead[valid_leads].mean()


def _metric_slice(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, total: int) -> dict:
    y, p = true[mask], pred[mask]
    if not len(y):
        raise ValueError("Cannot score an empty lead band")
    error = p - y
    ss_tot = np.square(y - y.mean()).sum()
    r2 = 1.0 - float(np.square(error).sum() / ss_tot) if ss_tot > 0 else float("nan")
    high = y > 15.0
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "r2": r2, "bias": float(error.mean()), "valid_count": int(len(y)),
            "coverage": float(len(y) / total), "high_wind_count": int(high.sum()),
            "high_wind_mae": float(np.abs(error[high]).mean()) if high.any() else float("nan"),
            "high_wind_bias": float(error[high].mean()) if high.any() else float("nan")}


def score_by_lead(pred, true, mask, lead_bands=None) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if pred.ndim != 2 or pred.shape != true.shape or pred.shape != mask.shape:
        raise ValueError("pred, true, and mask must share shape (origins, horizon)")
    if not np.isfinite(pred).all():
        raise ValueError("Predictions must all be finite")
    if not np.isfinite(true[mask]).all():
        raise ValueError("Valid targets must be finite")
    bands = lead_bands or DEFAULT_LEAD_BANDS
    results = {}
    results["all"] = _metric_slice(pred, true, mask, mask.size)
    for name, (start, end) in bands.items():
        if start < 1 or end > pred.shape[1] or start > end:
            raise ValueError(f"Invalid 1-based lead band {name}: {(start, end)}")
        band_mask = mask[:, start - 1:end]
        results[name] = _metric_slice(pred[:, start - 1:end], true[:, start - 1:end],
                                      band_mask, band_mask.size)
    return results


def selection_score(metrics: dict) -> float:
    names = tuple(DEFAULT_LEAD_BANDS)
    absent = [name for name in names if name not in metrics]
    if absent:
        raise ValueError(f"Missing required lead bands: {absent}")
    values = [float(metrics[name]["mae"]) for name in names]
    if not np.isfinite(values).all():
        raise ValueError("All four lead-band MAEs must be finite")
    return float(np.mean(values))
