"""Create report-ready static figures for five-model 24-hour evaluation."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("fcnn", "gru", "lstm", "tcn", "transformer")
BANDS = ("1-12", "13-24", "25-48", "49-72")


def read_csv_or_skip(path: str | Path):
    path = Path(path)
    if not path.exists():
        print(f"skip figure: missing input file {path}")
        return None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_figure(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", format="png")
    plt.close(fig)


def _finite_metrics(rows, model, lead="1"):
    selected = [r for r in rows if r["model"] == model and r["forecast_type"] == "direct72" and r["lead_band"] == lead]
    return selected[0] if selected else None


def _prediction_rows(path):
    return read_csv_or_skip(path)


def _compute_first_lead_metrics(prediction_rows):
    result = {}
    for model in MODELS:
        rows = [r for r in prediction_rows if r["model"] == model and r["lead"] == "1" and r["valid_target"].lower() == "true"]
        if not rows:
            continue
        actual = np.asarray([float(r["true_knots"]) for r in rows])
        predicted = np.asarray([float(r["predicted_knots"]) for r in rows])
        error = predicted - actual
        denom = np.square(actual - actual.mean()).sum()
        result[model] = {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
                         "r2": float(1 - np.square(error).sum() / denom) if denom else float("nan"),
                         "count": len(actual)}
    return result


def _metrics_bar(first_lead, out):
    if not first_lead:
        print("skip figure: no direct-model lead-1 metrics")
        return None
    names = [name for name in MODELS if name in first_lead]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, key, title, unit in zip(axes, ("mae", "rmse", "r2"),
                                    ("MAE", "RMSE", "R-squared"), ("knots", "knots", "unitless")):
        values = [first_lead[name][key] for name in names]
        bars = ax.bar(names, values, color="#3977a8")
        ax.set_title(title); ax.set_ylabel(unit); ax.tick_params(axis="x", rotation=25)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("One-Step Test Metrics (Daily Issue-Time Origins)")
    fig.tight_layout()
    save_figure(fig, out / "five_model_one_step_metrics.png")


def _lead_compare(metric_rows, out):
    if not metric_rows:
        print("skip figure: missing multistep metrics")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    styles = {"fcnn": "o-", "gru": "s-", "lstm": "^-", "tcn": "D-", "transformer": "P-"}
    for ax, forecast_type, title in zip(axes, ("direct72", "recursive_legacy"),
                                       ("Direct 72-Step Models", "Legacy Recursive Baselines")):
        for model in MODELS:
            chosen = [r for r in metric_rows if r["forecast_type"] == forecast_type and r["model"] == model and r["lead_band"] in BANDS]
            if len(chosen) != len(BANDS):
                continue
            chosen.sort(key=lambda row: BANDS.index(row["lead_band"]))
            ax.plot(BANDS, [float(r["mae"]) for r in chosen], styles[model], label=model.upper(), linewidth=1.8)
        ax.set_title(title); ax.set_xlabel("Lead band (20-minute steps)"); ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("MAE (knots)")
    fig.suptitle("24-Hour Forecast Error by Lead Time — 1,092 Shared Test Origins")
    fig.tight_layout()
    save_figure(fig, out / "five_model_multistep_lead_comparison.png")


def _best_selection(selection):
    return min(selection["selected"].items(), key=lambda item: float(item[1]["score"]))


def _loss_curve(model, selected, out):
    log_path = Path(selected["checkpoint_path"]).parent / "training.csv"
    rows = read_csv_or_skip(log_path)
    if not rows:
        return None
    epochs = [int(row["epoch"]) for row in rows]
    train = [float(row["train_masked_mse"]) for row in rows]
    val = [float(row["earlystop_selection_score"]) for row in rows]
    best_epoch = int(selected["best_epoch"])
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(epochs, train, "o-", label="Training masked MSE", color="#3977a8")
    axes[0].set_ylabel("Scaled target²"); axes[0].legend(); axes[0].grid(alpha=.25)
    axes[1].plot(epochs, val, "o--", label="Early-stop four-band MAE score", color="#d66b2c")
    axes[1].axvline(best_epoch, color="black", linestyle=":", label=f"Best epoch {best_epoch}")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MAE (knots)"); axes[1].legend(); axes[1].grid(alpha=.25)
    fig.suptitle(f"{model.upper()} Candidate Training History")
    fig.tight_layout()
    save_figure(fig, out / "best_model_training_history.png")


def _best_prediction_rows(prediction_rows, model):
    rows = [r for r in prediction_rows if r["model"] == model and r["valid_target"].lower() == "true"]
    rows.sort(key=lambda row: (row["target_time_utc"], int(row["lead"])))
    return rows


def _test_fit_and_errors(rows, model, out):
    if not rows:
        print(f"skip figures: no valid test prediction rows for {model}")
        return
    recent = rows[-500:]
    x, actual, predicted = [], [], []
    previous = None
    for row in recent:
        stamp = datetime.fromisoformat(row["target_time_utc"].replace("Z", "+00:00"))
        if previous is not None and stamp - previous != timedelta(minutes=20):
            x.append(stamp - timedelta(minutes=10)); actual.append(np.nan); predicted.append(np.nan)
        x.append(stamp); actual.append(float(row["true_knots"])); predicted.append(float(row["predicted_knots"]))
        previous = stamp
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(x, actual, label="Actual", linewidth=1.2, color="#222222")
    ax.plot(x, predicted, label=f"{model.upper()} forecast", linewidth=1.2, color="#d66b2c")
    ax.set_title(f"{model.upper()}: Test Forecast vs Actual (Last 500 Valid Targets)")
    ax.set_xlabel("Target time (UTC)"); ax.set_ylabel("Wind speed (knots)"); ax.legend(); ax.grid(alpha=.25)
    fig.autofmt_xdate(); fig.tight_layout(); save_figure(fig, out / "best_model_test_fit.png")

    actual_all = np.asarray([float(row["true_knots"]) for row in rows])
    predicted_all = np.asarray([float(row["predicted_knots"]) for row in rows])
    error = predicted_all - actual_all
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(error, bins=50, color="#3977a8", alpha=.85)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"{model.upper()} Test Residual Distribution (All Leads, n={len(error):,})")
    ax.set_xlabel("Residual: forecast − actual (knots)"); ax.set_ylabel("Count"); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); save_figure(fig, out / "best_model_residual_hist.png")

    stride = max(1, len(actual_all) // 10000)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(actual_all[::stride], error[::stride], s=9, alpha=.28, color="#3977a8", edgecolors="none")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"{model.upper()} Test Error vs Actual (n={len(error):,})")
    ax.set_xlabel("Actual wind speed (knots)"); ax.set_ylabel("Forecast − actual (knots)"); ax.grid(alpha=.2)
    fig.tight_layout(); save_figure(fig, out / "best_model_error_scatter.png")


def generate_figures(root: str | Path = ROOT) -> list[Path]:
    root = Path(root)
    out = root / "output" / "figures" / "multistep"
    out.mkdir(parents=True, exist_ok=True)
    prediction_path = root / "output_results" / "output" / "predictions" / "all_models_test_predictions.csv"
    metric_path = root / "output_results" / "output" / "metrics" / "all_models_tuned_metrics.csv"
    selection_path = root / "output_results" / "manifests" / "selection_manifest.json"
    predictions = _prediction_rows(prediction_path)
    metrics = read_csv_or_skip(metric_path)
    if predictions:
        _metrics_bar(_compute_first_lead_metrics(predictions), out)
    if metrics:
        _lead_compare(metrics, out)
    if not selection_path.exists():
        print(f"skip figure: missing selection manifest {selection_path}")
    else:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        name, selected = _best_selection(selection)
        _loss_curve(name, selected, out)
        if predictions:
            _test_fit_and_errors(_best_prediction_rows(predictions, name), name, out)
    return sorted(out.glob("*.png"))


if __name__ == "__main__":
    for figure in generate_figures():
        print(figure)
