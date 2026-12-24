"""Create assignment figures from saved training, metric, and prediction CSVs.

Run from the project root with ``python src/visualize_results.py``. This script
only reads existing result files; it never trains or evaluates a model.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS = ("fcnn", "lstm", "gru", "tcn", "transformer")
PREDICTION_MODELS = ("fcnn", "lstm", "gru", "tcn", "transformer")


def _find_file(kind: str, model: str) -> Path | None:
    """Prefer the full results snapshot, falling back to the working output tree."""
    suffix = "log" if kind == "logs" else kind
    filename = f"{model}_{suffix}.csv"
    candidates = [
        PROJECT_ROOT / "output_results" / "output" / kind / filename,
        PROJECT_ROOT / "output_results" / kind / filename,
        PROJECT_ROOT / "output" / kind / filename,
    ]
    return next((path for path in candidates if path.is_file()), None)


def _read(kind: str, model: str, required: bool = False) -> pd.DataFrame | None:
    path = _find_file(kind, model)
    if path is None:
        if required:
            print(f"跳过：缺少 {kind} 文件（{model}）：{model}_{kind}.csv")
        return None
    try:
        frame = pd.read_csv(path)
        frame.attrs["source_path"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        return frame
    except (OSError, pd.errors.ParserError, UnicodeError) as exc:
        print(f"跳过：无法读取 {path.relative_to(PROJECT_ROOT)}：{exc}")
        return None


def _save(fig: plt.Figure, name: str) -> None:
    out = PROJECT_ROOT / "output" / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存：{out.relative_to(PROJECT_ROOT)}")


def _has_columns(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> bool:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        print(f"跳过：{label} 缺少列 {', '.join(missing)}")
        return False
    return True


def _loss_columns(frame: pd.DataFrame) -> tuple[str, str, str] | None:
    """Support both requested column names and the project's scaled-MSE logs."""
    aliases = {
        "train_loss": ("train_mse_scaled",),
        "val_loss": ("validation_mse_scaled",),
        "lr": ("learning_rate",),
    }
    for standard, alternatives in aliases.items():
        if standard not in frame.columns:
            for alias in alternatives:
                if alias in frame.columns:
                    frame[standard] = frame[alias]
                    break
    pairs = (
        ("train_loss", "val_loss", "lr"),
        ("train_mse_scaled", "validation_mse_scaled", "learning_rate"),
    )
    for train_col, val_col, lr_col in pairs:
        if {"epoch", train_col, val_col}.issubset(frame.columns):
            return train_col, val_col, lr_col
    print("跳过：日志缺少 epoch/train_loss/val_loss（或项目使用的 scaled-MSE 列）")
    return None


def plot_loss_curves() -> None:
    data: dict[str, tuple[pd.DataFrame, str, str]] = {}
    for model in MODELS:
        frame = _read("logs", model, required=True)
        if frame is None:
            continue
        columns = _loss_columns(frame)
        if columns is not None:
            data[model] = (frame, columns[0], columns[1])
    if not data:
        print("跳过 loss_curve_all.png：没有可用训练日志")
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for index, (model, (frame, train_col, val_col)) in enumerate(data.items()):
        color = colors[index % len(colors)]
        epochs = pd.to_numeric(frame["epoch"], errors="coerce")
        train = pd.to_numeric(frame[train_col], errors="coerce")
        val = pd.to_numeric(frame[val_col], errors="coerce")
        valid_train = epochs.notna() & train.notna()
        valid_val = epochs.notna() & val.notna()
        if valid_train.any():
            ax.plot(epochs[valid_train], train[valid_train], color=color,
                    linestyle="-", label=f"{model.upper()} train")
        if valid_val.any():
            ax.plot(epochs[valid_val], val[valid_val], color=color,
                    linestyle="--", label=f"{model.upper()} validation")
            best_idx = val[valid_val].idxmin()
            ax.scatter(epochs.loc[best_idx], val.loc[best_idx], color=color,
                       marker="o", s=30, zorder=3)
            ax.annotate(f"{model.upper()} best: {val.loc[best_idx]:.4g}",
                        (epochs.loc[best_idx], val.loc[best_idx]),
                        xytext=(5, 5), textcoords="offset points", fontsize=8,
                        color=color)
    ax.set(title="Training and Validation Loss", xlabel="Epoch", ylabel="Loss")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    _save(fig, "loss_curve_all.png")


def _test_predictions(model: str) -> pd.DataFrame | None:
    frame = _read("predictions", model, required=True)
    if frame is None:
        return None
    column_aliases = {
        "time": ("target_time_utc_epoch_minutes",),
        "true": ("actual_sknt_knots",),
        "pred": ("predicted_sknt_knots",),
    }
    for standard, aliases in column_aliases.items():
        if standard not in frame.columns:
            for alias in aliases:
                if alias in frame.columns:
                    frame[standard] = frame[alias]
                    break
    if not _has_columns(frame, ("time", "true", "pred"), f"{model} 预测"):
        return None
    if "split" in frame.columns:
        frame = frame.loc[frame["split"].astype(str).str.lower() == "test"].copy()
    else:
        # FCNN prediction export contains all splits but omits the split column.
        all_times = _utc_times(frame["time"])
        test_mask = (all_times >= pd.Timestamp("2023-01-01", tz="UTC")) & (
            all_times < pd.Timestamp("2026-10-03", tz="UTC"))
        frame = frame.loc[test_mask].copy()
    if frame.empty:
        print(f"跳过：{model} 预测文件中没有测试集记录")
        return None
    frame = frame.copy()
    frame["time"] = _utc_times(frame["time"])
    frame["true"] = pd.to_numeric(frame["true"], errors="coerce")
    frame["pred"] = pd.to_numeric(frame["pred"], errors="coerce")
    frame = frame.dropna(subset=["time", "true", "pred"]).sort_values("time", kind="stable")
    if frame.empty:
        print(f"跳过：{model} 测试集没有有效数值")
        return None
    return frame


def _utc_times(values: pd.Series) -> pd.Series:
    """Normalize ISO timestamps and Transformer Unix-minute timestamps to UTC."""
    numeric = pd.to_numeric(values, errors="coerce")
    numeric_mask = numeric.notna()
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    if (~numeric_mask).any():
        parsed.loc[~numeric_mask] = pd.to_datetime(values.loc[~numeric_mask], errors="coerce", utc=True)
    if numeric_mask.any():
        parsed.loc[numeric_mask] = pd.to_datetime(numeric.loc[numeric_mask], unit="m",
                                                   origin="unix", errors="coerce", utc=True)
    return parsed


def _break_time_gaps(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Insert NaN rows before gaps longer than the 20-minute cadence."""
    frame = frame.sort_values("time", kind="stable").reset_index(drop=True)
    gap_before = frame["time"].diff() > pd.Timedelta(minutes=20)
    if not gap_before.any():
        return frame
    pieces = []
    for index, row in frame.iterrows():
        if index and gap_before.iloc[index]:
            pieces.append({"time": row["time"], **{column: float("nan") for column in columns}})
        pieces.append(row.to_dict())
    return pd.DataFrame(pieces)


def _data_source_label(frames: dict[str, pd.DataFrame]) -> str:
    paths = sorted({frame.attrs.get("source_path", "unknown") for frame in frames.values()})
    common = "output_results/output"
    if paths and all(path.startswith(common + "/") for path in paths):
        return common
    return ", ".join(paths)


def plot_lstm_fit() -> None:
    frame = _test_predictions("lstm")
    if frame is None:
        print("跳过 test_fit_lstm.png：LSTM 测试预测不可用")
        return
    source_path = frame.attrs.get("source_path", "results")
    source = "output_results/output" if source_path.startswith("output_results/output/") else source_path
    frame = _break_time_gaps(frame.tail(500).copy(), ("true", "pred"))
    fig, ax = plt.subplots(figsize=(12, 5))
    x = frame["time"]
    ax.plot(x, frame["true"], label="True", linewidth=1.4)
    ax.plot(x, frame["pred"], label="LSTM prediction", linewidth=1.2)
    ax.set(title=f"LSTM Test Set: True vs Predicted (Last 500; full; {source})",
           xlabel="Time (UTC)", ylabel="Value (knots)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, "test_fit_lstm.png")


def plot_all_fits() -> None:
    frames = {model: frame for model in PREDICTION_MODELS
              if (frame := _test_predictions(model)) is not None}
    if not frames:
        print("跳过 test_fit_all.png：没有可用测试预测")
        return
    # Align by timestamp when possible, and ensure all lines share true values.
    merged: pd.DataFrame | None = None
    for model, frame in frames.items():
        part = frame[["time", "true", "pred"]].copy()
        part = part.rename(columns={"pred": model})
        if merged is None:
            merged = part.rename(columns={"true": "true"})
        else:
            # Retain each model's available test timestamps; the wide table is
            # aligned by time, so models without a value at a timestamp show a gap.
            merged = merged.merge(part, on="time", how="outer", suffixes=("", f"_{model}"))
            if f"true_{model}" in merged.columns:
                merged["true"] = merged["true"].fillna(merged[f"true_{model}"])
                merged = merged.drop(columns=[f"true_{model}"])
    if merged is None:
        return
    merged = merged.sort_values("time", kind="stable")
    if merged.empty:
        print("跳过 test_fit_all.png：四个模型没有对齐的测试时间点")
        return
    fig, ax = plt.subplots(figsize=(14, 6))
    columns = ["true", *[m for m in PREDICTION_MODELS if m in merged.columns]]
    merged = _break_time_gaps(merged, tuple(columns))
    x = merged["time"]
    ax.plot(x, merged["true"], label="True", color="black", linewidth=1.5)
    for model in PREDICTION_MODELS:
        ax.plot(x, merged[model], label=f"{model.upper()} prediction", linewidth=1)
    ax.set(title=f"Test Set Predictions by Model (full; {_data_source_label(frames)})",
           xlabel="Time (UTC)", ylabel="Value (knots)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, "test_fit_all.png")


def _test_metrics(model: str) -> pd.Series | None:
    frame = _read("metrics", model, required=True)
    if frame is None:
        return None
    split_col = "split" if "split" in frame.columns else "dataset" if "dataset" in frame.columns else None
    # Normalize the project's alternate metric headers.
    metric_aliases = {
        "mae": ("mae_knots",), "rmse": ("rmse_knots",),
        "r2": ("r2_score",), "split": ("dataset",),
    }
    for standard, aliases in metric_aliases.items():
        if standard not in frame.columns:
            for alias in aliases:
                if alias in frame.columns:
                    frame[standard] = frame[alias]
                    break
    if "split" in frame.columns:
        split_col = "split"
    else:
        split_col = "dataset" if "dataset" in frame.columns else None
    if split_col is None or not _has_columns(frame, (split_col, "mae", "rmse", "r2"), f"{model} 指标"):
        return None
    test = frame.loc[frame[split_col].astype(str).str.lower() == "test"]
    if test.empty:
        print(f"跳过：{model} 指标文件中没有 test 行")
        return None
    row = test.iloc[0].copy()
    row["_source_path"] = frame.attrs.get("source_path", "unknown")
    row["_mode"] = str(row.get("mode", "unknown")).lower()
    predictions = _test_predictions(model)
    prediction_samples = len(predictions) if predictions is not None else float("nan")
    samples = pd.to_numeric(row.get("samples", prediction_samples), errors="coerce")
    if pd.isna(samples):
        samples = prediction_samples
    row["samples"] = samples
    if row["_mode"] == "unknown" and samples == 75608:
        row["_mode"] = "full"
    return row


def plot_metrics() -> None:
    metrics = {model: row for model in MODELS
               if (row := _test_metrics(model)) is not None}
    if len(metrics) != len(MODELS):
        print("跳过 metrics_bar.png：五个模型的测试指标必须全部可用")
        return
    samples = {int(pd.to_numeric(row.get("samples", -1), errors="coerce")) for row in metrics.values()}
    modes = {str(row.get("_mode", "unknown")).lower().split(" ")[0] for row in metrics.values()}
    if samples != {75608} or any(mode not in {"full", "full("} for mode in modes):
        print(f"跳过 metrics_bar.png：需统一 full/75,608 测试样本；实际 samples={samples}, modes={modes}")
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    names = list(metrics)
    labels = [name.upper() for name in names]
    for ax, key, title in zip(axes, ("mae", "rmse", "r2"),
                              ("Test MAE", "Test RMSE", "Test R²")):
        values = [pd.to_numeric(metrics[name][key], errors="coerce") for name in names]
        ax.bar(labels, values, color=plt.rcParams["axes.prop_cycle"].by_key()["color"][:len(names)])
        ax.set_title(title)
        ax.set_ylabel(key.upper())
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=25)
    source = _data_source_label({name: frame for name in names
                                 if (frame := _read("metrics", name)) is not None})
    fig.suptitle(f"Test Metrics by Model (full; 75,608 samples; source: {source})", fontsize=10)
    fig.tight_layout()
    _save(fig, "metrics_bar.png")


def plot_residuals() -> None:
    frame = _test_predictions("lstm")
    if frame is None:
        print("跳过 residual_hist.png：LSTM 测试预测不可用")
        return
    residuals = frame["pred"] - frame["true"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=50, edgecolor="white", alpha=0.85)
    ax.set(title="LSTM Test Residual Distribution", xlabel="Residual (Predicted - True)",
           ylabel="Frequency")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, "residual_hist.png")


def plot_error_scatter() -> None:
    frame = _test_predictions("lstm")
    if frame is None:
        print("跳过 error_scatter.png：LSTM 测试预测不可用")
        return
    error = frame["pred"] - frame["true"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(frame["true"], error, s=10, alpha=0.35)
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set(title="LSTM Test Error vs True Value", xlabel="True Value",
           ylabel="Error (Predicted - True)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save(fig, "error_scatter.png")


def main() -> None:
    # Avoid noisy warnings when a system has no CJK font; chart text is English.
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
    plot_loss_curves()
    plot_lstm_fit()
    plot_all_fits()
    plot_metrics()
    plot_residuals()
    plot_error_scatter()


if __name__ == "__main__":
    main()
