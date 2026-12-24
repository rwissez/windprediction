"""Run a rolling LSTM validation over the latest five days in the test split."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.lstm.model import LSTMRegressor  # noqa: E402
from src.models.lstm.train import choose_device, load_config  # noqa: E402


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    denominator = float(np.sum(np.square(actual - actual.mean())))
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "r2": float(1.0 - np.sum(np.square(errors)) / denominator) if denominator else float("nan"),
    }


def load_test(path: Path, feature_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"X", "y_knots", "target_time_utc_epoch_minutes"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        x = np.asarray(archive["X"], dtype=np.float32)
        y = np.asarray(archive["y_knots"], dtype=np.float64).reshape(-1)
        times = np.asarray(archive["target_time_utc_epoch_minutes"], dtype=np.int64).reshape(-1)
    if x.ndim != 3 or x.shape[1:] != (72, feature_count):
        raise ValueError(f"Expected X shape (N, 72, {feature_count}), got {x.shape}.")
    if len(x) != len(y) or len(y) != len(times) or not len(y):
        raise ValueError("X, y_knots, and target timestamps must have matching nonzero lengths.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Test arrays contain non-finite values.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Test target timestamps must be strictly increasing.")
    return x, y, times


def load_scaler(path: Path) -> tuple[float, float, float, float]:
    scaler = json.loads(path.read_text(encoding="utf-8"))
    target = scaler["target"]
    input_sknt = scaler["input"]["sknt"]
    values = (float(target["mean_knots"]), float(target["scale_knots"]),
              float(input_sknt["mean"]), float(input_sknt["scale"]))
    if not np.isfinite(values).all() or values[1] <= 0 or values[3] <= 0:
        raise ValueError(f"Invalid target/input sknt scaler values in {path}.")
    return values


def load_observed_sknt(path: Path) -> dict[int, float]:
    """Load observed target values keyed by UTC Unix minutes for the 24h baseline."""
    values: dict[int, float] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            try:
                timestamp = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                value = float(row["sknt"])
            except (KeyError, ValueError, TypeError):
                continue
            if math.isfinite(value):
                values[int(timestamp.timestamp() // 60)] = value
    return values


def load_model(model_path: Path, model_cfg: dict, device: torch.device) -> LSTMRegressor:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"LSTM checkpoint not found: {model_path}. Place the trained checkpoint there; no model was trained."
        )
    model = LSTMRegressor(
        input_size=int(model_cfg["input_size"]),
        hidden_size_1=int(model_cfg["hidden_dimensions"][0]),
        hidden_size_2=int(model_cfg["hidden_dimensions"][1]),
        dropout=float(model_cfg["dropout"]),
        output_size=int(model_cfg["output_size"]),
    ).to(device)
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model


def rolling_predict(model: LSTMRegressor, x: np.ndarray, times: np.ndarray, indices: np.ndarray,
                    target_mean: float, target_scale: float, input_mean: float,
                    input_scale: float, device: torch.device,
                    covariate_mode: str = "persistence") -> np.ndarray:
    if covariate_mode not in {"observed", "persistence", "climate_mean"}:
        raise ValueError(f"Unsupported covariate mode: {covariate_mode}")
    predictions = np.empty(len(indices), dtype=np.float64)
    window = x[indices[0]].copy()
    persistent_exog = window[-1, 1:7].copy()
    prev_time: int | None = None
    prev_pred_scaled: float | None = None
    with torch.inference_mode():
        for out_i, sample_i in enumerate(indices):
            timestamp = int(times[sample_i])
            if prev_time is not None and timestamp - prev_time == 20:
                # Advance one step, feeding back forecast sknt. For deployment
                # mode, hold all weather covariates at the last issue-time value;
                # only calendar features advance with the target time.
                window[:-1] = window[1:]
                window[-1] = x[sample_i, -1]
                if covariate_mode == "persistence":
                    window[-1, 1:7] = persistent_exog
                elif covariate_mode == "climate_mean":
                    window[-1, 1:7] = 0.0  # standardized training-mean weather
                predicted_knots = prev_pred_scaled * target_scale + target_mean
                window[-1, 0] = (predicted_knots - input_mean) / input_scale
            elif prev_time is not None:
                # Missing/filtered target times break one-step continuity. Restart
                # from the prebuilt historical context at the next valid target.
                window = x[sample_i].copy()
            batch = torch.from_numpy(window[None, ...].copy()).to(device)
            pred_scaled = float(model(batch).detach().cpu().reshape(-1)[0])
            predictions[out_i] = pred_scaled * target_scale + target_mean
            prev_pred_scaled = pred_scaled
            prev_time = timestamp
    return predictions


def write_plot(path: Path, times: np.ndarray, actual: np.ndarray, predicted: np.ndarray) -> None:
    dates = [datetime.fromtimestamp(int(value) * 60, tz=timezone.utc) for value in times]
    actual_plot = np.asarray(actual, dtype=np.float64).copy()
    predicted_plot = np.asarray(predicted, dtype=np.float64).copy()
    gaps = np.flatnonzero(np.diff(times) > 20) + 1
    actual_plot[gaps] = np.nan
    predicted_plot[gaps] = np.nan
    fig, ax = plt.subplots(figsize=(14, 5.5), constrained_layout=True)
    ax.plot(dates, actual_plot, label="Actual", color="#2563eb", linewidth=1.4)
    ax.plot(dates, predicted_plot, label="Rolling prediction", color="#dc2626", linewidth=1.3)
    ax.set_title("LSTM Rolling Validation: Latest 5 Days (UTC; gaps > 20 min broken)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Wind speed (knots)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=timezone.utc))
    fig.autofmt_xdate()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--covariate-mode", choices=("observed", "persistence", "climate_mean"),
                        default="persistence")
    args = parser.parse_args()

    config = load_config()
    processed = ROOT / config["data"]["processed_dir"]
    feature_path = processed / config["data"]["feature_order_file"]
    feature_order = json.loads(feature_path.read_text(encoding="utf-8"))["feature_order"]
    if len(feature_order) != int(config["model"]["input_size"]) or feature_order[0] != "sknt":
        raise ValueError("Expected sknt as the first feature and a feature count matching the model.")

    x, y_knots, times = load_test(processed / config["data"]["test_file"], len(feature_order))
    target_mean, target_scale, input_mean, input_scale = load_scaler(processed / config["data"]["scaler_file"])
    cutoff = int(times[-1]) - 5 * 24 * 60
    indices = np.flatnonzero(times >= cutoff)
    if not len(indices):
        raise ValueError("No test targets fall within the latest five-day interval.")

    device = choose_device(args.device)
    model_path = args.model_path or ROOT / "output/models/lstm_best.pt"
    if args.model_path is None and not model_path.is_file():
        bundled_checkpoint = ROOT / "output_results/output/models/lstm_best.pt"
        if bundled_checkpoint.is_file():
            model_path = bundled_checkpoint
            print(f"Requested checkpoint is absent; using existing trained checkpoint: {model_path}")
    model = load_model(model_path, config["model"], device)
    predicted = rolling_predict(model, x, times, indices, target_mean, target_scale,
                                input_mean, input_scale, device, args.covariate_mode)
    actual = y_knots[indices]
    selected_times = times[indices]
    observed_sknt = load_observed_sknt(processed / "test_20min.csv")
    previous_day = [observed_sknt.get(int(minute) - 24 * 60, float("nan")) for minute in selected_times]
    metrics = regression_metrics(actual, predicted)

    csv_path = (ROOT / "output/validation_recent.csv" if args.covariate_mode == "observed"
                else ROOT / f"output/validation_recent_{args.covariate_mode}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=("time", "true", "pred", "error", "previous_day_same_time"))
        writer.writeheader()
        for minute, true, pred, baseline in zip(selected_times, actual, predicted, previous_day, strict=True):
            timestamp = datetime.fromtimestamp(int(minute) * 60, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            writer.writerow({"time": timestamp, "true": f"{true:.8g}",
                             "pred": f"{pred:.8g}", "error": f"{pred - true:.8g}",
                             "previous_day_same_time": f"{baseline:.8g}" if math.isfinite(baseline) else ""})

    figure_path = ROOT / "output/figures/recent_validation_lstm.png"
    write_plot(figure_path, selected_times, actual, predicted)
    report_name = ("validation_recent.md" if args.covariate_mode == "observed"
                   else f"validation_recent_{args.covariate_mode}.md")
    report_path = ROOT / "reports" / report_name
    report_path.parent.mkdir(parents=True, exist_ok=True)
    gaps = int(np.count_nonzero(np.diff(selected_times) != 20))
    direction = "高于" if predicted.mean() > actual.mean() else "低于"
    report_path.write_text(
        "\n".join([
            "# 最近 5 天 LSTM 滚动预测验证", "",
            f"评估区间（UTC）：{datetime.fromtimestamp(int(selected_times[0]) * 60, timezone.utc).isoformat()} 至 "
            f"{datetime.fromtimestamp(int(selected_times[-1]) * 60, timezone.utc).isoformat()}。",
            f"模型权重：`{model_path.relative_to(ROOT).as_posix()}`。",
            f"有效样本：{len(indices)}；测试窗口过滤造成的非连续时间间隔：{gaps} 处。",
            "连续时间段逐点将预测风速反馈到下一步输入；遇到被过滤的目标时间点时，从下一有效样本的历史窗口重新起步。",
            ("天气协变量使用测试窗口逐步更新的观测值，属于事后协变量口径。" if args.covariate_mode == "observed"
             else "起报后天气协变量固定为起报前最后观测值（持久性假设）；sknt 使用模型递归预测，日历时间特征按目标时间更新。" if args.covariate_mode == "persistence"
             else "起报后天气协变量固定为训练集标准化均值（0）；sknt 使用模型递归预测，日历时间特征按目标时间更新。"), "",
            "## 指标（knots）", "", "|指标|数值|", "|---|---:|",
            f"|MAE|{metrics['mae']:.4f}|", f"|RMSE|{metrics['rmse']:.4f}|", f"|R²|{metrics['r2']:.4f}|", "",
            "## 预测值范围", "", f"预测最小值：{predicted.min():.3f} knots；最大值：{predicted.max():.3f} knots。",
            f"真实值范围：{actual.min():.3f}–{actual.max():.3f} knots。", "",
            "## 与真实值对比", "",
            f"预测均值为 {predicted.mean():.3f} knots，真实均值为 {actual.mean():.3f} knots；预测均值{direction}真实均值。",
            f"模式：`{args.covariate_mode}`。平均绝对误差为 {metrics['mae']:.3f} knots，R² 为 {metrics['r2']:.3f}。逐点结果见 `{csv_path.relative_to(ROOT).as_posix()}`。", "",
        ]), encoding="utf-8")
    start_time = datetime.fromtimestamp(int(selected_times[0]) * 60, timezone.utc).isoformat()
    end_time = datetime.fromtimestamp(int(selected_times[-1]) * 60, timezone.utc).isoformat()
    print(f"Samples: {len(indices)}; time range UTC: {start_time}–{end_time}")
    print(f"MAE={metrics['mae']:.4f} knots, RMSE={metrics['rmse']:.4f} knots, R2={metrics['r2']:.4f}")
    print(f"CSV: {csv_path}\nReport: {report_path}\nFigure: {figure_path}")


if __name__ == "__main__":
    main()
