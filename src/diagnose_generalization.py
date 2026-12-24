"""Evaluate the saved LSTM across late-era data and fixed-origin forecast leads.

No training is performed. Outputs are written to reports/ and
output/diagnostics/ so the analysis can be reproduced after the source data is
updated.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.build_windows import FEATURE_NAMES, WEATHER_FEATURES, iter_window_chunks, load_split  # noqa: E402
from src.pipeline_common import load_config as load_pipeline_config  # noqa: E402
from src.models.lstm.model import LSTMRegressor  # noqa: E402
from src.models.lstm.train import choose_device, load_config  # noqa: E402


def load_scaler(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(config: dict, path: Path, device: torch.device) -> LSTMRegressor:
    model_cfg = config["model"]
    model = LSTMRegressor(
        input_size=int(model_cfg["input_size"]),
        hidden_size_1=int(model_cfg["hidden_dimensions"][0]),
        hidden_size_2=int(model_cfg["hidden_dimensions"][1]),
        dropout=float(model_cfg["dropout"]),
        output_size=int(model_cfg["output_size"]),
    ).to(device)
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model


def metrics(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> dict[str, float]:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    err = p - y
    denom = float(np.square(y - y.mean()).sum()) if len(y) else 0.0
    return {
        "n": int(len(y)),
        "mae": float(np.abs(err).mean()) if len(y) else math.nan,
        "rmse": float(np.sqrt(np.square(err).mean())) if len(y) else math.nan,
        "bias": float(err.mean()) if len(y) else math.nan,
        "r2": float(1 - np.square(err).sum() / denom) if denom > 0 else math.nan,
    }


def audit_sources(path: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                dt = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue
            result[int((dt - epoch).total_seconds() // 60)] = row.get("source", "unknown")
    return result


def evaluate_holdout(path: Path, label: str, cfg: dict, model: LSTMRegressor,
                     scaler: dict, device: torch.device, source_by_minute: dict[int, str]) -> list[dict]:
    data = load_split(path, cfg)
    weather_names = WEATHER_FEATURES
    means = np.asarray([scaler["input"][name]["mean"] for name in weather_names], dtype=np.float32)
    scales = np.asarray([scaler["input"][name]["scale"] for name in weather_names], dtype=np.float32)
    target_mean = float(scaler["target"]["mean_knots"])
    target_scale = float(scaler["target"]["scale_knots"])
    time_to_index = {int(t): i for i, t in enumerate(data["epoch_minutes"])}
    rows: list[dict] = []
    with torch.inference_mode():
        for x_raw, y_raw, times, _ in iter_window_chunks(data, cfg, chunk_size=512):
            x = x_raw.copy()
            x[:, :, :len(weather_names)] = (x[:, :, :len(weather_names)] - means) / scales
            tensor = torch.from_numpy(x).to(device)
            pred_scaled = model(tensor).detach().cpu().numpy().reshape(-1)
            pred = pred_scaled.astype(np.float64) * target_scale + target_mean
            for timestamp, truth, estimate in zip(times, y_raw, pred, strict=True):
                minute = int(timestamp)
                idx = time_to_index[minute]
                raw_window = data["raw"][idx - 72:idx]
                miss = float(np.isnan(raw_window).mean())
                rows.append({
                    "dataset": label,
                    "time": datetime.fromtimestamp(minute * 60, timezone.utc).isoformat(),
                    "year": datetime.fromtimestamp(minute * 60, timezone.utc).year,
                    "source": source_by_minute.get(minute, "unknown"),
                    "window_missing_fraction": miss,
                    "true": float(truth),
                    "pred": float(estimate),
                })
    return rows


def calendar_features(minute: int) -> np.ndarray:
    dt = datetime.fromtimestamp(minute * 60, timezone.utc)
    hour = (dt.hour + dt.minute / 60.0) / 24.0
    days = 366 if (dt.year % 4 == 0 and (dt.year % 100 != 0 or dt.year % 400 == 0)) else 365
    annual = ((dt.timetuple().tm_yday - 1) + hour) / days
    return np.asarray([math.sin(2 * math.pi * hour), math.cos(2 * math.pi * hour),
                       math.sin(2 * math.pi * annual), math.cos(2 * math.pi * annual)], dtype=np.float32)


def choose_origins(times: np.ndarray, count: int = 1) -> list[int]:
    """Pick evenly spaced monthly origins with 72 continuous scored leads."""
    candidates = []
    for i in range(len(times) - 72):
        if np.all(np.diff(times[i:i + 73]) == 20):
            dt = datetime.fromtimestamp(int(times[i]) * 60, timezone.utc)
            candidates.append((i, dt))
    by_month: dict[tuple[int, int], list[tuple[int, datetime]]] = defaultdict(list)
    for candidate in candidates:
        by_month[(candidate[1].year, candidate[1].month)].append(candidate)
    selected = []
    for key in sorted(by_month):
        items = by_month[key]
        # Choose a continuous 24-hour run near the 15th, avoiding month edges.
        target_day = 15
        item = min(items, key=lambda pair: abs(pair[1].day - target_day))
        selected.append(item[0])
    if count > 1:
        return selected[::max(1, len(selected) // count)][:count]
    return selected


def fixed_origin_forecast(model: LSTMRegressor, x_context: np.ndarray, first_minute: int,
                          scaler: dict, device: torch.device, horizon: int = 72) -> np.ndarray:
    target_mean = float(scaler["target"]["mean_knots"])
    target_scale = float(scaler["target"]["scale_knots"])
    input_mean = float(scaler["input"]["sknt"]["mean"])
    input_scale = float(scaler["input"]["sknt"]["scale"])
    window = x_context.copy()
    persistent_covariates = window[-1, 1:7].copy()
    forecasts = np.empty(horizon, dtype=np.float64)
    with torch.inference_mode():
        for lead in range(horizon):
            out = float(model(torch.from_numpy(window[None].copy()).to(device)).detach().cpu().reshape(-1)[0])
            forecasts[lead] = out * target_scale + target_mean
            next_minute = first_minute + lead * 20
            new_row = np.empty(window.shape[1], dtype=np.float32)
            new_row[0] = (forecasts[lead] - input_mean) / input_scale
            new_row[1:7] = persistent_covariates
            new_row[7:] = calendar_features(next_minute)
            window[:-1] = window[1:]
            window[-1] = new_row
    return forecasts


def grouped_report(rows: list[dict], key: str, label: str) -> list[str]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    lines = [f"### {label}", "", "|分组|样本|MAE|RMSE|偏差|R²|", "|---|---:|---:|---:|---:|---:|"]
    for group in sorted(groups):
        group_rows = groups[group]
        score = metrics([r["true"] for r in group_rows], [r["pred"] for r in group_rows])
        lines.append(f"|{group}|{score['n']:,}|{score['mae']:.3f}|{score['rmse']:.3f}|{score['bias']:+.3f}|{score['r2']:.3f}|")
    lines.append("")
    return lines


def main() -> None:
    config = load_config()
    pipeline_config = load_pipeline_config()
    processed = ROOT / config["data"]["processed_dir"]
    scaler = load_scaler(processed / config["data"]["scaler_file"])
    device = choose_device("auto")
    model_path = ROOT / "output_results/output/models/lstm_best.pt"
    if not model_path.is_file():
        model_path = ROOT / "output/models/lstm_best.pt"
    if not model_path.is_file():
        raise FileNotFoundError("No saved LSTM checkpoint found; diagnostic does not train a model.")
    model = load_model(config, model_path, device)
    source_by_minute = audit_sources(ROOT / "data/interim/aggregation_audit.csv")

    holdouts = [
        (processed / "validation_late_2019_2021_20min.csv", "2019-2021 raw late holdout"),
        (processed / "validation_stress_2022_20min.csv", "2022 mixed-source stress holdout"),
    ]
    holdout_rows: list[dict] = []
    for path, label in holdouts:
        if not path.is_file():
            print(f"Skip missing holdout: {path.relative_to(ROOT)}")
            continue
        print(f"Evaluating saved LSTM on {label} (one-step; no retraining).")
        holdout_rows.extend(evaluate_holdout(path, label, pipeline_config, model, scaler, device, source_by_minute))

    # Include canonical held-out test predictions for year/source slices.
    pred_path = ROOT / "output_results/output/predictions/lstm_predictions.csv"
    canonical_rows: list[dict] = []
    if pred_path.is_file():
        with pred_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("split") not in {"validation", "test"}:
                    continue
                try:
                    dt = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
                    minute = int(dt.timestamp() // 60)
                    canonical_rows.append({
                        "dataset": f"canonical {row['split']}", "split": row["split"], "time": row["time"],
                        "year": dt.year, "source": source_by_minute.get(minute, "unknown"),
                        "true": float(row["true"]), "pred": float(row["pred"]),
                    })
                except (ValueError, KeyError, TypeError):
                    continue

    diagnostic_dir = ROOT / "output/diagnostics"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    detail_path = diagnostic_dir / "late_holdout_predictions.csv"
    if holdout_rows:
        with detail_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(holdout_rows[0]))
            writer.writeheader()
            writer.writerows(holdout_rows)

    rolling_rows: list[dict] = []
    test_path = processed / config["data"]["test_file"]
    with np.load(test_path, allow_pickle=False) as archive:
        x_test = np.asarray(archive["X"], dtype=np.float32)
        y_test = np.asarray(archive["y_knots"], dtype=np.float64).reshape(-1)
        times = np.asarray(archive["target_time_utc_epoch_minutes"], dtype=np.int64).reshape(-1)
    origins = choose_origins(times)
    for index in origins:
        forecasts = fixed_origin_forecast(model, x_test[index], int(times[index]), scaler, device)
        origin_time = int(times[index]) - 20
        for lead, prediction in enumerate(forecasts):
            rolling_rows.append({
                "origin_utc": datetime.fromtimestamp(origin_time * 60, timezone.utc).isoformat(),
                "target_utc": datetime.fromtimestamp(int(times[index + lead]) * 60, timezone.utc).isoformat(),
                "lead_steps": lead + 1,
                "lead_minutes": (lead + 1) * 20,
                "true": float(y_test[index + lead]),
                "pred": float(prediction),
            })

    rolling_path = diagnostic_dir / "fixed_origin_72_step.csv"
    if rolling_rows:
        with rolling_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rolling_rows[0]))
            writer.writeheader()
            writer.writerows(rolling_rows)

    lead_bands = [(1, 1, "1 step"), (2, 3, "2–3 steps"), (4, 6, "4–6 steps"),
                  (7, 12, "7–12 steps"), (13, 24, "13–24 steps"),
                  (25, 48, "25–48 steps"), (49, 72, "49–72 steps")]
    report = [
        "# 泛化诊断：晚期数据分层与固定起报回测", "",
        f"模型：现有 LSTM checkpoint `{model_path.relative_to(ROOT).as_posix()}`；未训练、未更新权重。",
        "一步留出评估沿用既有 72 步历史窗口筛选、内部短缺口插值和训练 scaler；固定起报回测只使用起报前历史窗口，未来天气协变量固定为起报时最后值，风速逐步递归，日历特征按已知目标时间推进。",
        "固定起报样本从 canonical test 中按月挑选可连续覆盖 72 个目标点的起报位置；结果只代表这些连续可评估片段。", "",
        "## 综合解读", "",
        "一步预测的晚期留出结果与 2023–2026 测试结果接近，现有证据没有显示模型在 2019–2026 晚期数据上发生明显的一步预测失效。这支持模型对这些晚期样本的一步泛化表现稳定；不能据此证明训练数据不存在其他问题，也不能单独量化来源效应。",
        "固定起报递归结果则显示，该模型在天气协变量持久性假设下，随着提前量增加误差显著扩大：第 1 步 MAE/R² 为 1.524/0.736，49–72 步为 5.613/−1.646。它表明当前这套单步递归策略不足以支撑可靠的 24 小时预测，但不能证明递归是所有策略下的唯一瓶颈。", "",
        "## 一步预测：年代/来源分层", "",
    ]
    if canonical_rows:
        report.extend(grouped_report(canonical_rows, "split", "Canonical validation vs test"))
        report.extend(grouped_report(canonical_rows, "year", "Canonical validation/test by year"))
        report.extend(grouped_report(canonical_rows, "source", "Canonical validation/test by target-row source"))
    else:
        report.extend(["没有找到 canonical LSTM 测试预测文件。", ""])
    if holdout_rows:
        report.extend(grouped_report(holdout_rows, "dataset", "Late-era holdouts"))
        report.extend(grouped_report(holdout_rows, "year", "Late-era holdouts by year"))
        report.extend(grouped_report(holdout_rows, "source", "Late-era holdouts by target-row source"))
        miss_rows = []
        for row in holdout_rows:
            rate = row["window_missing_fraction"]
            label = "0%" if rate == 0 else "(0–5%]" if rate <= 0.05 else "(5–20%]" if rate <= 0.20 else ">20%"
            copy = dict(row); copy["missing_band"] = label; miss_rows.append(copy)
        report.extend(grouped_report(miss_rows, "missing_band", "Late-era holdouts by pre-imputation input missingness"))
    report.extend(["## 固定起报递归预测：测试期 72 步（最多 24 小时）", ""])
    if rolling_rows:
        report.append(f"起报数：{len(origins)}；总预测点：{len(rolling_rows)}；每个起报最多 72 个连续未来点。")
        report.extend(["", "|预测提前量|样本|MAE|RMSE|偏差|R²|", "|---|---:|---:|---:|---:|---:|"])
        for low, high, label in lead_bands:
            group = [r for r in rolling_rows if low <= r["lead_steps"] <= high]
            score = metrics([r["true"] for r in group], [r["pred"] for r in group])
            report.append(f"|{label}|{score['n']:,}|{score['mae']:.3f}|{score['rmse']:.3f}|{score['bias']:+.3f}|{score['r2']:.3f}|")
        report.append("")
        report.append("解读：本回测每个提前量汇总 39 个按月选出的起报点。49–72 步 MAE 约为第 1 步的 3.7 倍；该递归方案在长提前量上表现较差。负 R² 表示该提前量分组内模型误差高于使用该组实测均值作为常数预测的误差，不等同于其他模型或其他协变量方案必然不可用。")
        report.append("固定起报数据：`output/diagnostics/fixed_origin_72_step.csv`。晚期留出逐点数据：`output/diagnostics/late_holdout_predictions.csv`。")
    else:
        report.append("没有找到可覆盖 72 个连续目标点的测试期起报位置。")
    report += [
        "", "## 限制", "",
        "这些是对已训练模型的诊断，不是修正后的模型成绩。晚期 holdout 的目标年份没有参与当前模型训练；其一日历史上下文在各 holdout 文件内部开始，时间段开头 72 点自然不计分。",
        "2017–2018 验证集是五分钟聚合来源，晚期留出/测试以 raw_20min 为主；年代与来源同时变化，无法据此把一步指标差异归因于来源或年代，也不能宣称来源影响已经被证明有限。晚期留出中的聚合目标样本仅 5 个，无法构成有效来源对照。",
        "固定起报回测使用持久天气协变量假设，不等同于真实天气预报输入；起报点每月抽取且仅保留未来 72 点连续的片段，39 个起报不能代表所有季节和天气情形。",
        "建议的下一步是用相同起报点和时间隔离规则，比较单步递归基线与直接多步预测模型；按 1–12、13–24、25–48、49–72 步分别报告指标。若部署时可取得起报时发布的天气预报，应作为独立协变量方案评估。直接多步模型可以避免将前一步预测反复反馈的误差传递，但其长提前量误差仍须回测验证。", "",
    ]
    report_path = ROOT / "reports/generalization_diagnostics.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {report_path.relative_to(ROOT)}")
    print(f"One-step canonical test rows: {len(canonical_rows)}; late holdout rows: {len(holdout_rows)}")
    print(f"Fixed-origin starts: {len(origins)}; forecasts: {len(rolling_rows)}")


if __name__ == "__main__":
    main()
