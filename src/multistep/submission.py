"""Strict issue-time data checks for the 2026-10-10 direct GRU forecast."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RAW_FIELDS = ("sknt", "drct", "tmpf", "dwpf", "relh", "alti")
WEATHER_FEATURES = ("sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti")
TIME_FEATURES = ("hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos")
FEATURE_NAMES = WEATHER_FEATURES + TIME_FEATURES
ISSUE_TIME = datetime(2026, 10, 10, 0, 0, tzinfo=timezone.utc)


def issue_history_times(issue_time: datetime = ISSUE_TIME) -> list[datetime]:
    if issue_time.tzinfo is None:
        raise ValueError("issue_time must be timezone-aware UTC")
    issue_time = issue_time.astimezone(timezone.utc)
    start = issue_time - timedelta(days=1) + timedelta(minutes=15)
    return [start + timedelta(minutes=20 * index) for index in range(72)]


def _calendar_features(times):
    result = np.empty((len(times), 4), dtype=np.float32)
    for i, dt in enumerate(times):
        hour = (dt.hour + dt.minute / 60 + dt.second / 3600) / 24
        days = 366 if dt.year % 4 == 0 and (dt.year % 100 != 0 or dt.year % 400 == 0) else 365
        year = ((dt.timetuple().tm_yday - 1) + hour) / days
        result[i] = (math.sin(2 * math.pi * hour), math.cos(2 * math.pi * hour),
                     math.sin(2 * math.pi * year), math.cos(2 * math.pi * year))
    return result


def prepare_issue_features(raw, times=None, max_missing_fraction=0.20):
    """Apply the frozen input-window filters; only internal 1–2 row gaps interpolate."""
    times = times or issue_history_times()
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (72, 6):
        raise ValueError(f"Expected exactly 72 rows and six raw weather fields; got {raw.shape}")
    if len(times) != 72 or any((times[i + 1] - times[i]) != timedelta(minutes=20) for i in range(71)):
        raise ValueError("Input timestamps must be 72 continuous 20-minute UTC rows")
    if np.isnan(raw).mean() > max_missing_fraction:
        raise ValueError("Input history exceeds the 20% missing-field limit")

    direction = np.deg2rad(raw[:, 1])
    weather = np.column_stack((raw[:, 0], np.sin(direction), np.cos(direction), raw[:, 2:])).astype(np.float32)
    missing = ~np.isfinite(weather)
    if missing[0].any() or missing[-1].any():
        raise ValueError("Input history has an unfillable edge gap")
    if np.any(missing[:-2] & missing[1:-1] & missing[2:]):
        raise ValueError("Input history contains a feature gap of three or more consecutive rows")
    interpolated = 0
    for feature in range(weather.shape[1]):
        absent = np.flatnonzero(~np.isfinite(weather[:, feature]))
        if len(absent):
            valid = np.flatnonzero(np.isfinite(weather[:, feature]))
            if not len(valid):
                raise ValueError(f"Input feature {WEATHER_FEATURES[feature]} has no usable observation")
            weather[absent, feature] = np.interp(absent, valid, weather[valid, feature])
            interpolated += len(absent)
    if not np.isfinite(weather).all():
        raise ValueError("Input history remains non-finite after allowed short-gap interpolation")
    X = np.concatenate((weather, _calendar_features(times)), axis=1).astype(np.float32)
    return X, {"interpolated_feature_points": interpolated,
               "input_missing_fraction": float(np.isnan(raw).mean()),
               "input_start_utc": times[0].isoformat().replace("+00:00", "Z"),
               "input_end_utc": times[-1].isoformat().replace("+00:00", "Z")}


def validate_prediction_values(values):
    prediction = np.asarray(values, dtype=np.float64).reshape(-1)
    if prediction.shape != (72,) or not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError("Submission forecast must contain exactly 72 finite, nonnegative knot values")
    return prediction


def collect_issue_history(paths, issue_time=ISSUE_TIME, timestamp_column="valid",
                          timestamp_format="%Y-%m-%d %H:%M", missing_tokens=("M", "", "NaN", "nan")):
    """Collect timestamp-aligned rows and latest source timestamp from CSV files."""
    grid = issue_history_times(issue_time)
    indexed = {dt: [] for dt in grid}
    latest = None
    matched_rows = 0
    missing = set(missing_tokens)
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                try:
                    dt = datetime.strptime(row[timestamp_column], timestamp_format).replace(tzinfo=timezone.utc)
                except (ValueError, TypeError, KeyError):
                    continue
                latest = dt if latest is None or dt > latest else latest
                offset = (dt - grid[0]).total_seconds() / 60
                index = round(offset / 20)
                if index < 0 or index >= len(grid):
                    continue
                nearest = grid[index]
                if abs(nearest - dt) > timedelta(minutes=2):
                    continue
                values = []
                for field in RAW_FIELDS:
                    token = (row.get(field) or "").strip()
                    try:
                        value = float(token) if token not in missing else np.nan
                    except ValueError:
                        value = np.nan
                    values.append(value if math.isfinite(value) else np.nan)
                indexed[nearest].append(values)
                matched_rows += 1
    raw = np.full((72, 6), np.nan, dtype=np.float32)
    for i, dt in enumerate(grid):
        if not indexed[dt]:
            continue
        values = np.asarray(indexed[dt], dtype=np.float64)
        for j in range(6):
            finite = values[:, j][np.isfinite(values[:, j])]
            if not len(finite):
                continue
            if j == 1:
                radians = np.deg2rad(finite)
                raw[i, j] = math.degrees(math.atan2(np.sin(radians).mean(), np.cos(radians).mean())) % 360
            else:
                raw[i, j] = finite.mean()
    return raw, {"latest_source_timestamp_utc": latest.isoformat().replace("+00:00", "Z") if latest else None,
                 "matched_source_rows": matched_rows, "matched_grid_rows": sum(bool(indexed[dt]) for dt in grid),
                 "required_input_start_utc": grid[0].isoformat().replace("+00:00", "Z"),
                 "required_input_end_utc": grid[-1].isoformat().replace("+00:00", "Z"),
                 "missing_grid_rows": sum(not bool(indexed[dt]) for dt in grid)}


def predict_gru(X, checkpoint_path):
    from src.multistep.runner import build_model
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model("gru", checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    scaler = checkpoint["scaler"]
    scaled = np.asarray(X, dtype=np.float32).copy()
    mean, scale = np.asarray(scaler["input_mean"], np.float32), np.asarray(scaler["input_scale"], np.float32)
    scaled[:, :7] = (scaled[:, :7] - mean) / scale
    with torch.inference_mode():
        prediction_scaled = model(torch.from_numpy(scaled[None, :, :])).numpy().reshape(-1)
    prediction = prediction_scaled * float(scaler["target_scale"]) + float(scaler["target_mean"])
    return validate_prediction_values(np.maximum(prediction, 0.0))


def write_blocker_report(path, source_info, reason):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    required_end = datetime.fromisoformat(source_info["required_input_end_utc"].replace("Z", "+00:00"))
    latest = source_info.get("latest_source_timestamp_utc")
    latest_dt = datetime.fromisoformat(latest.replace("Z", "+00:00")) if latest else None
    gap_minutes = int((required_end - latest_dt).total_seconds() // 60) if latest_dt else None
    text = ["# 2026-10-10 目标日预测输入阻断记录", "", "状态：**阻断，未生成预测或提交工作簿**", "",
        "起报时间：2026-10-10 00:00 UTC。所需历史观测为 2026-10-09 00:15 至 23:55 UTC 的 72 个连续 20 分钟采样点。",
        f"当前原始数据最新时间：{latest or '未发现可读观测'}。",
        f"目标历史窗内对齐到的网格行：{source_info['matched_grid_rows']}/72；缺失网格行：{source_info['missing_grid_rows']}。",
        f"阻断原因：{reason}。", "",
        "不会用前一日类比值、外推值或其他合成观测填补这段历史。待数据刷新到所需截止时刻后，再按冻结的 72 行输入筛选规则检查；通过后才运行最终 GRU 并填入模板。",
        "当前测试集截至 2026-10-02 23:55 UTC；其测试指标不替代目标日起报时可用的真实历史输入。"]
    if gap_minutes is not None:
        text.insert(6, f"最新观测到所需窗口末端相差 {gap_minutes // 1440} 天 {gap_minutes % 1440 // 60} 小时 {gap_minutes % 60} 分钟。")
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return path


def main():
    from src.pipeline_common import load_config, source_files
    cfg = load_config()
    raw, info = collect_issue_history(source_files(cfg), ISSUE_TIME,
        cfg["source"]["timestamp_column"], cfg["source"]["timestamp_format"], cfg["source"]["missing_tokens"])
    try:
        X, quality = prepare_issue_features(raw)
    except ValueError as exc:
        report = write_blocker_report(ROOT / "reports" / "submission_blocker.md", info, str(exc))
        print(f"Submission blocked: {exc}; report: {report}")
        raise SystemExit(2)
    selection = json.loads((ROOT / "output_results" / "manifests" / "selection_manifest.json").read_text(encoding="utf-8"))
    best_name = min(selection["selected"], key=lambda name: selection["selected"][name]["score"])
    if best_name != "gru":
        raise RuntimeError(f"Selected lowest-score architecture changed to {best_name}; update deployment model policy before forecasting")
    checkpoint = ROOT / "output_results" / "output" / "models" / "gru_tuned_best.pt"
    prediction = predict_gru(X, checkpoint)
    outdir = ROOT / "output_results" / "submission"
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "2026-10-10_predictions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["time_utc", "predicted_wind_speed_knots"])
        for dt, value in zip(issue_history_times(ISSUE_TIME)[-72:], prediction):
            writer.writerow([dt.isoformat().replace("+00:00", "Z"), f"{value:.6f}"])
    print(f"Validated {quality['input_end_utc']}; wrote prediction CSV {csv_path}; template workbook still requires the spreadsheet export step.")


if __name__ == "__main__":
    main()
