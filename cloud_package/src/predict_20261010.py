"""Build the inference input for the 2026-10-10 CNC wind forecast.

This prepares, but does not predict, one model-compatible (1, 72, 11) sample.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from pipeline_common import ROOT, load_config, source_files


RAW_FIELDS = ["sknt", "drct", "tmpf", "dwpf", "relh", "alti"]
WEATHER_FEATURES = ["sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti"]
TIME_FEATURES = ["hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"]
FEATURE_NAMES = WEATHER_FEATURES + TIME_FEATURES
START = datetime(2026, 10, 8, 0, 15)
ISSUE_LAST = datetime(2026, 10, 9, 11, 55)  # Last 20-minute bin available by 12:00 UTC.
STEP = timedelta(minutes=20)
HISTORY = 72
CONTEXT_POINTS = 108
SYNTHETIC = "synthetic"


def parse_number(value, missing_tokens):
    if value is None or value.strip() in missing_tokens or value.strip().lower() == "nan":
        return np.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if math.isfinite(result) else np.nan


def timestamp_grid():
    return [START + i * STEP for i in range(CONTEXT_POINTS)]


def read_october_observations(cfg):
    """Read only the requested 36-hour interval; snap records within 2 minutes."""
    fmt = cfg["source"]["timestamp_format"]
    column = cfg["source"]["timestamp_column"]
    missing = set(cfg["source"]["missing_tokens"])
    grid = timestamp_grid()
    aligned = {dt: [] for dt in grid}
    rows_seen = 0
    observed_range = []
    for path in source_files(cfg):
        if not path.exists():
            continue
        with path.open(encoding=cfg["source"].get("encoding", "utf-8-sig"), newline="") as stream:
            reader = csv.DictReader(stream)
            absent = [name for name in [column, *RAW_FIELDS] if name not in (reader.fieldnames or [])]
            if absent:
                raise ValueError(f"{path} 缺少字段：{absent}")
            for row in reader:
                try:
                    dt = datetime.strptime(row.get(column, ""), fmt)
                except (ValueError, TypeError):
                    continue
                if START - timedelta(minutes=2) <= dt <= ISSUE_LAST + timedelta(minutes=2):
                    rows_seen += 1
                    observed_range.append(dt)
                    nearest = min(grid, key=lambda point: abs((point - dt).total_seconds()))
                    if abs((nearest - dt).total_seconds()) <= 120:
                        aligned[nearest].append([parse_number(row.get(f), missing) for f in RAW_FIELDS])

    values = np.full((len(grid), len(RAW_FIELDS)), np.nan, dtype=np.float64)
    row_source = np.full(len(grid), "missing", dtype="U24")
    duplicate_bins = 0
    for i, dt in enumerate(grid):
        if not aligned[dt]:
            continue
        row_source[i] = "observed"
        if len(aligned[dt]) > 1:
            duplicate_bins += 1
        bin_values = np.asarray(aligned[dt], dtype=np.float64)
        for j, field in enumerate(RAW_FIELDS):
            valid = bin_values[:, j][np.isfinite(bin_values[:, j])]
            if not len(valid):
                continue
            if field == "drct":
                radians = np.deg2rad(valid)
                values[i, j] = math.degrees(math.atan2(np.sin(radians).mean(), np.cos(radians).mean())) % 360
            else:
                values[i, j] = valid.mean()
    return grid, values, row_source, {"rows_in_interval": rows_seen, "aligned_bins": sum(bool(v) for v in aligned.values()),
                          "duplicate_bins": duplicate_bins,
                          "source_first_utc": min(observed_range).isoformat() + "Z" if observed_range else None,
                          "source_last_utc": max(observed_range).isoformat() + "Z" if observed_range else None}


def interpolate_direction(values):
    radians = np.deg2rad(values)
    sin_vals = np.sin(radians)
    cos_vals = np.cos(radians)
    # Interpolate the vector components, then restore a meteorological bearing.
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return values.copy()
    idx = np.arange(len(values))
    out_sin = np.interp(idx, idx[valid], sin_vals[valid])
    out_cos = np.interp(idx, idx[valid], cos_vals[valid])
    out = (np.rad2deg(np.arctan2(out_sin, out_cos)) + 360.0) % 360.0
    out[valid] = values[valid] % 360.0
    return out


def fill_missing(grid, values, row_source):
    """Fill short bounded gaps linearly; fill >=3h gaps from Oct 8 same-time bins."""
    filled = values.copy()
    stats = Counter()
    day_index = {dt: i for i, dt in enumerate(grid)}
    for j, field in enumerate(RAW_FIELDS):
        original_missing = ~np.isfinite(filled[:, j])
        starts = np.flatnonzero(original_missing & np.r_[True, ~original_missing[:-1]])
        ends = np.flatnonzero(original_missing & np.r_[~original_missing[1:], True])
        for start, end in zip(starts, ends):
            run_len = int(end - start + 1)
            # A run of 9 20-minute points is exactly 3 hours.
            if run_len < 9 and start > 0 and end < len(grid) - 1 and np.isfinite(filled[start - 1, j]) and np.isfinite(filled[end + 1, j]):
                positions = np.arange(start, end + 1)
                if field == "drct":
                    # Vector interpolation avoids the 359° -> 1° long-way-around error.
                    left, right = np.deg2rad([filled[start - 1, j], filled[end + 1, j]])
                    for pos in positions:
                        fraction = (pos - (start - 1)) / ((end + 1) - (start - 1))
                        sy = (1 - fraction) * math.sin(left) + fraction * math.sin(right)
                        cx = (1 - fraction) * math.cos(left) + fraction * math.cos(right)
                        filled[pos, j] = math.degrees(math.atan2(sy, cx)) % 360
                else:
                    filled[positions, j] = np.interp(positions, [start - 1, end + 1], [filled[start - 1, j], filled[end + 1, j]])
                row_source[positions[row_source[positions] != SYNTHETIC]] = "interpolated"
                stats["interpolated_field_points"] += run_len
                continue

            # Long gaps, plus unbounded short edge gaps that cannot be interpolated,
            # use the previous day's same UTC bin and are explicitly marked synthetic.
            for pos in range(start, end + 1):
                analog_dt = grid[pos] - timedelta(days=1)
                analog_i = day_index.get(analog_dt)
                if analog_i is not None and np.isfinite(values[analog_i, j]):
                    filled[pos, j] = values[analog_i, j]
                    row_source[pos] = SYNTHETIC
                    stats["synthetic_field_points"] += 1
                    if run_len >= 9:
                        stats["long_gap_field_points"] += 1
                    else:
                        stats["short_unbounded_fallback_field_points"] += 1
                else:
                    stats["unfilled_field_points"] += 1

    weather = np.empty((len(grid), 7), dtype=np.float64)
    weather[:, 0] = filled[:, 0]
    direction = np.deg2rad(filled[:, 1])
    weather[:, 1] = np.sin(direction)
    weather[:, 2] = np.cos(direction)
    weather[:, 3:] = filled[:, 2:]
    return filled, weather, row_source, stats


def add_time_features(grid):
    out = np.empty((len(grid), 4), dtype=np.float64)
    for i, dt in enumerate(grid):
        hour_fraction = (dt.hour + dt.minute / 60.0) / 24.0
        days = 366 if (dt.year % 4 == 0 and (dt.year % 100 != 0 or dt.year % 400 == 0)) else 365
        year_fraction = ((dt.timetuple().tm_yday - 1) + hour_fraction) / days
        out[i] = (math.sin(2 * math.pi * hour_fraction), math.cos(2 * math.pi * hour_fraction),
                  math.sin(2 * math.pi * year_fraction), math.cos(2 * math.pi * year_fraction))
    return out


def write_report(path, grid, source_stats, fill_stats, row_source, status, scaler_path):
    counts = Counter(row_source.tolist())
    text = [
        "# 2026-10-10 预测输入构造报告", "",
        f"状态：**{status}**", "",
        "预测目标为 2026-10-10 UTC 全天 72 个 20 分钟点。本脚本只构造推理输入，不生成预测值。",
        f"36 小时准备区间：{grid[0].isoformat()}Z 至 {grid[-1].isoformat()}Z，共 {len(grid)} 点。",
        f"最终模型输入：取准备区间最近 72 点（24 小时），{grid[-HISTORY].isoformat()}Z 至 {grid[-1].isoformat()}Z。预测发起时间按 2026-10-09 12:00 UTC 处理；20 分钟网格沿用训练数据的 :15/:35/:55 锚点。",
        "为避免使用预测发起时刻之后的信息，10 月 9 日 12:00 UTC 之后的下午/晚间时段不进入输入窗口；缺失填补仅针对截至发起时间的 108 点准备区间。", "",
        "## 数据与缺失处理", "",
        f"原始区间内记录数：{source_stats['rows_in_interval']}；对齐到网格的点数：{source_stats['aligned_bins']}；重复网格点：{source_stats['duplicate_bins']}。",
        f"网格数据范围：{source_stats['source_first_utc'] or '无'} 至 {source_stats['source_last_utc'] or '无'}。",
        "缺失连续段少于 9 点（3 小时）且两侧都有观测时，字段内线性插值；风向使用圆周矢量插值。连续缺失达到 9 点时，使用 10 月 8 日相同 UTC 时刻值，来源标记为 `synthetic`。小于 3 小时但位于窗口边缘、没有双侧观测的缺口无法插值，也尝试用前一日同刻值并单独计数。",
        f"最终 72 点来源标记：observed={counts.get('observed',0)}，interpolated={counts.get('interpolated',0)}，synthetic={counts.get(SYNTHETIC,0)}。",
        "字段级填补计数：" + ", ".join(f"{k}={v}" for k, v in sorted(fill_stats.items())), "",
        "## 特征与缩放", "",
        "输入形状为 `(1, 72, 11)`，特征顺序严格沿用训练窗口：`" + ", ".join(FEATURE_NAMES) + "`。`drct` 拆为 sin/cos。",
        f"天气特征 scaler 从 `{scaler_path}` 读取，使用训练集拟合参数；四个 UTC 时间周期特征保持原值，不缩放。", "",
        "## 输出", "",
        "成功时写入 `data/processed/predict_input_20261010.npz`，包含 `X`（标准化输入）、`feature_names`、`input_time_utc_epoch_minutes` 与 `source`（每个时刻的 observed/interpolated/synthetic 标记）。",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    cfg = load_config()
    out_path = ROOT / "data" / "processed" / "predict_input_20261010.npz"
    report_path = ROOT / "reports" / "predict_input_report.md"
    scaler_path = ROOT / "data" / "processed" / "scaler_20min.json"
    if not scaler_path.exists():
        raise SystemExit(f"缺少训练 scaler：{scaler_path}")
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    if scaler.get("input_features") != FEATURE_NAMES:
        raise SystemExit("scaler 特征顺序与训练流程不一致，停止构造预测输入。")

    grid, raw, row_source, source_stats = read_october_observations(cfg)
    filled, weather, row_source, fill_stats = fill_missing(grid, raw, row_source)
    report_status = "待补齐未来原始数据" if source_stats["aligned_bins"] == 0 else "检查中"

    final_start = len(grid) - HISTORY
    final_weather = weather[final_start:]
    final_time = add_time_features(grid)[final_start:]
    final_source = row_source[final_start:]
    if not np.isfinite(final_weather).all():
        report_status = "无法生成 NPZ：仍有字段缺值且前一日同刻无可用值"
        write_report(report_path, grid, source_stats, fill_stats, final_source, report_status, scaler_path.relative_to(ROOT).as_posix())
        raise SystemExit(f"预测输入窗口仍有 {int((~np.isfinite(final_weather)).sum())} 个非有限天气特征值；已写诊断报告 {report_path}")

    means = np.asarray([scaler["input"][name]["mean"] for name in WEATHER_FEATURES], dtype=np.float64)
    scales = np.asarray([scaler["input"][name]["scale"] for name in WEATHER_FEATURES], dtype=np.float64)
    if not np.isfinite(means).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise SystemExit("训练 scaler 存在无效均值或尺度。")
    final_weather = (final_weather - means) / scales
    X = np.concatenate([final_weather, final_time], axis=1).astype(np.float32)[None, :, :]
    if X.shape != (1, HISTORY, len(FEATURE_NAMES)):
        raise RuntimeError(f"输入形状错误：{X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError("标准化后预测输入含 NaN 或无穷值。")

    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    input_times = np.asarray([int((dt.replace(tzinfo=timezone.utc) - epoch).total_seconds() // 60)
                              for dt in grid[final_start:]], dtype=np.int64)
    np.savez_compressed(out_path, X=X, feature_names=np.asarray(FEATURE_NAMES, dtype="U32"),
                        input_time_utc_epoch_minutes=input_times, source=final_source.astype("U24"))
    report_status = "已生成预测输入（未推理）"
    write_report(report_path, grid, source_stats, fill_stats, final_source, report_status, scaler_path.relative_to(ROOT).as_posix())
    print(f"Wrote {out_path} with X shape {X.shape}; no inference was performed.")


if __name__ == "__main__":
    main()
