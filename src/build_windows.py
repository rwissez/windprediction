"""Build leakage-safe 20-minute supervised windows for one-step CNC wind forecasts."""
from __future__ import annotations

import csv
import gc
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline_common import ROOT, load_config, write_json


WEATHER_FEATURES = ["sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti"]
TIME_FEATURES = ["hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"]
FEATURE_NAMES = WEATHER_FEATURES + TIME_FEATURES
SPLITS = ("train", "validation", "test")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def number(value, missing_tokens):
    if value is None or value.strip() in missing_tokens or value.strip().lower() == "nan":
        return np.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if math.isfinite(result) else np.nan


def epoch_minutes(dt):
    return int((dt.replace(tzinfo=timezone.utc) - EPOCH).total_seconds() // 60)


def load_split(path, cfg):
    missing_tokens = set(cfg["source"]["missing_tokens"])
    raw_feature_names = cfg["windows"]["raw_features"]
    time_format = cfg["source"]["timestamp_format"]
    timestamps = []
    epoch = []
    raw = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = [cfg["source"]["timestamp_column"], *raw_feature_names]
        absent = [name for name in required if name not in (reader.fieldnames or [])]
        if absent:
            raise SystemExit(f"{path.name} is missing required columns: {absent}")
        for row in reader:
            try:
                dt = datetime.strptime(row[cfg["source"]["timestamp_column"]], time_format)
            except (ValueError, TypeError):
                continue
            timestamps.append(dt)
            epoch.append(epoch_minutes(dt))
            raw.append([number(row.get(field), missing_tokens) for field in raw_feature_names])
    raw = np.asarray(raw, dtype=np.float32)
    epoch = np.asarray(epoch, dtype=np.int64)
    weather = np.empty((len(raw), len(WEATHER_FEATURES)), dtype=np.float32)
    weather[:, 0] = raw[:, 0]  # sknt
    direction = np.deg2rad(raw[:, 1])
    weather[:, 1] = np.sin(direction)
    weather[:, 2] = np.cos(direction)
    weather[:, 3:] = raw[:, 2:]

    time_features = np.empty((len(timestamps), 4), dtype=np.float32)
    for i, dt in enumerate(timestamps):
        hour_fraction = (dt.hour + dt.minute / 60.0 + dt.second / 3600.0) / 24.0
        days_in_year = 366 if (dt.year % 4 == 0 and (dt.year % 100 != 0 or dt.year % 400 == 0)) else 365
        day_fraction = ((dt.timetuple().tm_yday - 1) + hour_fraction) / days_in_year
        time_features[i] = (
            math.sin(2 * math.pi * hour_fraction), math.cos(2 * math.pi * hour_fraction),
            math.sin(2 * math.pi * day_fraction), math.cos(2 * math.pi * day_fraction),
        )
    return {"timestamps": timestamps, "epoch_minutes": epoch, "raw": raw,
            "weather": weather, "time_features": time_features}


def iter_window_chunks(data, cfg, chunk_size=2048):
    """Yield accepted imputed windows and exclusive rejection counts by chunk."""
    history = int(cfg["windows"]["history_steps"])
    cadence = int(cfg["windows"]["cadence_minutes"])
    max_missing = float(cfg["windows"]["max_missing_fraction"])
    n = len(data["raw"])
    candidate_count = max(0, n - history)
    rejections_total = Counter()
    if candidate_count == 0:
        return

    raw_view = np.lib.stride_tricks.sliding_window_view(data["raw"], history, axis=0).transpose(0, 2, 1)[:-1]
    weather_view = np.lib.stride_tricks.sliding_window_view(data["weather"], history, axis=0).transpose(0, 2, 1)[:-1]
    time_view = np.lib.stride_tricks.sliding_window_view(data["time_features"], history, axis=0).transpose(0, 2, 1)[:-1]
    target_values = data["raw"][history:, 0]
    target_minutes = data["epoch_minutes"][history:]
    intervals = np.diff(data["epoch_minutes"])
    bad_interval_prefix = np.concatenate(([0], np.cumsum(intervals != cadence, dtype=np.int32)))

    for low in range(0, candidate_count, chunk_size):
        high = min(candidate_count, low + chunk_size)
        raw_windows = raw_view[low:high]
        weather_windows = weather_view[low:high]
        raw_missing = np.isnan(raw_windows)
        missing_fraction = raw_missing.mean(axis=(1, 2))
        target_missing = ~np.isfinite(target_values[low:high])
        too_missing = missing_fraction > max_missing
        starts = np.arange(low, high, dtype=np.int64)
        bad_cadence = (bad_interval_prefix[starts + history] - bad_interval_prefix[starts]) > 0
        feature_missing = np.isnan(weather_windows)
        long_gap = np.any(feature_missing[:, :-2, :] & feature_missing[:, 1:-1, :] & feature_missing[:, 2:, :], axis=(1, 2))
        edge_gap = np.any(feature_missing[:, 0, :] | feature_missing[:, -1, :], axis=1)

        keep = np.ones(high-low, dtype=bool)
        rejected = Counter()
        for mask, label in ((target_missing, "target_missing"), (too_missing, "input_missing_over_20_percent"),
                            (bad_cadence, "timestamp_interval_invalid"), (long_gap, "long_gap_ge_3_points"),
                            (edge_gap, "unfillable_window_edge_gap")):
            newly = keep & mask
            rejected[label] += int(newly.sum())
            keep &= ~mask
        rejections_total.update(rejected)
        selected = np.flatnonzero(keep)
        if not len(selected):
            continue

        filled = weather_windows[selected].copy()
        for sample_i in range(len(filled)):
            for feature_i in range(filled.shape[2]):
                column = filled[sample_i, :, feature_i]
                missing_i = np.flatnonzero(~np.isfinite(column))
                if not len(missing_i):
                    continue
                valid_i = np.flatnonzero(np.isfinite(column))
                # Edge gaps were rejected above; interpolation therefore stays inside
                # the current input window and never reads target/future observations.
                column[missing_i] = np.interp(missing_i, valid_i, column[valid_i])
        x = np.concatenate((filled, time_view[low:high][selected]), axis=2).astype(np.float32, copy=False)
        y = target_values[low:high][selected].astype(np.float32, copy=False)
        target_time = target_minutes[low:high][selected]
        yield x, y, target_time, rejected


def analyze_split(path, cfg, fit_stats=False):
    data = load_split(path, cfg)
    result = {"rows": len(data["raw"]), "candidate_windows": max(0, len(data["raw"]) - int(cfg["windows"]["history_steps"])),
              "accepted_windows": 0, "rejected_windows": Counter(), "first_target_epoch_minute": None,
              "last_target_epoch_minute": None, "x_sum": np.zeros(len(WEATHER_FEATURES), dtype=np.float64),
              "x_sumsq": np.zeros(len(WEATHER_FEATURES), dtype=np.float64), "x_count": 0,
              "y_sum": 0.0, "y_sumsq": 0.0, "y_count": 0}
    for x, y, target_time, rejected in iter_window_chunks(data, cfg):
        result["accepted_windows"] += len(y)
        result["rejected_windows"].update(rejected)
        if len(target_time):
            first = int(target_time.min()); last = int(target_time.max())
            result["first_target_epoch_minute"] = first if result["first_target_epoch_minute"] is None else min(result["first_target_epoch_minute"], first)
            result["last_target_epoch_minute"] = last if result["last_target_epoch_minute"] is None else max(result["last_target_epoch_minute"], last)
        if fit_stats:
            weather = x[:, :, :len(WEATHER_FEATURES)].astype(np.float64)
            result["x_sum"] += weather.sum(axis=(0, 1))
            result["x_sumsq"] += np.square(weather).sum(axis=(0, 1))
            result["x_count"] += weather.shape[0] * weather.shape[1]
            result["y_sum"] += float(y.astype(np.float64).sum())
            result["y_sumsq"] += float(np.square(y.astype(np.float64)).sum())
            result["y_count"] += len(y)
    result["rejected_windows"] = dict(result["rejected_windows"])
    result["rejected_total"] = sum(result["rejected_windows"].values())
    return result, data


def datetime_from_epoch_minute(value):
    return datetime.fromtimestamp(int(value) * 60, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def write_split_npz(path, temp_array_path, data, sample_count, cfg, scaler):
    history = int(cfg["windows"]["history_steps"])
    feature_count = len(FEATURE_NAMES)
    xmap = np.lib.format.open_memmap(temp_array_path, mode="w+", dtype=np.float32,
                                    shape=(sample_count, history, feature_count))
    y_scaled = np.empty(sample_count, dtype=np.float32)
    y_knots = np.empty(sample_count, dtype=np.float32)
    target_time = np.empty(sample_count, dtype=np.int64)
    cursor = 0
    means = np.asarray([scaler["input"][name]["mean"] for name in WEATHER_FEATURES], dtype=np.float32)
    scales = np.asarray([scaler["input"][name]["scale"] for name in WEATHER_FEATURES], dtype=np.float32)
    target_mean = float(scaler["target"]["mean_knots"])
    target_scale = float(scaler["target"]["scale_knots"])
    for x, y, times, _ in iter_window_chunks(data, cfg):
        count = len(y)
        x[:, :, :len(WEATHER_FEATURES)] = (x[:, :, :len(WEATHER_FEATURES)] - means) / scales
        xmap[cursor:cursor+count] = x
        y_knots[cursor:cursor+count] = y
        y_scaled[cursor:cursor+count] = (y - target_mean) / target_scale
        target_time[cursor:cursor+count] = times
        cursor += count
    xmap.flush()
    if cursor != sample_count:
        raise RuntimeError(f"Accepted window count changed between passes: expected {sample_count}, wrote {cursor}.")
    out = path
    try:
        np.savez_compressed(out, X=xmap, y=y_scaled, y_knots=y_knots,
                            target_time_utc_epoch_minutes=target_time,
                            feature_names=np.asarray(FEATURE_NAMES, dtype="U32"))
    finally:
        del xmap
        gc.collect()
        Path(temp_array_path).unlink(missing_ok=True)


def main():
    cfg = load_config()
    win_cfg = cfg["windows"]
    if not win_cfg.get("enabled"):
        raise SystemExit("Set windows.enabled to true in configs/data_pipeline.yaml.")
    required = ["history_steps", "horizon_steps", "cadence_minutes", "raw_features", "max_missing_fraction", "short_gap_max_points"]
    absent = [key for key in required if win_cfg.get(key) is None]
    if absent:
        raise SystemExit(f"Window configuration is incomplete: {absent}")
    if int(win_cfg["horizon_steps"]) != 1:
        raise SystemExit("This script currently supports the configured one-step-ahead target only.")
    if set(win_cfg["raw_features"]) != set(("sknt", "drct", "tmpf", "dwpf", "relh", "alti")):
        raise SystemExit("This configured pipeline expects sknt, drct, tmpf, dwpf, relh, alti as raw input fields.")

    outdir = ROOT / "data" / "processed"
    outdir.mkdir(parents=True, exist_ok=True)
    stats = {}
    loaded = {}
    for split in SPLITS:
        path = outdir / f"{split}_20min.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path.name}; run python src/split_data.py first.")
        stats[split], loaded[split] = analyze_split(path, cfg, fit_stats=(split == "train"))

    train = stats["train"]
    if train["accepted_windows"] == 0 or train["y_count"] == 0:
        raise SystemExit("No valid training windows remain after missing-data filters; scaler cannot be fitted.")
    x_means = train["x_sum"] / train["x_count"]
    x_vars = np.maximum(train["x_sumsq"] / train["x_count"] - np.square(x_means), 0.0)
    x_scales = np.sqrt(x_vars)
    x_scales[x_scales == 0] = 1.0
    target_mean = train["y_sum"] / train["y_count"]
    target_var = max(train["y_sumsq"] / train["y_count"] - target_mean * target_mean, 0.0)
    target_scale = math.sqrt(target_var) or 1.0
    scaler = {
        "fit_source": "accepted train_20min windows only",
        "input_features": FEATURE_NAMES,
        "scaled_input_features": WEATHER_FEATURES,
        "passthrough_input_features": TIME_FEATURES,
        "input": {name: {"mean": float(mean), "scale": float(scale), "count": int(train["x_count"])}
                  for name, mean, scale in zip(WEATHER_FEATURES, x_means, x_scales)},
        "target": {"field": "sknt", "unit": "knots", "mean_knots": float(target_mean),
                   "scale_knots": float(target_scale), "count": int(train["y_count"]),
                   "inverse_transform": "y_knots = y * scale_knots + mean_knots"},
    }
    write_json(outdir / "scaler_20min.json", scaler)

    output_files = {}
    for split in SPLITS:
        npz_path = outdir / f"{split}_windows_20min.npz"
        temp_array = outdir / f".{split}_windows_20min_X.npy"
        write_split_npz(npz_path, temp_array, loaded[split], stats[split]["accepted_windows"], cfg, scaler)
        output_files[split] = str(npz_path.relative_to(ROOT))
        del loaded[split]
        gc.collect()

    manifest = {
        "target": "sknt", "target_unit": "knots", "target_horizon_steps": 1,
        "cadence_minutes": int(win_cfg["cadence_minutes"]), "history_steps": int(win_cfg["history_steps"]),
        "history_span_minutes": int(win_cfg["history_steps"]) * int(win_cfg["cadence_minutes"]),
        "input_indexing": "target at index i; X uses i-72 through i-1 only",
        "no_cross_split_windows": True,
        "feature_order": FEATURE_NAMES,
        "raw_input_fields": win_cfg["raw_features"],
        "direction_encoding": "sin(degrees), cos(degrees)",
        "time_feature_timezone": "UTC",
        "time_features": TIME_FEATURES,
        "missing_policy": {
            "missing_fraction_basis": "raw 6 weather fields before imputation; >20% drops sample",
            "short_gap": "1-2 consecutive missing points; linear interpolation only when bounded by valid points inside this input window",
            "long_gap": "3 or more consecutive missing points in any weather feature drops sample",
            "target_missing": "drops sample",
        },
        "input_scaler": "data/processed/scaler_20min.json; fitted on accepted train input windows only",
        "target_scaler": "training y only; inverse transform via knots = y_scaled * scale_knots + mean_knots",
        "outputs": output_files,
        "splits": {},
    }
    report = [
        "# 3. 20 分钟监督学习窗口报告", "",
        "目标：预测下一个 20 分钟点的 `sknt`（knots）。没有训练模型。",
        "每个输入窗口仅使用目标时刻之前的 72 条记录，且不跨 train/validation/test 边界。",
        "缺失率先按插值前六个原始气象字段计算；超过 20% 丢弃。1–2 点的内部缺口才做窗口内线性插值；缺少左右有效边界或任一字段连续缺失至少 3 点时丢弃。", "",
        "## 特征顺序", "", "`" + ", ".join(FEATURE_NAMES) + "`", "",
        "风向 `drct` 先转为 sin/cos。小时和年内日周期使用 UTC 时间特征。天气输入特征按训练集窗口拟合均值/标准差；时间 sin/cos 特征保持原值。", "",
        "## 窗口结果", "",
        "|集合|候选窗口|样本量|拒绝窗口|目标时间范围 UTC|", "|---|---:|---:|---:|---|"]
    for split in SPLITS:
        st = stats[split]
        rejected_missing = sum(st["rejected_windows"].get(k, 0) for k in ("input_missing_over_20_percent", "long_gap_ge_3_points", "unfillable_window_edge_gap"))
        time_range = (f"{datetime_from_epoch_minute(st['first_target_epoch_minute'])} – {datetime_from_epoch_minute(st['last_target_epoch_minute'])}"
                      if st["accepted_windows"] else "—")
        report.append(f"|{split}|{st['candidate_windows']:,}|{st['accepted_windows']:,}|{st['rejected_total']:,}|{time_range}|")
        manifest["splits"][split] = {
            "source_rows": st["rows"], "candidate_windows": st["candidate_windows"],
            "accepted_samples": st["accepted_windows"], "rejected_windows": st["rejected_total"],
            "rejected_by_reason": st["rejected_windows"], "input_missing_related_rejections": rejected_missing,
            "target_time_range_utc": {"first": time_range.split(" – ")[0], "last": time_range.split(" – ")[1]} if st["accepted_windows"] else None,
            "npz_file": output_files[split],
        }
    report += ["", "### 拒绝原因", "", "|集合|目标缺失|窗口缺失>20%|时间间隔异常|连续缺失≥3点|边缘缺口无法插值|", "|---|---:|---:|---:|---:|---:|"]
    for split in SPLITS:
        r = stats[split]["rejected_windows"]
        report.append(f"|{split}|{r.get('target_missing',0):,}|{r.get('input_missing_over_20_percent',0):,}|{r.get('timestamp_interval_invalid',0):,}|{r.get('long_gap_ge_3_points',0):,}|{r.get('unfillable_window_edge_gap',0):,}|")
    report += ["", "## 缩放参数来源", "",
        f"输入特征均值/标准差只用通过过滤的训练窗口拟合；参与拟合的训练窗口数：{train['accepted_windows']:,}。时间 sin/cos 特征不缩放。参数见 `data/processed/scaler_20min.json`。",
        f"目标 `sknt` 缩放也只用训练目标拟合：均值 {target_mean:.6g} knots，标准差 {target_scale:.6g} knots，训练目标数 {train['y_count']:,}。评估反变换：`knots = y_scaled × scale_knots + mean_knots`。", "",
        "NPZ 中 `X` 为标准化输入，`y` 为标准化目标，`y_knots` 为未缩放的 knots 目标，`target_time_utc_epoch_minutes` 为 UTC Unix 分钟。", "",
        "## 输出文件", ""]
    report.extend(f"- `data/processed/{split}_windows_20min.npz`" for split in SPLITS)
    report += ["- `data/processed/scaler_20min.json`", "- `data/processed/window_manifest_20min.json`"]
    (ROOT / "reports" / "3_window_20min_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_json(outdir / "window_manifest_20min.json", manifest)
    print("Wrote train/validation/test 20-minute windows, scaler, manifest, and report.")


if __name__ == "__main__":
    main()
