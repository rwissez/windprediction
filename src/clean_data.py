"""Conservatively clean CNC observations and build a configured 20-minute dataset."""
from __future__ import annotations

import csv
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from pipeline_common import ROOT, load_config


AGGREGATED_FIELDS = ("sknt", "drct", "tmpf", "dwpf", "relh", "alti")


def parse_time(value, fmt):
    try:
        return datetime.strptime(value, fmt)
    except (ValueError, TypeError):
        return None


def numeric(value, missing_tokens):
    if value is None or value.strip() in missing_tokens:
        return None
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def aggregate_values(samples, minimum, method):
    """Aggregate one field's (valid time, value) pairs; return value and valid count."""
    valid = [(dt, value) for dt, value in samples if value is not None]
    if len(valid) < minimum:
        return None, len(valid)
    values = [value for _, value in valid]
    if method == "vector_mean_degrees":
        sin_mean = sum(math.sin(math.radians(v)) for v in values) / len(values)
        cos_mean = sum(math.cos(math.radians(v)) for v in values) / len(values)
        if math.hypot(sin_mean, cos_mean) < 1e-10:
            return None, len(valid)
        return math.degrees(math.atan2(sin_mean, cos_mean)) % 360.0, len(valid)
    return sum(values) / len(values), len(valid)


def format_number(value):
    return "NaN" if value is None else f"{value:.8g}"


def grid_for_year(year, first_time, last_time, final_configured_year):
    cursor = datetime(year, 1, 1, 0, 15)
    # Keep a regular time axis through source gaps, including across year boundaries.
    # The final available source year stops at its last observed target-grid time.
    if year < final_configured_year:
        end = datetime(year, 12, 31, 23, 55)
    else:
        end = last_time
    while cursor <= end:
        yield cursor
        cursor += timedelta(minutes=20)


def process_year(year, rows, fields, cfg, output_writer, audit_writer, stats, final_configured_year):
    agg_cfg = cfg["aggregation"]
    missing = set(cfg["source"]["missing_tokens"])
    time_format = cfg["source"]["timestamp_format"]
    min_values = int(agg_cfg["minimum_valid_observations_per_bin"])
    offsets = [int(x) for x in agg_cfg["fine_source_offsets_minutes"]]
    times = {}
    direct_rows = {}
    duplicate_counts = Counter()
    conflict_counts = Counter()
    first_time = last_time = None

    for row in rows:
        dt = parse_time(row.get(cfg["source"]["timestamp_column"], ""), time_format)
        if dt is None:
            stats["invalid_time_rows"] += 1
            continue
        first_time = dt if first_time is None or dt < first_time else first_time
        last_time = dt if last_time is None or dt > last_time else last_time
        values = {field: numeric(row.get(field), missing) for field in AGGREGATED_FIELDS}
        if dt in times:
            duplicate_counts[dt] += 1
            if row != direct_rows.get(dt):
                conflict_counts[dt] += 1
            # Conflicting duplicate timestamps retain the first input row/value and are flagged.
            continue
        times[dt] = values
        direct_rows[dt] = row

    if first_time is None:
        return

    fine_years = set(agg_cfg["fine_source_years"])
    direct_years = set(agg_cfg["direct_source_years"])
    mixed_years = set(agg_cfg["mixed_source_years"])
    year_grid = list(grid_for_year(year, first_time, last_time, final_configured_year))
    for target in year_grid:
        source_row = direct_rows.get(target)
        field_counts = {field: 0 for field in AGGREGATED_FIELDS}
        source_times = []

        if year in fine_years:
            method = "five_minute_aggregate"
            source_times = [target + timedelta(minutes=offset) for offset in offsets]
        elif year in mixed_years:
            if source_row is not None:
                method = "raw_20min"
                source_times = [target]
            else:
                method = "five_minute_aggregate"
                source_times = [target + timedelta(minutes=offset) for offset in offsets]
        elif year in direct_years:
            method = "raw_20min" if source_row is not None else "no_source"
            source_times = [target] if source_row is not None else []
        else:
            continue

        # Preserve non-target source columns when a row exists at the target time.
        out = {name: (source_row.get(name, "") if source_row else "") for name in fields}
        out[cfg["source"]["timestamp_column"]] = target.strftime(time_format)
        out["station"] = cfg["source"]["station"]

        if method == "five_minute_aggregate":
            for field in AGGREGATED_FIELDS:
                rule = agg_cfg["field_rules"][field]
                samples = []
                for source_time in source_times:
                    value = times.get(source_time, {}).get(field)
                    samples.append((source_time, value))
                value, valid_count = aggregate_values(samples, min_values, rule)
                field_counts[field] = valid_count
                out[field] = format_number(value)
        else:
            for field in AGGREGATED_FIELDS:
                value = numeric(out.get(field), missing)
                field_counts[field] = 1 if value is not None else 0
                out[field] = format_number(value)

        output_writer.writerow(out)
        audit_writer.writerow({
            "valid": target.strftime(time_format), "year": year, "source": method,
            "source_observation_count": sum(t in times for t in source_times),
            "duplicate_source_rows": sum(duplicate_counts.get(t, 0) for t in source_times),
            "conflicting_duplicate_times": sum(conflict_counts.get(t, 0) > 0 for t in source_times),
            **{f"{field}_valid_source_count": field_counts[field] for field in AGGREGATED_FIELDS},
            "interpolated": "no",
        })
        stats["output_rows"] += 1
        stats["source_methods"][method] += 1
        stats["duplicate_source_rows"] += sum(duplicate_counts.get(t, 0) for t in source_times)
        stats["conflicting_duplicate_times"] += sum(conflict_counts.get(t, 0) > 0 for t in source_times)
        for field in AGGREGATED_FIELDS:
            stats["output_field_rows"][field] += 1
            if out[field] == "NaN":
                stats["output_field_missing"][field] += 1

    stats["eligible_source_rows"] += len(rows)
    for field in AGGREGATED_FIELDS:
        stats["source_field_rows"][field] += len(rows)
        stats["source_field_missing"][field] += sum(
            numeric(row.get(field), missing) is None for row in rows
        )


def main():
    cfg = load_config()
    source = ROOT / "data" / "interim" / "cnc_merged_raw.csv"
    if not source.exists():
        raise SystemExit("Run python src/inspect_data.py first.")
    clean_path = ROOT / "data" / "interim" / "cnc_clean.csv"
    audit_path = ROOT / "data" / "interim" / "cleaning_audit.csv"
    output_path = ROOT / "data" / "interim" / "cnc_clean_20min.csv"
    aggregation_audit_path = ROOT / "data" / "interim" / "aggregation_audit.csv"
    rules = cfg["cleaning"]
    cfg["aggregation"]
    clean_rows = 0

    with source.open(encoding="utf-8-sig", newline="") as fin, clean_path.open("w", encoding="utf-8-sig", newline="") as fout, audit_path.open("w", encoding="utf-8-sig", newline="") as audit:
        reader = csv.DictReader(fin)
        fields = reader.fieldnames or []
        writer = csv.DictWriter(fout, fieldnames=fields); writer.writeheader()
        audit_writer = csv.DictWriter(audit, fieldnames=["source_row", "valid", "action", "reason"]); audit_writer.writeheader()
        for i, row in enumerate(reader, 2):
            remove = False; reasons = []
            if rules.get("remove_invalid_timestamps") and parse_time(row.get(cfg["source"]["timestamp_column"], ""), cfg["source"]["timestamp_format"]) is None:
                remove = True; reasons.append("invalid_timestamp")
            if rules.get("remove_non_target_station") and row.get("station") != cfg["source"]["station"]:
                remove = True; reasons.append("non_target_station")
            if rules.get("remove_duplicates"):
                raise SystemExit("Duplicate removal in cleaning must remain disabled; aggregation has its own explicit duplicate audit policy.")
            if remove:
                audit_writer.writerow({"source_row": i, "valid": row.get("valid", ""), "action": "removed", "reason": ";".join(reasons)})
            else:
                writer.writerow(row); clean_rows += 1

    stats = {
        "output_rows": 0, "eligible_source_rows": 0,
        "source_methods": Counter(), "output_field_rows": Counter(),
        "output_field_missing": Counter(), "source_field_rows": Counter(),
        "source_field_missing": Counter(), "duplicate_source_rows": 0,
        "conflicting_duplicate_times": 0, "invalid_time_rows": 0,
    }
    years_to_use = set(cfg["aggregation"]["fine_source_years"] + cfg["aggregation"]["direct_source_years"] + cfg["aggregation"]["mixed_source_years"])
    final_configured_year = max(years_to_use)
    year_groups = {}
    with clean_path.open(encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        fields = reader.fieldnames or []
        outfields = fields
        audit_fields = ["valid", "year", "source", "source_observation_count", "duplicate_source_rows", "conflicting_duplicate_times", *[f"{f}_valid_source_count" for f in AGGREGATED_FIELDS], "interpolated"]
        with output_path.open("w", encoding="utf-8-sig", newline="") as fout, aggregation_audit_path.open("w", encoding="utf-8-sig", newline="") as audit:
            output_writer = csv.DictWriter(fout, fieldnames=outfields); output_writer.writeheader()
            audit_writer = csv.DictWriter(audit, fieldnames=audit_fields); audit_writer.writeheader()
            current_year = None
            bucket = []
            def flush():
                if current_year in years_to_use:
                    process_year(current_year, bucket, fields, cfg, output_writer, audit_writer, stats, final_configured_year)
            for row in reader:
                dt = parse_time(row.get(cfg["source"]["timestamp_column"], ""), cfg["source"]["timestamp_format"])
                year = dt.year if dt else None
                if year != current_year:
                    flush()
                    current_year = year
                    bucket = []
                if year in years_to_use:
                    bucket.append(row)
            flush()

    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    report = [
        "# 20 分钟聚合报告", "",
        f"输入清洗表：`data/interim/cnc_clean.csv`（{clean_rows:,} 行）。",
        f"聚合前纳入年份（2007–2026）源记录：{stats['eligible_source_rows']:,} 行；聚合后 20 分钟网格：{stats['output_rows']:,} 行。",
        f"被排除年份（早于 {cfg['aggregation']['excluded_years_before']}）：1994–2006；排除是因为当前未指定这些小时/稀疏年份的插值或重采样规则。",
        "",
        "## 配置规则", "",
        "- 目标频率 UTC 20 分钟，锚点为每小时 :15、:35、:55。",
        "- 2007–2018：目标时刻 `t` 使用 `t-15、t-10、t-5、t` 四个 5 分钟候选观测；每个字段至少 2 个有效值才写入聚合值，否则写 `NaN`。",
        "- `sknt、tmpf、dwpf、relh、alti` 使用算术平均；`drct` 使用 sin/cos 矢量平均并转回 0–360 度。",
        "- 2019–2021、2023–2026：目标时刻存在记录时直接使用；目标网格缺记录时仍输出该网格行，数值字段为 `NaN`。",
        "- 2022：目标时刻存在记录则直接使用；没有目标时刻记录则回退到上述四点聚合。",
        "- 不插值、不归一化、不构造窗口、不训练模型。完全相同的重复源行折叠；同一时刻冲突时保留输入顺序的第一行并在审计中标记。",
        "- 聚合字段的缺失值在输出 CSV 中写为 `NaN`；其他非聚合字段只从目标时刻的原始行复制，缺行时留空。", "",
        "## 来源记录数", "", "|来源|目标网格行数|", "|---|---:|"]
    for method, count in sorted(stats["source_methods"].items()):
        report.append(f"|{method}|{count:,}|")
    report += ["", "插值来源记录：0。网格内没有直接记录且不适用聚合的时刻仍保留为 `no_source`/`NaN`，没有填造数据。", "",
        "## 关键字段缺失率", "",
        "输入缺失率仅在纳入的 2007–2026 年源记录上计算；输出缺失率按聚合后的全部目标网格行计算（包含时间缺口），两侧分母不同，变化用于观察可用性，不作为同分布对比。", "",
        "|字段|输入有效数|输入缺失率|输出有效数|输出缺失率|变化（百分点）|", "|---|---:|---:|---:|---:|---:|"]
    for field in AGGREGATED_FIELDS:
        source_n = stats["source_field_rows"][field]
        output_n = stats["output_field_rows"][field]
        input_rate = stats["source_field_missing"][field] / source_n if source_n else 0
        output_rate = stats["output_field_missing"][field] / output_n if output_n else 0
        report.append(f"|{field}|{source_n-stats['source_field_missing'][field]:,}|{input_rate:.2%}|{output_n-stats['output_field_missing'][field]:,}|{output_rate:.2%}|{(output_rate-input_rate)*100:+.2f}|")
    report += ["", "## 审计与输出", "",
        f"重复源行（落在输出时刻使用的候选时刻中）：{stats['duplicate_source_rows']:,}；冲突重复时间：{stats['conflicting_duplicate_times']:,}。详情按输出目标时间写入 `data/interim/aggregation_audit.csv`。",
        "- `data/interim/cnc_clean_20min.csv`：20 分钟清洗/聚合数据集。",
        "- `data/interim/aggregation_audit.csv`：每个目标时刻的来源方式、有效源观测数、重复/冲突标记和逐字段有效源值数量。"]
    (ROOT / "reports" / "aggregation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (ROOT / "reports" / "cleaning_report.md").write_text(
        "# 清洗报告\n\n清洗规则来自 `configs/data_pipeline.yaml`。本轮保守清洗未删除、插补、单位转换或归一化原始观测。\n\n"
        f"清洗表行数：{clean_rows:,}。20 分钟数据集与聚合规则见 `reports/aggregation_report.md`。\n", encoding="utf-8")
    print(f"Wrote {output_path} ({stats['output_rows']:,} rows) and {aggregation_audit_path}")


if __name__ == "__main__":
    main()
