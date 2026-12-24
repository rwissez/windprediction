"""Split the audited 20-minute CNC dataset into train/validation/test/reference."""
from __future__ import annotations

import csv
import hashlib
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

from pipeline_common import ROOT, load_config, write_json


KEY_FIELDS = ("sknt", "drct", "tmpf", "dwpf", "relh", "alti")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)


def is_valid_number(value, missing_tokens):
    if value is None or value.strip() in missing_tokens or value.strip().lower() == "nan":
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def main():
    cfg = load_config()
    source = ROOT / cfg["split"]["source_file"]
    audit_source = ROOT / "data" / "interim" / "aggregation_audit.csv"
    if not source.exists():
        raise SystemExit("Run python src/clean_data.py first to create cnc_clean_20min.csv.")
    if not audit_source.exists():
        raise SystemExit("Aggregation audit is missing; rerun python src/clean_data.py first.")

    bounds_raw = cfg["split"]["boundaries"]
    bounds = {name: (parse_utc(start), parse_utc(end)) for name, (start, end) in bounds_raw.items()}
    ordered_bounds = sorted(bounds.items(), key=lambda x: x[1][0])
    for (left_name, (_, left_end)), (right_name, (right_start, _)) in zip(ordered_bounds, ordered_bounds[1:]):
        if left_end > right_start:
            raise SystemExit(f"Split intervals overlap: {left_name} and {right_name}.")

    outdir = ROOT / "data" / "processed"
    outdir.mkdir(parents=True, exist_ok=True)
    missing_tokens = set(cfg["source"]["missing_tokens"])
    fmt = cfg["source"]["timestamp_format"]
    tolerance = int(cfg["split"]["cadence_tolerance_minutes"])
    stats = {name: {
        "rows": 0, "first": None, "last": None, "years": Counter(),
        "cadence_intervals": Counter(), "intervals_within_tolerance": 0,
        "valid_field_counts": Counter(), "missing_field_counts": Counter(),
        "aggregation_sources": Counter(), "grid_aligned_rows": 0,
    } for name in bounds}
    temp_paths = {}
    writers = {}
    handles = {}
    fields = None

    try:
        with source.open(encoding="utf-8-sig", newline="") as fin, audit_source.open(encoding="utf-8-sig", newline="") as faudit:
            data_reader = csv.DictReader(fin)
            audit_reader = csv.DictReader(faudit)
            fields = data_reader.fieldnames or []
            if cfg["source"]["timestamp_column"] not in fields:
                raise SystemExit("Timestamp column missing from 20-minute data.")
            for name in bounds:
                final_path = outdir / f"{name}_20min.csv"
                temp_path = final_path.with_suffix(final_path.suffix + ".tmp")
                temp_paths[name] = (temp_path, final_path)
                handle = temp_path.open("w", encoding="utf-8-sig", newline="")
                handles[name] = handle
                writers[name] = csv.DictWriter(handle, fieldnames=fields)
                writers[name].writeheader()

            for row_index, (row, audit_row) in enumerate(zip(data_reader, audit_reader), start=2):
                raw_time = row.get(cfg["source"]["timestamp_column"], "")
                try:
                    dt = datetime.strptime(raw_time, fmt)
                except ValueError:
                    continue
                if audit_row.get("valid") != raw_time:
                    raise SystemExit(f"Aggregation audit/data row mismatch at source row {row_index}.")
                for name, (start, end) in bounds.items():
                    if start <= dt < end:
                        st = stats[name]
                        writers[name].writerow(row)
                        st["rows"] += 1
                        st["first"] = st["first"] or dt.isoformat() + "Z"
                        st["last"] = dt.isoformat() + "Z"
                        st["years"][str(dt.year)] += 1
                        if dt.minute in (15, 35, 55) and dt.second == 0:
                            st["grid_aligned_rows"] += 1
                        if st["rows"] > 1:
                            previous_dt = st["previous_dt"]
                            delta = int((dt - previous_dt).total_seconds() / 60)
                            st["cadence_intervals"][delta] += 1
                            if abs(delta - 20) <= tolerance:
                                st["intervals_within_tolerance"] += 1
                        st["previous_dt"] = dt
                        method = audit_row.get("source", "unknown")
                        st["aggregation_sources"][method] += 1
                        for field in KEY_FIELDS:
                            if is_valid_number(row.get(field), missing_tokens):
                                st["valid_field_counts"][field] += 1
                            else:
                                st["missing_field_counts"][field] += 1
                        break
        for handle in handles.values():
            handle.close()
        handles.clear()

        # Validate cadence before promoting temporary files to final split outputs.
        violations = []
        for name, st in stats.items():
            interval_count = sum(st["cadence_intervals"].values())
            within = st["intervals_within_tolerance"]
            st["cadence_consistency_rate"] = within / interval_count if interval_count else 1.0
            st["grid_alignment_rate"] = st["grid_aligned_rows"] / st["rows"] if st["rows"] else 0.0
            st["interval_distribution_minutes"] = dict(sorted(st["cadence_intervals"].items()))
            st["cadence_validation_passed"] = within == interval_count
            if not st["cadence_validation_passed"]:
                violations.append((name, dict(st["cadence_intervals"])))
            if st["rows"]:
                st["field_missing_rates"] = {
                    field: st["missing_field_counts"][field] / st["rows"] for field in KEY_FIELDS
                }
                st["field_valid_rates"] = {
                    field: st["valid_field_counts"][field] / st["rows"] for field in KEY_FIELDS
                }
        if violations:
            raise SystemExit(f"20-minute cadence validation failed: {violations}")
        for temp_path, final_path in temp_paths.values():
            os.replace(temp_path, final_path)
    finally:
        for handle in handles.values():
            handle.close()
        # Keep no partial split outputs when validation fails.
        if any(not st.get("cadence_validation_passed", False) for st in stats.values() if st["rows"]):
            for temp_path, _ in temp_paths.values():
                if temp_path.exists():
                    temp_path.unlink()

    target_date = cfg.get("target_timeline", {}).get("start", "2026-10-10T00:15:00Z")[:10]
    target_day = datetime.fromisoformat(target_date)
    test_start, test_end = bounds["test"]
    test_covers_target = test_start <= target_day < test_end
    manifest = {
        "timezone": "UTC", "source_file": str(source.relative_to(ROOT)),
        "source_sha256": sha256(source), "aggregation_audit_sha256": sha256(audit_source),
        "target_frequency": "20min", "cadence_tolerance_minutes": tolerance,
        "boundaries": bounds_raw, "end_exclusive": True, "fields": fields,
        "reference_participates_in_training": False,
        "test_covers_target_date": test_covers_target,
        "splits": {},
    }
    lines = [
        "# 20 分钟数据集切分报告", "",
        "切分输入为 `data/interim/cnc_clean_20min.csv`；区间采用 UTC 左闭右开。",
        f"粒度检查容差为 20 分钟 ±{tolerance} 分钟；所有集合均在通过间隔验证后才写入正式文件。",
        "20 分钟覆盖率列表示相邻时间戳间隔落在 18–22 分钟范围内的比例；字段覆盖率按该集合行数为分母。", "",
        "|集合|边界|行数|实际首末时间|相邻间隔分布(分)|20分钟覆盖率|网格锚点率|", "|---|---|---:|---|---|---:|---:|"]
    for name, (start, end) in ordered_bounds:
        st = stats[name]
        final_path = temp_paths[name][1]
        st["sha256"] = sha256(final_path)
        st["years"] = dict(sorted(st["years"].items()))
        st["aggregation_sources"] = dict(sorted(st["aggregation_sources"].items()))
        st["valid_field_counts"] = dict(st["valid_field_counts"])
        st["missing_field_counts"] = dict(st["missing_field_counts"])
        manifest["splits"][name] = {
            k: v for k, v in st.items() if k not in ("previous_dt", "cadence_intervals", "intervals_within_tolerance", "grid_aligned_rows")
        }
        interval_text = ", ".join(f"{k}:{v}" for k, v in sorted(st["interval_distribution_minutes"].items())) or "无"
        lines.append(f"|{name}|{start.isoformat()} – {end.isoformat()}|{st['rows']:,}|{st['first']} – {st['last']}|{interval_text}|{st['cadence_consistency_rate']:.2%}|{st['grid_alignment_rate']:.2%}|")
    lines += ["", "## 关键字段缺失率", "", "|集合|sknt|drct|tmpf|dwpf|relh|alti|", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in bounds:
        st = stats[name]
        lines.append("|" + name + "|" + "|".join(f"{st['field_missing_rates'][field]:.2%}" for field in KEY_FIELDS) + "|")
    lines += ["", "## 来源构成与训练使用", ""]
    for name in bounds:
        st = stats[name]
        source_text = ", ".join(f"{k} {v:,}" for k, v in st["aggregation_sources"].items()) or "无"
        role = "仅供分析，不参与训练" if name == "reference" else ""
        lines.append(f"- **{name}**：{source_text}。{role}")
    train_dist = stats["train"]["interval_distribution_minutes"]
    ref_dist = stats["reference"]["interval_distribution_minutes"]
    lines += ["", "## 训练集与参考集粒度差异", "",
        f"目标时间网格层面：训练集间隔分布为 `{train_dist}`，参考集为 `{ref_dist}`；两者均已通过 20±2 分钟检查。",
        "来源层面：训练集主要由 5 分钟源记录聚合；参考集由原始 20 分钟记录与 2022 年混合策略生成。来源制度不同，参考集只作分析用途。", "",
        "## 测试集目标日期覆盖", "",
        f"测试集是否包含 {target_date}：{'是' if test_covers_target else '否'}。",
        f"测试集实际最后时间为 {stats['test']['last']}；测试边界为 `{bounds_raw['test'][0]}` 至 `{bounds_raw['test'][1]}`（结束不含）。", "",
        "## 输出文件", ""]
    for name in bounds:
        lines.append(f"- `data/processed/{name}_20min.csv`")
    lines.append("- `data/processed/split_manifest.json`")
    (ROOT / "reports" / "2_split_20min_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(outdir / "split_manifest.json", manifest)
    print("Wrote train_20min.csv, validation_20min.csv, test_20min.csv, reference_20min.csv and updated split manifest.")


if __name__ == "__main__":
    main()
