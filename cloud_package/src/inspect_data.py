"""Inventory input CSVs, preserve source data, and merge without silent deduplication."""
from __future__ import annotations

import csv
import hashlib
import json
import heapq
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from pipeline_common import ROOT, load_config, source_files


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_valid(value, fmt):
    # Fast path for the IEM minute timestamp used by this source.
    if fmt == "%Y-%m-%d %H:%M" and len(value) == 16:
        try:
            return datetime(int(value[0:4]), int(value[5:7]), int(value[8:10]), int(value[11:13]), int(value[14:16]))
        except ValueError:
            return None
    try:
        return datetime.strptime(value, fmt)
    except (ValueError, TypeError):
        return None


def main():
    cfg = load_config()
    files = source_files(cfg)
    missing_tokens = set(cfg["source"]["missing_tokens"])
    enc = cfg["source"]["encoding"]
    fields_union, file_schemas = [], {}
    field_stats = defaultdict(Counter)
    annual = defaultdict(lambda: defaultdict(Counter))
    annual_times = defaultdict(lambda: [None, None])
    annual_valid = Counter()
    annual_duplicate_times = Counter()
    annual_reversals = Counter()
    annual_field_times = defaultdict(lambda: defaultdict(list))
    annual_all_times = defaultdict(list)
    annual_field_rows = defaultdict(Counter)
    inventory = []
    timestamp_column = cfg["source"]["timestamp_column"]
    timestamp_format = cfg["source"]["timestamp_format"]

    chunk_paths = []
    sort_chunk = []
    fast_single_sorted = len(files) == 1
    CHUNK_SIZE = 25000

    def flush_chunk():
        if not sort_chunk:
            return
        sort_chunk.sort(key=lambda x: x[:4])
        chunk = ROOT / "data" / "interim" / f".sort_chunk_{len(chunk_paths):04d}.jsonl"
        chunk.parent.mkdir(parents=True, exist_ok=True)
        with chunk.open("w", encoding="utf-8") as cf:
            for station, ts, source, rownum, row in sort_chunk:
                cf.write(json.dumps([station, ts, source, rownum, row], ensure_ascii=False) + "\n")
        chunk_paths.append(chunk)
        sort_chunk.clear()

    for path in files:
        if not path.exists():
            raise SystemExit(f"Input file does not exist: {path}")
        with path.open(encoding=enc, newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            file_schemas[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = fields
            for name in fields:
                if name not in fields_union:
                    fields_union.append(name)
            local_rows = 0
            parsed_times = []
            stations = Counter()
            previous_input_time = None
            input_seen = Counter()
            for rownum, row in enumerate(reader, start=2):
                local_rows += 1
                normalized = {name: row.get(name, "") or "" for name in fields_union}
                # Preserve values as read. Missing columns in a batch become empty cells.
                stations[normalized.get("station", "")] += 1
                year = "unknown"
                raw_time = normalized.get(timestamp_column, "")
                dt = None
                try:
                    dt = parse_valid(raw_time, timestamp_format)
                    if dt is None:
                        raise ValueError(raw_time)
                    parsed_times.append(dt)
                    year = str(dt.year)
                    annual_valid[(path.name, year)] += 1
                    annual_all_times[(path.name, year)].append(dt)
                    if input_seen[dt] > 0:
                        annual_duplicate_times[(path.name, year)] += 1
                    input_seen[dt] += 1
                    if previous_input_time is not None and dt < previous_input_time:
                        annual_reversals[(path.name, year)] += 1
                    previous_input_time = dt
                    bounds = annual_times[(path.name, year)]
                    bounds[0] = dt if bounds[0] is None or dt < bounds[0] else bounds[0]
                    bounds[1] = dt if bounds[1] is None or dt > bounds[1] else bounds[1]
                except (ValueError, TypeError):
                    field_stats[(path.name, timestamp_column)]["invalid_time"] += 1
                for name in fields_union:
                    val = normalized.get(name, "")
                    if name not in fields:
                        continue
                    st = field_stats[(path.name, name)]
                    st["records"] += 1
                    if val.strip() not in missing_tokens:
                        st["non_missing"] += 1
                        if name in {"sknt", "drct", "tmpf", "dwpf", "relh", "alti"} and dt is not None:
                            annual_field_times[(path.name, year)][name].append((dt, val.strip()))
                    annual_field_rows[(path.name, year)][name] += 1
                    ast = annual[(path.name, year)][name]
                    ast["records"] += 1
                    if val.strip() not in missing_tokens:
                        ast["non_missing"] += 1
                # Store source coordinates with the row for an external stable sort.
                if not fast_single_sorted:
                    sort_chunk.append((normalized.get("station", ""), raw_time, path.name, rownum, normalized))
                    if len(sort_chunk) >= CHUNK_SIZE:
                        flush_chunk()
            dates = sorted(parsed_times)
            inventory.append({
                "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "sha256": sha256(path), "bytes": path.stat().st_size, "rows": local_rows,
                "fields": fields, "earliest_valid": dates[0].isoformat() if dates else "",
                "latest_valid": dates[-1].isoformat() if dates else "",
                "stations": dict(stations), "invalid_timestamps": field_stats[(path.name, timestamp_column)]["invalid_time"],
            })

    if not fast_single_sorted:
        flush_chunk()

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    merged_path = interim / "cnc_merged_raw.csv"
    def records(path):
        with path.open(encoding="utf-8") as cf:
            for line in cf:
                station, ts, source_name, rownum, row = json.loads(line)
                yield station, ts, source_name, rownum, row

    with merged_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields_union, extrasaction="ignore")
        writer.writeheader()
        if fast_single_sorted:
            with files[0].open(encoding=enc, newline="") as inp:
                for row in csv.DictReader(inp):
                    writer.writerow({name: row.get(name, "") or "" for name in fields_union})
        else:
            for _, _, _, _, row in heapq.merge(*(records(p) for p in chunk_paths)):
                writer.writerow(row)
    for chunk in chunk_paths:
        chunk.unlink()

    # Per-file/year/field inventory with count, coverage, and valid timestamp accounting.
    inv_path = reports / "data_inventory.csv"
    with inv_path.open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["file", "year", "field", "records", "valid_timestamps", "non_missing", "missing_rate", "earliest_valid", "latest_valid"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for (file_name, year), mapping in sorted(annual.items()):
            year_times = annual_times[(file_name, year)]
            for field, st in mapping.items():
                n = st["records"]
                w.writerow({"file": file_name, "year": year, "field": field, "records": n,
                            "valid_timestamps": annual_valid[(file_name, year)],
                            "non_missing": st["non_missing"],
                            "missing_rate": f"{(n-st['non_missing'])/n:.8f}" if n else "",
                            "earliest_valid": year_times[0].isoformat() if year_times[0] else "",
                            "latest_valid": year_times[1].isoformat() if year_times[1] else ""})

    # Granularity summaries: global timestamp cadence plus cadence among valid values per key field.
    interval_counts = defaultdict(Counter)
    field_interval_counts = defaultdict(Counter)
    timeline_rows = []
    for (file_name, year), times in sorted(annual_all_times.items()):
        ordered = times if all(a <= b for a,b in zip(times, times[1:])) else sorted(times)
        deltas = Counter(int((b-a).total_seconds() // 60) for a,b in zip(ordered, ordered[1:]))
        interval_counts[(file_name, year)] = deltas
        mode = deltas.most_common(1)[0][0] if deltas else ""
        vals = sorted(deltas.elements())
        median = (vals[(len(vals)-1)//2] + vals[len(vals)//2])/2 if vals else ""
        timeline_rows.append({"file": file_name, "year": year,
                              "records": annual_field_rows[(file_name, year)].get("valid", 0),
                              "valid_timestamps": annual_valid[(file_name, year)],
                              "duplicate_timestamps": annual_duplicate_times[(file_name, year)],
                              "input_order_reversals": annual_reversals[(file_name, year)],
                              "first_valid": min(ordered).isoformat() if ordered else "",
                              "last_valid": max(ordered).isoformat() if ordered else "",
                              "modal_interval_minutes": mode, "median_interval_minutes": median,
                              "max_interval_minutes": max(deltas) if deltas else "",
                              "interval_distribution": json.dumps(dict(sorted(deltas.items())), ensure_ascii=False)})
        for field, field_values in annual_field_times[(file_name, year)].items():
            # Deduplicate repeated timestamps for field cadence; duplicates are reported separately.
            ft = sorted({t for t, _ in field_values})
            fd = Counter(int((b-a).total_seconds() // 60) for a,b in zip(ft, ft[1:]))
            field_interval_counts[(file_name, year, field)] = fd

    timeline_path = reports / "coverage_timeline.csv"
    with timeline_path.open("w", encoding="utf-8-sig", newline="") as f:
        cols = list(timeline_rows[0]) if timeline_rows else []
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(timeline_rows)

    gran_path = reports / "granularity_by_field.csv"
    with gran_path.open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["file", "year", "field", "records", "non_missing", "valid_value_timestamps", "modal_interval_minutes", "median_interval_minutes", "max_interval_minutes", "interval_distribution"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for (file_name, year), fields_map in sorted(annual.items()):
            for field, st in fields_map.items():
                if field in {"station", timestamp_column}: continue
                d = field_interval_counts.get((file_name, year, field), Counter())
                freq = sorted(d.elements())
                med = (freq[(len(freq)-1)//2] + freq[len(freq)//2])/2 if freq else ""
                w.writerow({"file": file_name, "year": year, "field": field, "records": st["records"], "non_missing": st["non_missing"],
                            "valid_value_timestamps": len({t for t, _ in annual_field_times[(file_name, year)].get(field, [])}),
                            "modal_interval_minutes": d.most_common(1)[0][0] if d else "", "median_interval_minutes": med,
                            "max_interval_minutes": max(d) if d else "", "interval_distribution": json.dumps(dict(sorted(d.items())) if d else {}, ensure_ascii=False)})

    # Month-level intervals make within-year cadence transitions visible.
    monthly = defaultdict(list)
    for (file_name, year), times in annual_all_times.items():
        by_month = defaultdict(list)
        for dt in times: by_month[dt.month].append(dt)
        for month, mts in by_month.items():
            mts.sort()
            ds = Counter(int((b-a).total_seconds() // 60) for a,b in zip(mts, mts[1:]))
            monthly[(file_name, year, month)] = (len(mts), ds)
    with (reports / "granularity_by_month.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["file", "year", "month", "records", "modal_interval_minutes", "median_interval_minutes", "max_interval_minutes", "interval_distribution"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for (file_name, year, month), (n, ds) in sorted(monthly.items()):
            xs = sorted(ds.elements()); median = (xs[(len(xs)-1)//2]+xs[len(xs)//2])/2 if xs else ""
            w.writerow({"file": file_name, "year": year, "month": month, "records": n,
                        "modal_interval_minutes": ds.most_common(1)[0][0] if ds else "", "median_interval_minutes": median,
                        "max_interval_minutes": max(ds) if ds else "", "interval_distribution": json.dumps(dict(sorted(ds.items())) if ds else {}, ensure_ascii=False)})

    agg_path = reports / "aggregation_feasibility.csv"
    with agg_path.open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["file", "year", "grid_points_20min", "observed_valid_times", "exact_grid_matches", "missing_grid_points", "grid_match_rate", "wind_valid_grid_points", "wind_grid_coverage", "aggregation_from_finer_cadence"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for (file_name, year), times in sorted(annual_all_times.items()):
            unique_times = sorted(set(times))
            if not unique_times: continue
            grid_start = unique_times[0].replace(minute=15, second=0, microsecond=0)
            while grid_start < unique_times[0]: grid_start += timedelta(minutes=20)
            # Count direct matches on the template-aligned :15/:35/:55 20-minute grid.
            from datetime import timedelta
            grid = set(); t = grid_start
            end = unique_times[-1]
            while t <= end:
                grid.add(t); t += timedelta(minutes=20)
            observed = set(unique_times)
            direct = len(grid & observed)
            wind_times = {t for t, _ in annual_field_times[(file_name, year)].get("sknt", [])}
            wind_direct = len(grid & wind_times)
            w.writerow({"file": file_name, "year": year, "grid_points_20min": len(grid), "observed_valid_times": len(observed),
                        "exact_grid_matches": direct, "missing_grid_points": len(grid)-direct,
                        "grid_match_rate": f"{direct/len(grid):.6f}" if grid else "",
                        "wind_valid_grid_points": wind_direct, "wind_grid_coverage": f"{wind_direct/len(grid):.6f}" if grid else "",
                        "aggregation_from_finer_cadence": "not assessed; raw timestamp alignment only"})

    md = ["# CNC 时间粒度与覆盖审计", "", "时间间隔按同一年、相邻有效 `valid` 时间戳的分钟差统计；年度边界不跨年计算。重复时刻产生 0 分钟间隔。",
          "逐年完整频数分布见 `coverage_timeline.csv`；关键字段有效值之间的间隔见 `granularity_by_field.csv`；年度内部月份变化见 `granularity_by_month.csv`。", "",
          "## 年度摘要", "", "|年|记录数|覆盖|众数间隔(分)|中位数(分)|最大间隔(分)|重复|", "|---:|---:|---|---:|---:|---:|---:|"]
    for r in timeline_rows:
        md.append(f"|{r['year']}|{r['records']}|{r['first_valid']} – {r['last_valid']}|{r['modal_interval_minutes']}|{r['median_interval_minutes']}|{r['max_interval_minutes']}|{r['duplicate_timestamps']}|")
    md += ["", "## 解读限制", "", "间隔众数只能表示相邻报告时间戳最常见的差值，不能单独证明业务采样频率或仪器报告制度。缺测会把一个本来规则的频率表现为其倍数；频率变更需要进一步按月/日检查。",
          "`aggregation_feasibility.csv` 按模板的 :15/:35/:55 时间锚点，计算原始时刻与 20 分钟网格的直接匹配率和 `sknt` 有效覆盖；这不是聚合后的缺失率。对 5 分钟数据降采样，需要另定每个 :15/:35/:55 时间箱的成员范围、风速统计量和最低有效观测数。", "",
           "## 当前建议", "", "暂不按年份直接划分训练/验证/测试。先依据目标模板确定 20 分钟时间箱边界与预测起报时间，再比较各候选时段按同一规则重采样后的目标可用率；跨频率年份可作为降采样候选，但应报告聚合前后样本覆盖。"]
    (reports / "granularity_report.md").write_text("\n".join(md)+"\n", encoding="utf-8")

    duplicate_counts = Counter()
    duplicates = []
    # Detect duplicate keys in the already time-sorted output, retaining all rows.
    previous_key = None
    with merged_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row.get(k, "") for k in cfg["deduplication"]["key"])
            duplicate_counts[key] += 1
            if key == previous_key:
                duplicates.append({"source_file": "merged_input", "source_row": "", **row})
            previous_key = key
    dup_path = interim / "duplicate_conflicts.csv"
    with dup_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_file", "source_row", *fields_union])
        w.writeheader(); w.writerows(duplicates)

    merged_rows = sum(info["rows"] for info in inventory)
    report = ["# CNC 数据清点与合并报告", "", f"输入文件数：{len(files)}", f"合并行数：{merged_rows}",
              f"合并字段数：{len(fields_union)}", f"时间字段：{timestamp_column}（解析格式 `{timestamp_format}`；配置时区 `{cfg['source']['timezone']}`）",
              f"重复键额外记录数：{len(duplicates)}", "重复记录按配置保留并输出冲突明细；未静默删除。", "",
              "## 文件清单", "", "|文件|行数|时间范围|SHA-256|", "|---|---:|---|---|"]
    for info in inventory:
        report.append(f"|{info['file']}|{info['rows']}|{info['earliest_valid']} – {info['latest_valid']}|`{info['sha256']}`|")
    report += ["", "## 模式差异", "", "字段并集：" + ", ".join(fields_union), "", "每批原始表头见 `reports/source_manifest.json` 中的 `file_schemas`。",
               "原始文件没有提供单位字典，本脚本不推断单位或字段语义；需依据 IEM ASOS 字段文档人工核验后补入配置。当前只收到一个源文件，未能检查批次间字段差异。", "",
               "## 输出", "", "- `data/interim/cnc_merged_raw.csv`（原值保留，按 station/valid 排序）",
               "- `data/interim/duplicate_conflicts.csv`（重复键复核明细）", "- `reports/data_inventory.csv`（逐年逐字段覆盖率）"]
    (reports / "schema_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (reports / "source_manifest.json").write_text(json.dumps({"files": inventory, "file_schemas": file_schemas, "merged_fields": fields_union}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {merged_path} ({merged_rows:,} rows); duplicate extras: {len(duplicates):,}")


if __name__ == "__main__":
    main()
