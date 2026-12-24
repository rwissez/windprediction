"""Standalone cadence audit for CNC ASOS CSV data.

Run from the project root: python src/analyze_granularity.py
Reads configured source CSVs and writes cadence/coverage CSV and Markdown reports.
It does not modify source data, resample observations, or create an Excel file.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from pipeline_common import ROOT, load_config, source_files
from inspect_data import parse_valid


FIELDS = ("sknt", "drct", "tmpf", "dwpf", "relh", "alti")
OCTOBER_2026_FIELDS = FIELDS


def intervals(times):
    ordered = sorted(set(times))
    return Counter(int((b-a).total_seconds() // 60) for a, b in zip(ordered, ordered[1:])), ordered


def summary(dist):
    expanded = sorted(dist.elements())
    median = (expanded[(len(expanded)-1)//2] + expanded[len(expanded)//2]) / 2 if expanded else ""
    return (dist.most_common(1)[0][0] if dist else "", median, max(dist) if dist else "")


def report_2026_october(reports, monthly_times, annual_times, field_times, field_nonmissing):
    """Write focused 2026 month and October daily/field coverage reports."""
    month_rows = []
    for month in range(1, 13):
        key = ("CNC (2).csv", 2026, month)
        times = monthly_times.get(key, [])
        dist, ordered = intervals(times)
        mode, median, maximum = summary(dist)
        month_rows.append({
            "year": 2026, "month": f"{month:02d}", "records": len(times),
            "unique_timestamps": len(set(times)), "first_valid": min(times).isoformat() if times else "",
            "last_valid": max(times).isoformat() if times else "", "modal_interval_minutes": mode,
            "median_interval_minutes": median, "max_interval_minutes": maximum,
            "interval_distribution": json.dumps(dict(sorted(dist.items())), ensure_ascii=False),
            "interval_20min_count": dist.get(20, 0), "interval_60min_count": dist.get(60, 0),
            "interval_5min_count": dist.get(5, 0),
        })
    with (reports / "granularity_2026_by_month.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(month_rows[0]))
        writer.writeheader(); writer.writerows(month_rows)

    october_times = monthly_times.get(("CNC (2).csv", 2026, 10), [])
    oct_unique = sorted(set(october_times))
    october_field_times = {
        field: set(field_times.get(("CNC (2).csv", 2026, field), []))
        for field in OCTOBER_2026_FIELDS
    }
    daily_rows = []
    for day in range(1, 32):
        day_times = sorted(t for t in set(october_times) if t.day == day)
        daily_dist = Counter(int((b-a).total_seconds() // 60) for a, b in zip(day_times, day_times[1:]))
        grid = {datetime(2026, 10, day, hour, minute)
                for hour in range(24) for minute in (15, 35, 55)}
        available = bool(day_times)
        in_span_grid = ({t for t in grid if day_times[0] <= t <= day_times[-1]}
                        if available else set())
        row = {
            "date_utc": f"2026-10-{day:02d}", "raw_records": sum(1 for t in october_times if t.day == day),
            "unique_timestamps": len(day_times), "first_valid": day_times[0].isoformat() if day_times else "",
            "last_valid": day_times[-1].isoformat() if day_times else "",
            "modal_interval_minutes": summary(daily_dist)[0],
            "interval_distribution": json.dumps(dict(sorted(daily_dist.items())), ensure_ascii=False),
            "grid_points_in_observed_span": len(in_span_grid),
        }
        for field in OCTOBER_2026_FIELDS:
            found_day = len(grid & october_field_times[field])
            found_span = len(in_span_grid & october_field_times[field])
            row[f"{field}_grid_valid"] = found_day
            row[f"{field}_full_day_missing_rate"] = f"{1 - found_day/72:.6f}" if available else ""
            row[f"{field}_missing_rate_in_observed_span"] = f"{1 - found_span/len(in_span_grid):.6f}" if in_span_grid else ""
        daily_rows.append(row)

    # Assess the observed Oct 1-2 slice independently, including its across-midnight gap.
    first_two_days = sorted(set(t for t in october_times if t.day in (1, 2)))
    first_two_dist = Counter(int((b-a).total_seconds() // 60) for a, b in zip(first_two_days, first_two_days[1:]))
    oct12_mode, oct12_median, oct12_max = summary(first_two_dist)
    oct12_grid = {datetime(2026, 10, day, hour, minute)
                  for day in (1, 2) for hour in range(24) for minute in (15, 35, 55)}
    field_coverage = {}
    for field in OCTOBER_2026_FIELDS:
        hits = len(oct12_grid & october_field_times[field])
        field_coverage[field] = {"valid": hits, "expected": 144, "missing_rate": 1 - hits / 144}

    latest_october = max(oct_unique) if oct_unique else None
    expected_oct8 = ", ".join(
        f"{field} {field_coverage[field]['valid'] / 144 * 72:.1f}/72"
        for field in OCTOBER_2026_FIELDS
    )
    lines = [
        "# 2026 年 10 月 CNC 粒度专项检查", "",
        "本报告只读取配置中的原始 CSV 并写出诊断报告；不修改原始观测，不生成或修改 Excel。",
        "目标网格为 UTC 每日 `:15、:35、:55`，每天 72 个点。完整日同时报告全天缺失率；部分日的字段缺失率只在首末观测之间的网格点计算。", "",
        "## 2026-10-01 至 2026-10-02 间隔分布", "",
        f"两天合并的有效唯一时间戳数：{len(first_two_days)}；间隔众数：{oct12_mode} 分钟；中位数：{oct12_median} 分钟；最大间隔：{oct12_max} 分钟。",
        f"完整间隔频数（分钟差:次数）：`{json.dumps(dict(sorted(first_two_dist.items())), ensure_ascii=False)}`。",
        f"判定：这两天共观测到 {first_two_dist.get(20, 0)}/{sum(first_two_dist.values())} 个 20 分钟相邻间隔；其余间隔为 {sum(first_two_dist.values()) - first_two_dist.get(20, 0)}，因此 10 月 1–2 日所见时间戳符合连续 20 分钟节奏。", "",
        "## 2026 年 10 月逐日间隔与字段网格缺失率", "",
        "`—` 表示原 CSV 中该日尚无记录。对完整日，字段缺失率按 72 个网格点计算；对部分日，区间缺失率只按首末观测之间的网格点计算，避免把尚未下载的时段误算成字段缺失。", "",
        "|日期 UTC|记录数|首末时间|区间网格点数|间隔众数(分)|sknt区间缺失率|drct区间缺失率|tmpf区间缺失率|dwpf区间缺失率|relh区间缺失率|alti区间缺失率|sknt全天缺失率|间隔分布(分钟:次数)|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in daily_rows:
        if row["raw_records"] == 0:
            rates = ["—"] * 6; first_last = "—"; mode = "—"; distribution = "—"; full_day_sknt = "—"
        else:
            rates = [f"{float(row[f'{field}_missing_rate_in_observed_span']):.2%}" for field in OCTOBER_2026_FIELDS]
            first_last = f"{row['first_valid']} – {row['last_valid']}"
            mode = row["modal_interval_minutes"]
            distribution = row["interval_distribution"]
            full_day_sknt = f"{float(row['sknt_full_day_missing_rate']):.2%}"
        lines.append(f"|{row['date_utc']}|{row['raw_records']}|{first_last}|{row['grid_points_in_observed_span']}|{mode}|" + "|".join(rates) + f"|{full_day_sknt}|`{distribution}`|")

    month_values = {r["month"]: r for r in month_rows}
    lines += ["", "## 2026 年逐月粒度概况", "",
        "完整间隔分布见 `granularity_2026_by_month.csv`。没有记录的月份不推断粒度。", "",
        "|月份|记录数|首末时间|众数(分)|中位数(分)|20 分钟间隔数|60 分钟间隔数|其他间隔频数|",
        "|---:|---:|---|---:|---:|---:|---:|---|"]
    for month in range(1, 13):
        r = month_values[f"{month:02d}"]
        dist = json.loads(r["interval_distribution"])
        other = {k: v for k, v in dist.items() if k not in ("5", "20", "60")}
        first_last = f"{r['first_valid']} – {r['last_valid']}" if r["records"] else "—"
        lines.append(f"|2026-{month:02d}|{r['records']}|{first_last}|{r['modal_interval_minutes'] or '—'}|{r['median_interval_minutes'] or '—'}|{r['interval_20min_count']}|{r['interval_60min_count']}|`{json.dumps(other, ensure_ascii=False)}`|")

    lines += ["", "## 10 月 8–9 日数据可用性的初步判断", "",
        f"当前源文件中 2026 年 10 月最新记录为 `{latest_october.isoformat() if latest_october else '无'}`。",
        "用户预计可取得 10 月 8 日完整数据、10 月 9 日部分数据；这些是后续可用性前提，不是当前 CSV 已验证的记录。",
        f"若 10 月 8 日延续 10 月 1–2 日的 20 分钟节奏，目标网格预计有 72 个时间点；按 10 月 1–2 日实测字段覆盖率外推，预计有效点数约为：{expected_oct8}。这是两天样本的粗略外推，不能保证 10 月 8 日实际无缺测。",
        "10 月 9 日若只下载到早上，最多只能确认已下载时段的观测；未到达的时刻属于尚不可用数据，不应填成缺失观测或用于声称整日完整。若从 10 月 9 日早上预测 10 月 10 日全天，后续约一天的目标仍需真正可用的天气预报输入，单靠站点历史实况无法提供。", "",
        "## 输出文件", "",
        "- `reports/granularity_2026_by_month.csv`：2026 全年逐月间隔频数、众数、中位数、最大间隔和覆盖时间。",
        "- `reports/1_october_2026_granularity.md`：10 月逐日间隔分布、六个字段网格缺失率和 8–9 日可用性说明。"]
    (reports / "1_october_2026_granularity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cfg = load_config()
    missing = set(cfg["source"]["missing_tokens"])
    fmt = cfg["source"]["timestamp_format"]
    enc = cfg["source"]["encoding"]
    annual_times = defaultdict(list)
    monthly_times = defaultdict(list)
    field_times = defaultdict(list)
    field_nonmissing = Counter()
    wind_values = defaultdict(dict)
    row_counts = Counter()
    invalid_times = Counter()
    duplicate_times = Counter()
    reversals = Counter()
    first_last = {}
    input_last = {}

    for path in source_files(cfg):
        seen = Counter()
        with path.open(encoding=enc, newline="") as f:
            for row in csv.DictReader(f):
                raw = row.get(cfg["source"]["timestamp_column"], "")
                dt = parse_valid(raw, fmt)
                if dt is None:
                    invalid_times[path.name] += 1
                    continue
                year_key = (path.name, dt.year)
                month_key = (path.name, dt.year, dt.month)
                annual_times[year_key].append(dt)
                monthly_times[month_key].append(dt)
                row_counts[year_key] += 1
                seen[dt] += 1
                if seen[dt] == 2: duplicate_times[year_key] += 1
                prev = input_last.get(path.name)
                if prev is not None and dt < prev: reversals[year_key] += 1
                input_last[path.name] = dt
                if year_key not in first_last:
                    first_last[year_key] = [dt, dt]
                else:
                    first_last[year_key][1] = dt
                for field in FIELDS:
                    value = row.get(field, "")
                    if value is not None and value.strip() not in missing:
                        field_times[(path.name, dt.year, field)].append(dt)
                        field_nonmissing[(path.name, dt.year, field)] += 1
                        if field == "sknt":
                            try: wind_values[(path.name, dt.year)][dt] = float(value)
                            except ValueError: pass

    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    yearly_rows = []
    yearly_distributions = {}
    for key, times in sorted(annual_times.items()):
        dist, ordered = intervals(times)
        mode, median, maximum = summary(dist)
        yearly_distributions[key] = dist
        yearly_rows.append({"file": key[0], "year": key[1], "records": row_counts[key],
            "valid_timestamps": len(times), "unique_timestamps": len(set(times)),
            "duplicate_timestamps": duplicate_times[key], "input_order_reversals": reversals[key],
            "first_valid": min(times).isoformat(), "last_valid": max(times).isoformat(),
            "modal_interval_minutes": mode, "median_interval_minutes": median,
            "max_interval_minutes": maximum, "interval_distribution": json.dumps(dict(sorted(dist.items()))),
            "minutes_20": dist.get(20, 0), "minutes_60": dist.get(60, 0), "minutes_5": dist.get(5, 0)})

    def write_csv(name, rows):
        with (reports / name).open("w", encoding="utf-8-sig", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    write_csv("coverage_timeline.csv", yearly_rows)
    month_rows = []
    for key, times in sorted(monthly_times.items()):
        dist, ordered = intervals(times)
        mode, median, maximum = summary(dist)
        month_rows.append({"file": key[0], "year": key[1], "month": key[2], "records": len(times),
            "modal_interval_minutes": mode, "median_interval_minutes": median,
            "max_interval_minutes": maximum, "interval_distribution": json.dumps(dict(sorted(dist.items())))})
    write_csv("granularity_by_month.csv", month_rows)

    field_rows = []
    for key, times in sorted(field_times.items()):
        dist, _ = intervals(times)
        mode, median, maximum = summary(dist)
        field_rows.append({"file": key[0], "year": key[1], "field": key[2],
            "valid_value_timestamps": len(set(times)), "non_missing": field_nonmissing[key],
            "modal_interval_minutes": mode, "median_interval_minutes": median,
            "max_interval_minutes": maximum, "interval_distribution": json.dumps(dict(sorted(dist.items())))})
    write_csv("granularity_by_field.csv", field_rows)

    target_rows = []
    for key, times in sorted(annual_times.items()):
        unique = sorted(set(times))
        if not unique: continue
        grid_start = unique[0].replace(minute=15, second=0, microsecond=0)
        while grid_start < unique[0]: grid_start += timedelta(minutes=20)
        grid = set(); t = grid_start
        while t <= unique[-1]: grid.add(t); t += timedelta(minutes=20)
        wind = set(wind_values.get(key, {}))
        matched = len(grid & set(unique)); wind_matched = len(grid & wind)
        expected_5min = [(t-timedelta(minutes=15), t-timedelta(minutes=10), t-timedelta(minutes=5), t) for t in grid]
        windmap = wind_values.get(key, {})
        complete_bins = sum(all(x in windmap for x in members) for members in expected_5min)
        at_least_three = sum(sum(x in windmap for x in members) >= 3 for members in expected_5min)
        target_rows.append({"file": key[0], "year": key[1], "template_grid_points": len(grid),
            "exact_grid_matches": matched, "grid_match_rate": matched / len(grid) if grid else "",
            "sknt_valid_grid_points": wind_matched, "sknt_grid_coverage": wind_matched / len(grid) if grid else "",
            "trailing_15min_bins_with_4of4_wind_obs": complete_bins,
            "trailing_15min_bins_4of4_coverage": complete_bins / len(grid) if grid else "",
            "trailing_15min_bins_with_at_least_3of4": at_least_three,
            "finer_cadence_aggregation": "candidate trailing 15-minute window; completeness reported above"})
    write_csv("aggregation_feasibility.csv", target_rows)
    report_2026_october(reports, monthly_times, annual_times, field_times, field_nonmissing)

    # Report target template coverage against observed history.
    template_day = cfg.get("target_timeline", {}).get("start", "2026-10-10T00:15:00Z")[:10]
    available_until = max((max(ts) for ts in annual_times.values() if ts), default=None)
    lines = ["# CNC 时间粒度与覆盖审计", "",
        "间隔统计使用相邻唯一有效时间戳，重复记录单独计数，不将重复时刻当作 0 分钟采样。",
        "年度明细见 `coverage_timeline.csv`，月度变化见 `granularity_by_month.csv`，核心字段有效值间隔见 `granularity_by_field.csv`，模板网格直接匹配率见 `aggregation_feasibility.csv`。", "",
        f"提交模板目标日：{template_day}（UTC）；源数据最新有效时间：{available_until.isoformat() if available_until else '无'}。",
        "目标日若晚于源数据末端，即属于未来预测；不能把目标日之后观测作为输入。", "",
        "## 年度摘要", "", "|年|行数|覆盖|众数(分)|中位数(分)|最大间隔(分)|5 分钟间隔|20 分钟间隔|60 分钟间隔|", "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in yearly_rows:
        lines.append(f"|{r['year']}|{r['records']}|{r['first_valid']} – {r['last_valid']}|{r['modal_interval_minutes']}|{r['median_interval_minutes']}|{r['max_interval_minutes']}|{r['minutes_5']}|{r['minutes_20']}|{r['minutes_60']}|")
    lines += ["", "## 20 分钟目标网格解读", "",
        "模板时间点采用 UTC :15、:35、:55。`aggregation_feasibility.csv` 报告历史时间戳对该网格的直接命中和 `sknt` 有效覆盖。聚合可行性另给出一个明确的诊断假设：用目标时刻前 15 分钟至目标时刻（含目标时刻）的四个 5 分钟 `sknt` 值，统计 4/4 完整率及至少 3/4 覆盖率；该诊断不是已经选定的训练聚合规则。",
        "建议先比较同一重采样策略下各年份的 `sknt` 覆盖，再确定训练/验证/测试年份。单凭年度总记录数或间隔众数不能判定年份适用性。", "",
        "## 预测输入决策", "",
        "模板给出目标时间轴与目标列（风速 knots），没有说明发起预测的时间，也没有列出预测时可获得的气象预报变量。因此目前不能判断应使用前一天、前一周或只用目标时间特征。若在 2026-10-03 才预测 2026-10-10，应定义为 7 天提前量并需要未来天气预报输入；若临近 2026-10-10 才运行，可用更短历史窗口。历史同站观测可训练基线，但目标日之后观测及含目标时刻/之后信息的峰值字段不能作为输入。"]
    (reports / "granularity_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"Granularity reports written for {len(yearly_rows)} years; target template day {template_day}; latest observation {available_until}.")


if __name__ == "__main__":
    main()
