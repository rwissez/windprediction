"""Flag data quality concerns without changing or removing source values."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from pipeline_common import ROOT, load_config


def main():
    cfg = load_config()
    source = ROOT / "data" / "interim" / "cnc_merged_raw.csv"
    if not source.exists():
        raise SystemExit("Run python src/inspect_data.py first.")
    flags_path = ROOT / "data" / "interim" / "cnc_quality_flags.csv"
    report_path = ROOT / "reports" / "data_quality_report.md"
    tokens = set(cfg["source"]["missing_tokens"])
    bounds = cfg["quality"]["plausible_review_ranges"]
    counts, yearly = Counter(), defaultdict(Counter)
    with source.open(encoding="utf-8-sig", newline="") as f, flags_path.open("w", encoding="utf-8-sig", newline="") as out:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        extra = ["invalid_time", "non_target_station", "duplicate_time", "time_reversal"]
        for col in bounds:
            extra += [f"{col}_outside_review_range"]
        extra += ["gust_lt_sknt", "dewpoint_gt_temperature", "relh_outside_0_100"]
        writer = csv.DictWriter(out, fieldnames=fields + extra, extrasaction="ignore")
        writer.writeheader()
        seen = Counter(); previous = None
        for row in reader:
            flags = {k: 0 for k in extra}
            raw = row.get("valid", "")
            try:
                dt = datetime.strptime(raw, cfg["source"]["timestamp_format"])
                year = str(dt.year)
            except ValueError:
                dt, year = None, "unknown"
                flags["invalid_time"] = 1
            if row.get("station") != cfg["source"]["station"]:
                flags["non_target_station"] = 1
            key = (row.get("station"), raw)
            if seen[key]:
                flags["duplicate_time"] = 1
            seen[key] += 1
            if dt is not None and previous is not None and dt < previous:
                flags["time_reversal"] = 1
            if dt is not None:
                previous = dt
            nums = {}
            for col, (lo, hi) in bounds.items():
                val = row.get(col, "")
                try:
                    n = float(val) if val not in tokens else None
                except ValueError:
                    n = None
                nums[col] = n
                if n is not None and not (lo <= n <= hi):
                    flags[f"{col}_outside_review_range"] = 1
            if nums.get("gust") is not None and nums.get("sknt") is not None and nums["gust"] < nums["sknt"]:
                flags["gust_lt_sknt"] = 1
            try:
                if float(row.get("dwpf", "")) > float(row.get("tmpf", "")):
                    flags["dewpoint_gt_temperature"] = 1
            except (ValueError, TypeError):
                pass
            try:
                rh = float(row.get("relh", ""))
                flags["relh_outside_0_100"] = int(not 0 <= rh <= 100)
            except (ValueError, TypeError):
                pass
            writer.writerow({**row, **flags})
            for k, v in flags.items():
                counts[k] += v
                yearly[year][k] += v
    lines = ["# CNC 数据质量检查报告", "", "本阶段只增加标记，不删除、不插补、不覆盖测量值。阈值是宽松的复核筛查界限，不代表确认错误。", "",
             "## 标记数量", "", "|标记|记录数|", "|---|---:|"]
    lines.extend(f"|{k}|{v:,}|" for k, v in counts.items())
    lines += ["", "## 年度覆盖摘要", "", "逐年逐字段记录数、非空数及缺失率见 `reports/data_inventory.csv`。",
              "时间间隔存在多种报告频率；应根据预测任务选定规则频率后再构造窗口。温度、风速等源值以字符串原样保留；M/T 等特殊标记尚未解释或转换。", "",
              "## 输出", "", "- `data/interim/cnc_quality_flags.csv`（原始列加标记列）",
              "- 本报告不对 METAR 的单位/特殊编码做数值转换；原始文本与编码均保留以便复核。"]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {flags_path}; flags: {sum(counts.values()):,}")


if __name__ == "__main__":
    main()
