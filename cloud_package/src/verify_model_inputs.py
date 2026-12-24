"""Verify that the original, flat, and TCN NPZ inputs contain identical data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline_common import ROOT


SPLITS = ("train", "validation", "test")
VARIANTS = ("original", "flat", "tcn")


def variant_path(processed: Path, split: str, variant: str) -> Path:
    suffix = {"original": "", "flat": "_flat", "tcn": "_tcn"}[variant]
    return processed / f"{split}_windows_20min{suffix}.npz"


def first_nonfinite(arr):
    bad = ~np.isfinite(arr)
    if not bad.any():
        return None, 0
    return tuple(int(i) for i in np.argwhere(bad)[0]), int(bad.sum())


def compare_exact(left, right):
    if left.shape != right.shape:
        return ("shape", left.shape, right.shape)
    same = left == right
    if same.all():
        return None
    first = tuple(int(i) for i in np.argwhere(~same)[0])
    return first, left[first].item(), right[first].item(), int((~same).sum())


def main():
    processed = ROOT / "data" / "processed"
    report_path = ROOT / "reports" / "model_inputs_verification.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    issues = []
    lines = [
        "# 模型输入文件一致性验证报告", "",
        "验证原版、FCNN 展平版与 TCN 转置版是否来自相同窗口数据。未训练模型。", "",
        "## 特征顺序", "",
    ]

    feature_path = processed / "feature_order.json"
    manifest_path = processed / "window_manifest_20min.json"
    metadata_order = None
    manifest_order = None
    try:
        feature_meta = json.loads(feature_path.read_text(encoding="utf-8"))
        metadata_order = feature_meta.get("feature_order")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_order = manifest.get("feature_order")
        if not isinstance(metadata_order, list):
            issues.append(f"`{feature_path.name}` 缺少有效的 `feature_order` 列表。")
        elif metadata_order != manifest_order:
            issues.append(
                f"特征顺序不一致：`{feature_path.name}` 为 {metadata_order}；"
                f"`{manifest_path.name}` 为 {manifest_order}。"
            )
        else:
            lines.append("- **通过**：`feature_order.json` 与窗口构造清单的特征顺序完全一致。")
            lines.append("- 顺序：`" + ", ".join(metadata_order) + "`。")
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"无法读取特征顺序元数据：{exc}")

    lines += ["", "## 各集合检查", ""]
    for split in SPLITS:
        lines += [f"### {split}", "", "| 检查项 | 结果 |", "|---|---|"]
        paths = {v: variant_path(processed, split, v) for v in VARIANTS}
        missing = [p.name for p in paths.values() if not p.exists()]
        if missing:
            msg = f"{split} 缺少文件：{', '.join(missing)}。"
            issues.append(msg)
            lines.append(f"| 文件完整性 | **失败**：{msg} |")
            lines.append("")
            continue

        # Read one set at a time to keep memory use bounded.
        with np.load(paths["original"], allow_pickle=False) as base_npz:
            if "X" not in base_npz or "y" not in base_npz:
                missing_keys = [key for key in ("X", "y") if key not in base_npz]
                msg = f"{paths['original'].name} 缺少字段 {missing_keys}。"
                issues.append(msg)
                lines.append(f"| 原版文件字段 | **失败**：{msg} |")
                lines.append("")
                continue
            base_x = base_npz["X"]
            base_y = base_npz["y"]
            base_feature_names = base_npz["feature_names"].tolist() if "feature_names" in base_npz else None
            if base_feature_names is not None and metadata_order is not None and base_feature_names != metadata_order:
                msg = (f"{paths['original'].name}: feature_names 与 feature_order.json 不一致；"
                       f"NPZ={base_feature_names}，JSON={metadata_order}。")
                issues.append(msg)
                lines.append(f"| 特征顺序 / 原版 | **失败**：{msg} |")
            elif base_feature_names is not None:
                lines.append("| 原版特征顺序 | **通过**：与 feature_order.json 一致 |")
            else:
                lines.append("| 原版特征顺序 | 未在原版 NPZ 中提供 feature_names；已与窗口清单比对元数据 |")

            if base_x.ndim != 3 or base_x.shape[1:] != (72, 11):
                msg = f"{paths['original'].name} 字段 X 形状应为 (N,72,11)，实际为 {base_x.shape}。"
                issues.append(msg)
                lines.append(f"| 原版 X 形状 | **失败**：{msg} |")
                lines.append("")
                continue

            counts = {"original": len(base_x)}
            variant_npz = {}
            for variant in ("flat", "tcn"):
                z = np.load(paths[variant], allow_pickle=False)
                variant_npz[variant] = z
                if "X" not in z or "y" not in z:
                    msg = f"{paths[variant].name} 缺少 X 或 y 字段。"
                    issues.append(msg)
                    lines.append(f"| {variant} 文件字段 | **失败**：{msg} |")
                    continue
                counts[variant] = len(z["X"])

            all_y = {"original": base_y}
            for variant, z in variant_npz.items():
                if "y" in z:
                    all_y[variant] = z["y"]

            count_ok = len(counts) == 3 and len(set(counts.values())) == 1 and len(base_y) == len(base_x)
            if count_ok:
                lines.append(f"| 样本量 | **通过**：三个版本均为 {len(base_x):,}，X/y 行数匹配 |")
            else:
                msg = f"样本量不一致：X 行数={counts}；原版 y={len(base_y)}。"
                issues.append(f"{split}: {msg}")
                lines.append(f"| 样本量 | **失败**：{msg} |")

            for variant, arr in (("original", base_x),):
                index, number, = first_nonfinite(arr)
                if index is None:
                    lines.append(f"| {variant} X 有限值 | **通过**：无 NaN / Inf |")
                else:
                    msg = f"{paths[variant].name} 字段 X 在索引 {index} 有非有限值（共 {number} 个）。"
                    issues.append(msg)
                    lines.append(f"| {variant} X 有限值 | **失败**：{msg} |")
            idx, number = first_nonfinite(base_y)
            if idx is None:
                lines.append("| original y 有限值 | **通过**：无 NaN / Inf |")
            else:
                msg = f"{paths['original'].name} 字段 y 在样本 {idx[0]} 有非有限值（共 {number} 个）。"
                issues.append(msg)
                lines.append(f"| original y 有限值 | **失败**：{msg} |")

            flat_z = variant_npz.get("flat")
            if flat_z is not None and "X" in flat_z:
                flat_x = flat_z["X"]
                expected = base_x.reshape(len(base_x), -1)
                mismatch = compare_exact(expected, flat_x)
                if mismatch is None:
                    lines.append("| X 展平一致性 | **通过**：原版 X.reshape(N,792) 与 flat X 完全相等 |")
                elif mismatch[0] == "shape":
                    msg = f"{paths['flat'].name} 字段 X 形状 {mismatch[2]}，期望 {mismatch[1]}。"
                    issues.append(msg)
                    lines.append(f"| X 展平一致性 | **失败**：{msg} |")
                else:
                    index, expected_value, actual_value, total = mismatch
                    sample, feature_step = index
                    msg = (f"{paths['flat'].name} 字段 X 首个差异在样本 {sample}、展平索引 {feature_step} "
                           f"（时间步 {feature_step // 11}、特征 `{metadata_order[feature_step % 11] if metadata_order and feature_step % 11 < len(metadata_order) else feature_step % 11}`）："
                           f"原版={expected_value!r}，flat={actual_value!r}；共 {total} 处差异。")
                    issues.append(msg)
                    lines.append(f"| X 展平一致性 | **失败**：{msg} |")
                idx, number = first_nonfinite(flat_x)
                if idx is None:
                    lines.append("| flat X 有限值 | **通过**：无 NaN / Inf |")
                else:
                    msg = f"{paths['flat'].name} 字段 X 在索引 {idx} 有非有限值（共 {number} 个）。"
                    issues.append(msg)
                    lines.append(f"| flat X 有限值 | **失败**：{msg} |")

            tcn_z = variant_npz.get("tcn")
            if tcn_z is not None and "X" in tcn_z:
                tcn_x = tcn_z["X"]
                expected = base_x.transpose(0, 2, 1)
                mismatch = compare_exact(expected, tcn_x)
                if mismatch is None:
                    lines.append("| X 转置一致性 | **通过**：原版 X.transpose(0,2,1) 与 tcn X 完全相等 |")
                elif mismatch[0] == "shape":
                    msg = f"{paths['tcn'].name} 字段 X 形状 {mismatch[2]}，期望 {mismatch[1]}。"
                    issues.append(msg)
                    lines.append(f"| X 转置一致性 | **失败**：{msg} |")
                else:
                    index, expected_value, actual_value, total = mismatch
                    sample, feature, timestep = index
                    feature_name = metadata_order[feature] if metadata_order and feature < len(metadata_order) else str(feature)
                    msg = (f"{paths['tcn'].name} 字段 X 首个差异在样本 {sample}、特征 `{feature_name}`（索引 {feature}）、"
                           f"时间步 {timestep}：原版转置={expected_value!r}，tcn={actual_value!r}；共 {total} 处差异。")
                    issues.append(msg)
                    lines.append(f"| X 转置一致性 | **失败**：{msg} |")
                idx, number = first_nonfinite(tcn_x)
                if idx is None:
                    lines.append("| tcn X 有限值 | **通过**：无 NaN / Inf |")
                else:
                    msg = f"{paths['tcn'].name} 字段 X 在索引 {idx} 有非有限值（共 {number} 个）。"
                    issues.append(msg)
                    lines.append(f"| tcn X 有限值 | **失败**：{msg} |")

            for variant, y in all_y.items():
                idx, number = first_nonfinite(y)
                if idx is None:
                    lines.append(f"| {variant} y 有限值 | **通过**：无 NaN / Inf |")
                else:
                    msg = f"{paths[variant].name} 字段 y 在样本 {idx[0]} 有非有限值（共 {number} 个）。"
                    issues.append(msg)
                    lines.append(f"| {variant} y 有限值 | **失败**：{msg} |")
            for variant in ("flat", "tcn"):
                if variant not in all_y:
                    continue
                mismatch = compare_exact(base_y, all_y[variant])
                if mismatch is None:
                    lines.append(f"| y 与 {variant} 一致性 | **通过**：逐元素完全相等 |")
                elif mismatch[0] == "shape":
                    msg = f"{paths[variant].name} 字段 y 形状 {mismatch[2]}，原版形状为 {mismatch[1]}。"
                    issues.append(msg)
                    lines.append(f"| y 与 {variant} 一致性 | **失败**：{msg} |")
                else:
                    index, original_value, variant_value, total = mismatch
                    msg = (f"{paths[variant].name} 字段 y 首个差异在样本 {index[0]}：原版={original_value!r}，"
                           f"{variant}={variant_value!r}；共 {total} 处差异。")
                    issues.append(msg)
                    lines.append(f"| y 与 {variant} 一致性 | **失败**：{msg} |")

            for z in variant_npz.values():
                z.close()
        lines.append("")

    lines += ["## 总结", ""]
    if issues:
        lines.append(f"**验证失败：发现 {len(issues)} 项问题。**")
        lines += ["", "### 问题明细", ""]
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("**全部通过：三个集合的三种输入布局样本量一致，X 变换及 y 内容完全一致，所有数值均无 NaN/Inf，特征顺序与窗口构造清单一致。**")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote verification report: {report_path}")
    if issues:
        raise SystemExit(f"Verification failed with {len(issues)} issue(s); see {report_path}")


if __name__ == "__main__":
    main()
