"""Export flattened and TCN layouts from existing 20-minute window NPZs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline_common import ROOT


SPLITS = ("train", "validation", "test")
FEATURE_ORDER = [
    "sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]
EXPECTED_WINDOW_SHAPE = (72, 11)
MODEL_NAMES = {
    "original": "LSTM / GRU / Transformer",
    "flat": "FCNN",
    "tcn": "TCN",
}


def main():
    processed = ROOT / "data" / "processed"
    report_path = ROOT / "reports" / "model_inputs_report.md"
    scaler_path = processed / "scaler_20min.json"
    if not scaler_path.exists():
        raise SystemExit(f"Missing scaler file: {scaler_path}")
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    target_scaler = scaler.get("target", {})
    if target_scaler.get("field") != "sknt":
        raise SystemExit("The existing target scaler does not describe sknt.")

    results = []
    for split in SPLITS:
        source_path = processed / f"{split}_windows_20min.npz"
        if not source_path.exists():
            raise SystemExit(f"Missing source window file: {source_path}")
        with np.load(source_path, allow_pickle=False) as source:
            if "X" not in source or "y" not in source:
                raise SystemExit(f"{source_path.name} must contain X and y.")
            X = source["X"]
            y = source["y"]
            if X.ndim != 3 or X.shape[1:] != EXPECTED_WINDOW_SHAPE:
                raise SystemExit(f"Unexpected X shape in {source_path.name}: {X.shape}")
            if y.ndim != 1 or len(y) != len(X):
                raise SystemExit(f"Unexpected y shape in {source_path.name}: {y.shape}")
            if "feature_names" in source and source["feature_names"].tolist() != FEATURE_ORDER:
                raise SystemExit(f"Feature order mismatch in {source_path.name}.")

            flat_path = processed / f"{split}_windows_20min_flat.npz"
            tcn_path = processed / f"{split}_windows_20min_tcn.npz"
            flat_X = X.reshape(len(X), -1)
            tcn_X = X.transpose(0, 2, 1)
            if flat_X.shape != (len(X), 792) or tcn_X.shape != (len(X), 11, 72):
                raise RuntimeError(f"Derived shape mismatch for {split}.")

            # y is copied directly from the source NPZ: no scaling or conversion.
            np.savez_compressed(flat_path, X=flat_X, y=y)
            np.savez_compressed(tcn_path, X=tcn_X, y=y)
            results.append({
                "split": split,
                "samples": int(len(X)),
                "original_shape": list(X.shape),
                "flat_shape": list(flat_X.shape),
                "tcn_shape": list(tcn_X.shape),
                "files": {
                    "original": source_path.name,
                    "flat": flat_path.name,
                    "tcn": tcn_path.name,
                },
            })

    metadata = {
        "feature_order": FEATURE_ORDER,
        "target": "sknt",
        "target_unit": target_scaler.get("unit", "knots"),
        "input_shapes": {
            "original_sequence": [None, 72, 11],
            "flat_fcnn": [None, 792],
            "tcn_channels_first": [None, 11, 72],
        },
        "target_scaling": {
            "fit_source": scaler.get("fit_source"),
            "mean_knots": target_scaler.get("mean_knots"),
            "scale_knots": target_scaler.get("scale_knots"),
            "count": target_scaler.get("count"),
            "inverse_transform": target_scaler.get(
                "inverse_transform", "y_knots = y_scaled * scale_knots + mean_knots"
            ),
            "source_file": "data/processed/scaler_20min.json",
        },
        "splits": results,
        "note": "Only X is reshaped/transposed. y is copied unchanged from the original NPZ. No windows or scalers are refitted.",
    }
    (processed / "feature_order.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rows = [
        "# 模型输入形状导出报告", "",
        "本次只对现有窗口的 `X` 做 reshape/transpose；没有重建窗口、修改 `y` 或重新拟合 scaler，也没有训练模型。原版三个 NPZ 保持不变。", "",
        "| 集合 | 模型 | 文件 | X 形状 | 样本量 |", "|---|---|---|---|---:|",
    ]
    for item in results:
        for variant, shape_key in (("original", "original_shape"), ("flat", "flat_shape"), ("tcn", "tcn_shape")):
            rows.append(
                f"| {item['split']} | {MODEL_NAMES[variant]} | `data/processed/{item['files'][variant]}` "
                f"| `{tuple(item[shape_key])}` | {item['samples']:,} |"
            )
    rows += [
        "", "## 特征与目标", "",
        "特征顺序：`" + ", ".join(FEATURE_ORDER) + "`。目标为 `sknt`。所有派生文件均包含 `X` 和 `y`；`y` 从对应原版文件原样复制。", "",
        f"目标缩放参数读取自 `data/processed/scaler_20min.json`：均值 {target_scaler.get('mean_knots')} knots，尺度 {target_scaler.get('scale_knots')} knots，样本数 {target_scaler.get('count')}。" ,
        "原版输入形状为 `(N, 72, 11)`；FCNN 展平为 `(N, 792)`；TCN 转置为 channels-first `(N, 11, 72)`。", "",
        "## 元数据", "",
        "特征顺序、输入形状和目标缩放参数已写入 `data/processed/feature_order.json`。",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Exported flat and TCN layouts for {len(results)} splits; original window files were not modified.")


if __name__ == "__main__":
    main()
