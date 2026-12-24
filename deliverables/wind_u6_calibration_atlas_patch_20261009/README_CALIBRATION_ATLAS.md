# Wind-U6 校准与冻结测试图册补丁

该补丁不改变已经进行的模型训练，也不使用测试集选择校准参数。

## 校准阶段输出

校准仍然只使用 2023 年的 `calibration_fit`、`calibration_select` 和
`calibration_audit`。每个校准候选的每一轮都会写入日志。

- `calibration_epoch_log.csv`
- `calibration_manifest.json`
- `figures/calibration_candidates.csv`
- `figures/calibration_candidate_metrics.png`
- `figures/calibration_epoch_curves.png`
- `figures/calibration_reliability_before_after.png`
- `figures/calibration_metrics_before_after.png`

## 2024–2026 冻结测试输出

测试时同时加载训练完成的 `best.pt` 和校准后的 `calibrated.pt`，在完全相同的
2024–2026 测试窗口上分别推理。测试数据不参与参数选择。

- `wind_forecast.csv`：校准模型预测
- `baseline_wind_forecast.csv`：校准前模型预测
- `figures/test_before_after_metrics.csv`
- `figures/test_reliability_before_after.csv`
- `figures/test_lead_band_before_after.csv`
- `figures/test_metrics_before_after.png`
- `figures/test_reliability_before_after.png`
- `figures/test_fit_before_after.png`
- `figures/test_lead_band_before_after.png`

所有 PNG 均使用 matplotlib 以 300 dpi 保存。
