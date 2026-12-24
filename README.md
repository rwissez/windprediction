# windprediction

本仓库保存 CNC（Chariton）气象站的风速预测代码和 PyTorch 权重。预测量为 `sknt`，单位为节（knots），时间使用 UTC。每个时间步为 20 分钟，72 步覆盖一天。

## 查找模型

| 模型 | 单步权重 | 直接预测 72 步的权重 |
| --- | --- | --- |
| FCNN | [单步](output_results/output/models/fcnn_best.pt) | [重训版](output_results/output/models/fcnn_tuned_best.pt) |
| GRU | [单步](output_results/output/models/gru_best.pt) · [快速实验](output/models/gru_best.pt) | [重训版](output_results/output/models/gru_tuned_best.pt) |
| LSTM | [单步](output_results/output/models/lstm_best.pt) | [重训版](output_results/output/models/lstm_tuned_best.pt) |
| TCN | [单步](output_results/output/models/tcn_best.pt) | [重训版](output_results/output/models/tcn_tuned_best.pt) |
| Transformer | [单步](output_results/output/models/transformer_best.pt) | [重训版](output_results/output/models/transformer_tuned_best.pt) |
| Wind-U6 | — | [基础版](runs/wind_u6_first/model/best.pt) · [微调版](runs/wind_u6_first/finetune_run_v2/best.pt) · [校准版](runs/wind_u6_first/finetune_calibration_v4/calibrated.pt) |

共保存 78 个权重文件，按 SHA-256 去重后有 73 份。五个多步重训模型在 [final_retrain](output_results/output/models/final_retrain/) 中也各有一份相同的 `final.pt`。其他版本包括 [调参候选](output_results/output/models/tuning/)、训练过程中的检查点，以及仅用于测试流程的 [smoke 权重](output_results/smoke/)。可用 [WEIGHTS.sha256](WEIGHTS.sha256) 逐项校验。

## 使用 Wind-U6 做单日预测

在仓库根目录安装依赖。请使用可信来源的权重。

```bash
python -m pip install -r requirements.txt
```

自行准备前一天的 CNC 观测 CSV，至少包含 `station`、`valid`、`sknt`。将时间写成 UTC，尽量保留其他气象字段和 METAR。下例读取 2026 年 10 月 9 日的观测，预测 10 月 10 日。替换日期时同步调整输入文件和起报时间。输出目录必须尚未创建。

```bash
python src/predict_uncertainty_day.py --checkpoint runs/wind_u6_first/finetune_calibration_v4/calibrated.pt --input data/CNC_20261009_latest.csv --station CNC --issue-time 2026-10-10T00:00:00Z --output-dir output/prediction_20261010 --device cpu
```

查看生成的 `wind_forecast_20261010.csv` 中的 `predicted_mean_knots`、`p05_knots` 和 `p95_knots`，并结合 `input_coverage.csv` 检查输入缺失情况。每天预测 00:15 至 23:55 的 72 个时间点。微调版使用过原测试集中的样本，评估泛化能力时请另选未参与拟合的数据。

## 代码与参数

- [单步模型](src/models/) 使用 72 × 11 的历史特征，特征顺序和缩放参数见 [data/processed](data/processed/)。TCN 需要将特征维放在时间维之前。
- [多步模型](src/multistep/) 的权重内含对应的配置和缩放参数。用 `build_model` 和检查点内的 `config` 构建网络，再加载 `model_state_dict`。推理前后使用该检查点内的 `scaler`。
- [选模记录](output_results/manifests/selection_manifest.json) 中的文件路径已改为仓库相对路径。[评估记录](output_results/manifests/test_evaluation_manifest.json) 分别保存了原始文件与发布版本的校验值。原始训练集和评估结果表仅保留引用，重新训练和评估需要自行准备数据。
- [Wind-U6](src/uncertainty/) 包括不确定性估计、缺失修复和校准。对应的训练配置、特征表和训练日志位于 [runs/wind_u6_first](runs/wind_u6_first/)。原始运行记录中的服务器路径仅供追溯。
- [cloud_package](cloud_package/) 和 [deliverables](deliverables/) 保留早期模型实现及部署补丁。日常使用请从根目录的 [src](src/) 运行。原始观测、训练数据集和项目汇报材料未随模型发布。

## 验证

```bash
python -m pip install pytest
python -m pytest -q tests/multistep tests/uncertainty src/models/tcn/tests
```

在带有 `sha256sum` 的终端中，可运行 `sha256sum -c WEIGHTS.sha256` 检查每个权重文件的内容。
