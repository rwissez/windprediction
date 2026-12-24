# Wind-U6 单日不完整输入预测补丁

本补丁只新增：

```text
src/predict_uncertainty_day.py
```

它不会替换训练、校准或数据构建代码。

## 安装到已有云端项目

将 `wind_u6_prediction_patch_20261009.zip` 上传到服务器主目录，然后执行：

```bash
PROJECT="$HOME/wind_u6_workspace/wind_u6_cloud_package_20261007"
cd "$PROJECT"
unzip -o "$HOME/wind_u6_prediction_patch_20261009.zip"
"$PROJECT/.venv-cu124/bin/python" src/predict_uncertainty_day.py --help
```

## 输入规则

- 原始 CSV 至少包含 `station`、`valid`、`sknt`。
- 建议上传 2026-10-03 至 2026-10-09 的所有可用观测字段。
- 模型实际构造 2026-10-09 的 72 个标准历史位置。
- 有观测的点直接使用。
- 两侧观测跨度不超过 60 分钟时，数值线性插值，风向圆周插值。
- 超过 60 分钟的缺口和日末缺失不外推，保留缺失掩码并交给模型修复。
- 即使历史不足 72 个有效点，仍输出 2026-10-10 的完整 72 点预测，同时标记低覆盖风险。

## 运行

训练和校准完成，并上传最新观测后执行：

```bash
PROJECT="$HOME/wind_u6_workspace/wind_u6_cloud_package_20261007"
PYTHON="$PROJECT/.venv-cu124/bin/python"

cd "$PROJECT"

"$PYTHON" src/predict_uncertainty_day.py \
  --checkpoint runs/wind_u6_first/calibration/calibrated.pt \
  --input data/recent_20261003_20261009.csv \
  --issue-time 2026-10-10T00:00:00Z \
  --station CNC \
  --max-gap-minutes 60 \
  --device cuda \
  --output-dir runs/wind_u6_first/prediction_20261010
```

如果输入 CSV 只有一个站点，可以省略 `--station CNC`。

## 输出

```text
runs/wind_u6_first/prediction_20261010/
├── wind_forecast_20261010.csv
├── repair_predictions_20261009.csv
├── input_coverage.csv
└── prediction_manifest.json
```

`wind_forecast_20261010.csv` 包含 72 个目标时间及：

- Weibull 预测均值和中位数；
- P05、P50、P95；
- 数据不确定性；
- MC Dropout 模型不确定性；
- 总不确定性；
- 置信度；
- 历史输入覆盖率；
- 日末连续缺失点数；
- 低覆盖警告。

## 解释低覆盖结果

当 `low_coverage_warning` 为 `true` 时，脚本仍生成 72 点结果，但输入缺失形态可能超出训练数据分布。提交前应同时检查：

```text
input_coverage.csv
prediction_manifest.json
```

脚本不会用 10 月 10 日的未来真实值，也不会把预测值递归送回模型。
