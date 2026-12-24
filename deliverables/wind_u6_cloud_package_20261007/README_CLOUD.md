# Wind-U6 云服务器运行包

此运行包完成以下顺序：原始数据筛选、72 点日窗口构建、训练前检查、模型训练、CCR 校准和 2024–2026 逐日评估。

模型每次使用前一天真实观测的 72 个点，直接输出第二天 72 个点。测试期间每天重新读取当天真实观测，不把前一天预测值递归送回模型。

## 1. 服务器要求

- Linux x86_64
- Python 3.10 或更新版本，建议 3.11
- NVIDIA GPU 和匹配的驱动；也能在 CPU 上启动，但正式训练不建议使用 CPU
- 建议至少 16 GB 内存和 20 GB 可用磁盘空间；原始 CSV 很大时需预留更多空间

## 2. 上传内容

解压本包，并将原始合并观测文件放在：

```text
data/cnc_merged_raw.csv
```

原始 CSV 至少需要 `station`、`valid`、`sknt` 三列。请保留其他气象字段、天气类别、METAR 和原始质量信息。

## 3. 安装环境

```bash
cd wind_u6_cloud_package_20261007
chmod +x scripts/*.sh
./scripts/setup_cloud.sh
source .venv/bin/activate
```

如果服务器要求从指定 PyTorch CUDA 软件源安装，可在安装前设置：

```bash
export TORCH_INDEX_URL="服务器所需的 PyTorch index URL"
./scripts/setup_cloud.sh
```

不要凭显卡名称猜 CUDA 软件源；先依据服务器驱动和平台提供方的 PyTorch 安装说明确定该地址。

## 4. 先检查环境

```bash
RUN_ID=wind_u6_first ./scripts/run_pipeline.sh preflight
```

输出中的 `cuda_available` 应为 `true`，并应显示服务器 GPU 名称。

## 5. 分阶段执行

固定一个运行编号，后续所有阶段使用相同编号：

```bash
export RUN_ID=wind_u6_first
./scripts/run_pipeline.sh preprocess
./scripts/run_pipeline.sh dry-run
./scripts/run_pipeline.sh train
./scripts/run_pipeline.sh calibrate
./scripts/run_pipeline.sh evaluate
```

也可以一次执行全部阶段：

```bash
RUN_ID=wind_u6_first ./scripts/run_pipeline.sh all
```

后台运行示例：

```bash
RUN_ID=wind_u6_first nohup ./scripts/run_pipeline.sh all > wind_u6_first.out 2>&1 &
```

查看日志：

```bash
tail -f wind_u6_first.out
```

## 6. 输出目录

所有结果写入：

```text
runs/<RUN_ID>/
```

主要结果包括：

- `model/best.pt`：验证集最优权重
- `model/training_log.csv`：训练曲线数据
- `calibration/calibrated.pt`：完成置信度校准的模型
- `calibration/calibration_manifest.json`：CCR 搜索与审计指标
- `evaluation/wind_forecast.csv`：72 点预测、数据不确定性、模型不确定性、总不确定性和置信度
- `evaluation/repair_predictions.csv`：输入修复值与对应不确定性
- `evaluation/daily_metrics.csv`：逐日测试指标
- `evaluation/figures/`：300 dpi 置信度和不确定性图表
- `logs/`：每个阶段的完整终端日志

## 7. 中断后继续

脚本不会覆盖已经存在的阶段目录。如果某阶段已经成功完成，继续运行后面的单独阶段即可。例如训练完成后服务器中断：

```bash
export RUN_ID=wind_u6_first
./scripts/run_pipeline.sh calibrate
./scripts/run_pipeline.sh evaluate
```

如果一个阶段只生成了不完整目录，请先保留日志和目录用于排查，再使用新的 `RUN_ID` 重新运行。不要直接覆盖旧结果。

## 8. 调整显存占用

如果显存不足，编辑该次运行使用的基础配置 `configs/wind_u6.yaml`，优先把：

```yaml
training:
  batch_size: 16
```

改为 8、4 或 2。降低 `inference.mc_passes` 可以减少评估时间，但也会降低模型不确定性估计的稳定性。

## 9. 数据切分

- 2021 年及以前：训练
- 2022 年：验证和早停
- 2023 年 1–6 月：校准拟合
- 2023 年 7–9 月：校准选择
- 2023 年 10–12 月：独立校准审计
- 2024–2026 年：最终测试

相邻原始观测间隔严格大于 60 分钟的日样本不参与训练或测试；60 分钟以内的数值缺口允许线性插值，风向采用圆周插值。
