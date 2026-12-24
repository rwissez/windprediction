# Wind-U6 快速日窗口构建补丁

本补丁只增加一个脚本：`src/build_uncertainty_training_data_fast.py`。它读取已经完成的
`runs/wind_u6_first/screening/`，无需重新筛选原始数据，也不会重新训练模型。

快速版保持原日窗口构建器的 CSV 字段和筛选规则，并增加：

- 向量化时间查找与插值；
- 按站点和月份分批写入；
- 每批输出耗时、预计剩余时间和有效样本数；
- `.fast_progress.json` 安全检查点；
- 中断后运行同一命令即可续跑，并会先截断未提交的尾部数据以避免重复；
- 全部完成后生成 `_SUCCESS.json`。

## 1. 上传并解压

把 `wind_u6_fast_builder_patch_20261009.zip` 上传到服务器主目录，然后整体复制下面命令：

```bash
set -Eeuo pipefail

PROJECT="$HOME/wind_u6_workspace/wind_u6_cloud_package_20261007"
PATCH="$HOME/wind_u6_fast_builder_patch_20261009.zip"

cd "$PROJECT"
unzip -oq "$PATCH" -d "$PROJECT"
sha256sum -c SHA256SUMS.txt
```

## 2. 启动快速构建

不要让原来的慢速日窗口构建器和本脚本同时运行。确认慢速进程已经停止后，整体复制：

```bash
set -Eeuo pipefail

PROJECT="$HOME/wind_u6_workspace/wind_u6_cloud_package_20261007"
PYTHON="$PROJECT/.venv-cu124/bin/python"
RUN="$PROJECT/runs/wind_u6_first"
LOG="$RUN/logs/02_build_daily_fast.log"
PID_FILE="$RUN/logs/02_build_daily_fast.pid"

cd "$PROJECT"
mkdir -p "$RUN/logs"

nohup env PYTHONUNBUFFERED=1 "$PYTHON" \
  src/build_uncertainty_training_data_fast.py \
  --input-dir "$RUN/screening" \
  --output-dir "$RUN/daily_training_fast" \
  --gap-minutes 60 \
  --fitted-target-weight 0.5 \
  > "$LOG" 2>&1 < /dev/null &

echo $! > "$PID_FILE"
echo "PID=$(cat "$PID_FILE")"
echo "LOG=$LOG"
```

## 3. 查看进度

```bash
PROJECT="$HOME/wind_u6_workspace/wind_u6_cloud_package_20261007"
RUN="$PROJECT/runs/wind_u6_first"

tail -n 30 "$RUN/logs/02_build_daily_fast.log"
cat "$RUN/daily_training_fast/.fast_progress.json"
df -h /
```

日志中的进度格式为：

```text
[已完成批次/总批次] 站点 年月 elapsed=已用分钟 eta=预计剩余分钟 eligible=累计有效样本
```

## 4. 断点续跑

如果服务器重启、SSH 断开或进程被终止，重新执行“启动快速构建”中的整段命令即可。
脚本会读取 `.fast_progress.json`，清除最后一次未提交的尾部写入，然后从下一个站点月份继续。

不要删除 `daily_training_fast/.fast_progress.json`。

## 5. 完成检查

```bash
PROJECT="$HOME/wind_u6_workspace/wind_u6_cloud_package_20261007"
RUN="$PROJECT/runs/wind_u6_first"

test -f "$RUN/daily_training_fast/_SUCCESS.json"
cat "$RUN/daily_training_fast/_SUCCESS.json"
du -sh "$RUN/daily_training_fast"
ls -lh \
  "$RUN/daily_training_fast/daily_samples.csv" \
  "$RUN/daily_training_fast/history_inputs.csv" \
  "$RUN/daily_training_fast/future_targets.csv"
```

只有 `_SUCCESS.json` 已生成时，数据构建才算完成。后续训练配置中的 `data.input_dir`
应指向 `runs/wind_u6_first/daily_training_fast`。

## 时间估计

对于约 130 万条筛选后观测，RTX 4090 不会明显加速这个阶段，因为它主要使用 CPU 和磁盘。
预计快速版约需 20–60 分钟；将 CSV 读取、较慢云盘和字段较多的情况计算在内，保守按 1–2 小时预留。
首次进度批次写出后，以日志中的 `eta` 为准。
