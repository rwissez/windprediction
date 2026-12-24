# Wind-U6 训练取样加速补丁

本补丁解决两个问题：

1. 原数据集每获取一个日样本都会扫描完整的约 50 万行历史表和目标表；现在启动时建立一次样本位置索引，并缓存已经转换的日样本。
2. 原训练程序只在全部训练结束后写日志；现在每个 epoch 完成后立即更新 `training_log.csv` 并输出一行 JSON。

训练集和验证集现在共享同一份预载入 CSV，减少重复读取和内存占用。模型结构、损失函数、随机种子、训练样本和验证样本均未改变。

## 使用方法

将 `wind_u6_training_speed_patch_20261009.zip` 上传到服务器主目录。先停止当前旧训练进程，再将可能存在的未完成模型目录移动到备份位置，然后解压补丁并重新启动训练。

补丁不会删除已处理的 `daily_training_fast` 数据。

每个 epoch 完成后，日志将出现类似：

```text
{"epoch": 1, "train_loss": ..., "validation_nll": ...}
```

模型输出仍位于：

```text
runs/wind_u6_first/model/best.pt
runs/wind_u6_first/model/training_log.csv
runs/wind_u6_first/model/manifest.json
```
