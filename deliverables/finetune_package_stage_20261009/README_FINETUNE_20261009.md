# Wind-U6 近期数据微调包

## 包含内容

- `src/prepare_finetune_corpus.py`：筛选近期原始观测并构造合并语料。
- `src/finetune_uncertainty_model.py`：从已有 `best.pt` 微调。
- `configs/finetune_recent.yaml`：微调参数。
- `Wind_U6_微调流程文档_20261009.md`：完整流程和数据规则。

## 云端需要上传

把新增观测 CSV 上传到项目目录：

`data/CNC_20261003_20261009_partial.csv`

当前 CSV 截止 2026-10-08 23:55 UTC，可以用于近期适配，但还不能单独构造 2026-10-10 00:00 UTC 所需的完整历史。最终预测前需要上传包含 2026-10-09 00:15–23:55 UTC 的更新 CSV。

## 测试集复用说明

`--include-base-test` 会把已有 2024–2026 测试窗口加入部署适配语料。执行后不能再把原测试结果当作无偏泛化指标。原测试目录和模型不要删除。
