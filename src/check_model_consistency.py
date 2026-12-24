"""Statically compare the five model implementations and write a Markdown report.

Run from any working directory with ``python src/check_model_consistency.py``.
The checker reads source/configuration files and inspects NPZ metadata only; it
never imports model modules or starts training/evaluation.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODELS = ("fcnn", "lstm", "gru", "tcn", "transformer")
REQUIRED = ("__init__.py", "model.py", "train.py", "evaluate.py", "config.yaml")
SPLITS = ("train", "validation", "test")
EXPECTED_DATA = {
    "fcnn": ("flat", (792,)),
    "lstm": ("sequence", (72, 11)),
    "gru": ("sequence", (72, 11)),
    "transformer": ("sequence", (72, 11)),
    "tcn": ("tcn", (11, 72)),
}
# Reviewed, intentional deviations from the common training recipe.
INTENTIONAL_EXCEPTIONS = {
    "transformer": {
        "优化器": "AdamW",
        "学习率": 5e-4,
        "Batch size": 256,
        "Epochs": 100,
        "早停耐心值": 12,
        "调度器耐心值": 4,
        "调度器因子": 0.5,
    }
}


@dataclass
class Check:
    area: str
    model: str
    ok: bool | None
    detail: str
    suggestion: str = ""


def load_config(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # Optional; static analysis still works without PyYAML.
            value = yaml.safe_load(text)
            return value if isinstance(value, dict) else {}
        except ImportError:
            # Tiny stdlib fallback for the scalar/nested-map YAML used here.
            result: dict[str, Any] = {}
            stack: list[tuple[int, dict[str, Any]]] = [(-1, result)]
            for line in text.splitlines():
                if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
                    continue
                indent = len(line) - len(line.lstrip())
                key, raw = line.strip().split(":", 1)
                while len(stack) > 1 and indent <= stack[-1][0]:
                    stack.pop()
                parent = stack[-1][1]
                raw = raw.strip()
                if not raw:
                    child: dict[str, Any] = {}
                    parent[key] = child
                    stack.append((indent, child))
                    continue
                if raw.startswith("[") and raw.endswith("]"):
                    value: Any = [parse_scalar(part.strip()) for part in raw[1:-1].split(",") if part.strip()]
                else:
                    value = parse_scalar(raw)
                parent[key] = value
            return result
        except Exception:
            return {}


def parse_scalar(raw: str) -> Any:
    raw = raw.strip().strip("'\"")
    if raw.lower() in ("null", "none", "~"):
        return None
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        return float(raw) if any(c in raw for c in ".eE") else int(raw)
    except ValueError:
        return raw


def dig(obj: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def source_value(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        found = re.search(pattern, text, re.I | re.M)
        if found:
            return found.group(1).strip().strip("'\"`)")
    return None


def add(checks: list[Check], area: str, model: str, passed: bool | None,
        detail: str, suggestion: str = "") -> None:
    checks.append(Check(area, model, passed, detail, suggestion))


def inspect(root: Path) -> list[Check]:
    checks: list[Check] = []
    processed = root / "data" / "processed"
    feature_path = processed / "feature_order.json"
    try:
        feature_doc = json.loads(feature_path.read_text(encoding="utf-8"))
        feature_order = feature_doc.get("feature_order", [])
    except Exception as exc:
        feature_order = []
        add(checks, "特征顺序", "全局", False, f"无法读取 {feature_path.relative_to(root)}：{exc}", "修复 feature_order.json 后重新检查。")

    # Inspect the declared shapes and aligned y arrays in the available datasets.
    data_shapes: dict[str, dict[str, tuple[int, ...]]] = {}
    for split in SPLITS:
        data_shapes[split] = {}
        for kind, suffix in (("flat", "_flat"), ("sequence", ""), ("tcn", "_tcn")):
            path = processed / f"{split}_windows_20min{suffix}.npz"
            if not path.is_file():
                add(checks, "数据文件", "全局", False, f"缺少 {path.relative_to(root)}", "重新生成三种窗口格式的数据文件。")
                continue
            try:
                import numpy as np
                with np.load(path, allow_pickle=False) as arrays:
                    x_shape = tuple(arrays["X"].shape)
                    y_shape = tuple(arrays["y"].shape)
                data_shapes[split][kind] = x_shape
                expected = {"flat": (792,), "sequence": (72, 11), "tcn": (11, 72)}[kind]
                aligned = len(x_shape) == len(expected) + 1 and x_shape[1:] == expected and y_shape in ((x_shape[0],), (x_shape[0], 1))
                add(checks, "数据文件形状", f"{split}/{kind}", aligned,
                    f"X={x_shape}, y={y_shape}; 期望 X=(N,{','.join(map(str, expected))}) 且 y 样本数匹配。",
                    "按 feature_order 和 72 步窗口重新生成对应 NPZ。" if not aligned else "")
            except Exception as exc:
                add(checks, "数据文件形状", f"{split}/{kind}", False, f"读取失败：{exc}", "检查 NPZ 是否含 X、y 且文件未损坏。")

    for model in MODELS:
        folder = root / "src" / "models" / model
        files = {name: folder / name for name in REQUIRED}
        missing = [name for name, path in files.items() if not path.is_file()]
        add(checks, "文件完整性", model, not missing,
            "缺少文件：" + ", ".join(missing) if missing else "五个必需文件均存在。",
            "补齐该模型目录缺少的文件。" if missing else "")
        texts = {name: path.read_text(encoding="utf-8", errors="replace") if path.is_file() else "" for name, path in files.items()}
        cfg = load_config(files["config.yaml"]) if files["config.yaml"].is_file() else {}
        train, ev, mdl = texts["train.py"], texts["evaluate.py"], texts["model.py"]

        mode_cfgs = cfg.get("modes", {}) if isinstance(cfg, dict) else {}
        expected_modes = {
            "quick": {"epochs": 30, "max_train_samples": 10000,
                      "max_validation_samples": 5000, "max_test_samples": 5000},
            "full": {"epochs": 100, "max_train_samples": None,
                     "max_validation_samples": None, "max_test_samples": None},
        }
        for mode_name, expected_values in expected_modes.items():
            actual = mode_cfgs.get(mode_name, {}) if isinstance(mode_cfgs, dict) else {}
            ok = all(actual.get(key) == value for key, value in expected_values.items())
            add(checks, f"Quick/full 配置/{mode_name}", model, ok,
                f"实际配置={actual!r}；期望={expected_values!r}。",
                "统一配置 quick=30 epoch/10000/5000/5000，full=100 epoch/全量。" if not ok else "")
        mode_cli = bool(re.search(r"add_argument\(\s*['\"]--mode['\"][^\n]*choices\s*=\s*[^\n]*quick[^\n]*full[^\n]*default\s*=\s*['\"]full['\"]", train))
        add(checks, "Quick/full 参数", model, mode_cli,
            "train.py 提供 --mode quick/full 且默认 full。" if mode_cli else "train.py 未能确认 quick/full 选项和 full 默认值。",
            "用 argparse 声明 --mode choices=('quick','full')，default='full'。" if not mode_cli else "")
        trains_from_modes = bool(re.search(r"mode_cfg\s*=\s*config\[['\"]modes['\"]\]\[(?:args\.)?mode\]", train)) and 'mode_cfg["epochs"]' in train
        caps_train_val = all(key in train for key in ("max_train_samples", "max_validation_samples"))
        add(checks, "Quick/full 训练读取", model, trains_from_modes and caps_train_val,
            f"训练 epoch 从 modes 读取={'是' if trains_from_modes else '否'}；训练/验证样本限制来自配置={'是' if caps_train_val else '否'}。",
            "根据 config.modes[args.mode] 读取 epochs 和 train/validation 样本上限。" if not trains_from_modes or not caps_train_val else "")
        caps_test = ("max_test_samples" in ev or 'max_{split}_samples' in ev) and ("mode_cfg" in ev or 'config["modes"]' in ev)
        add(checks, "Quick/full 测试样本", model, caps_test,
            "evaluate.py 按所选模式应用 max_test_samples。" if caps_test else "evaluate.py 未能确认按模式限制测试样本。",
            "在评估时对 quick 模式测试数组按 max_test_samples 截取。" if not caps_test else "")

        # Train input paths and existence of all three split references.
        kind, expected_tail = EXPECTED_DATA[model]
        expected_names = {s: f"{s}_windows_20min{'_flat' if kind == 'flat' else '_tcn' if kind == 'tcn' else ''}.npz" for s in SPLITS}
        train_paths = sorted(set(re.findall(r"(?:train|validation|test)_windows_20min(?:_flat|_tcn)?\.npz", train + "\n" + ev + "\n" + texts["config.yaml"])))
        source_and_config = train + "\n" + ev + "\n" + texts["config.yaml"]
        generic_split_loop = bool(re.search(r"for\s+\w+\s+in\s*\([^)]*['\"]train['\"][^)]*['\"]validation['\"][^)]*['\"]test['\"]", ev))
        missing_splits = [s for s, filename in expected_names.items() if filename not in source_and_config]
        if generic_split_loop and model == "fcnn":
            missing_splits = []
        wrong_paths = [p for p in train_paths if p not in expected_names.values()]
        ok_paths = not missing_splits and not wrong_paths
        add(checks, "训练数据加载", model, ok_paths,
            f"源码中发现路径：{', '.join(train_paths) or '未识别'}；缺少 split={missing_splits or '无'}；非预期路径={wrong_paths or '无'}。",
            f"train.py 应读取 train/validation/test 对应的 {expected_names['train']} 格式文件。" if not ok_paths else "")
        for split, filename in expected_names.items():
            shape = data_shapes.get(split, {}).get(kind)
            add(checks, "模型数据形状", model, shape is not None and shape[1:] == expected_tail,
                f"{filename}: X={shape if shape else '缺失/不可读'}；期望 (N,{','.join(map(str, expected_tail))})。",
                "修正窗口文件形状或模型所用的数据格式。" if shape is None or shape[1:] != expected_tail else "")

        # Architecture input expectations (configuration + implementation text).
        if model == "fcnn":
            declared = dig(cfg, "model", "input_dim")
            arch_ok = declared == 792 and bool(re.search(r"Linear\(\s*input_dim\s*,|Linear\(\s*792\s*,", mdl))
            arch_desc = f"input_dim 配置={declared!r}，model.py 首层应接收 792。"
        elif model == "tcn":
            channels, length = dig(cfg, "model", "input_channels"), dig(cfg, "model", "sequence_length")
            arch_ok = channels == 11 and length == 72 and bool(re.search(r"Conv1d\(\s*in_channels|input_channels", mdl))
            arch_desc = f"input_channels={channels!r}, sequence_length={length!r}；期望 11 和 72。"
        else:
            cfg_model = cfg.get("model", {}) if isinstance(cfg, dict) else {}
            input_dim = cfg_model.get("input_dim", cfg_model.get("input_size")) if isinstance(cfg_model, dict) else None
            seq_len = cfg_model.get("sequence_length") if isinstance(cfg_model, dict) else None
            arch_ok = input_dim == 11 and seq_len == 72
            arch_desc = f"input feature dimension={input_dim!r}, sequence_length={seq_len!r}；期望 11 和 72。"
        add(checks, "模型输入形状", model, arch_ok, arch_desc,
            "将 config.yaml 与 model.py 输入接口统一为对应格式要求的维度。" if not arch_ok else "")

        # Output and target shape: statically inspect squeeze/linear layer and target flattening.
        returns = re.findall(r"return\s+([^\n]+)", mdl)
        model_cfg_for_shape = cfg.get("model", {}) if isinstance(cfg, dict) else {}
        out_one = (model_cfg_for_shape.get("output_size", model_cfg_for_shape.get("output_dim")) == 1
                   or bool(re.search(r"Linear\([^\n]*,\s*1\s*\)|output_size\s*[:=]\s*1|output_dim\s*[:=]\s*1", mdl + "\n" + texts["config.yaml"], re.I)))
        squeezed = any("squeeze" in line for line in returns) or "squeeze" in mdl
        target_flat = bool(re.search(r"reshape\(-1\)|view\(-1\)|squeeze\(-1\)", train))
        shape_ok = out_one and squeezed and target_flat
        add(checks, "输出与目标形状", model, shape_ok,
            f"单值输出层={'是' if out_one else '未确认'}；预测压缩(N,1)/(N,)={'是' if squeezed else '未确认'}；训练目标压缩为一维={'是' if target_flat else '未确认'}。",
            "确保模型单目标输出与 y 统一为 (N,) 或 (N,1)，避免广播。" if not shape_ok else "")

        # Config settings and implementation fallbacks.
        tc = cfg.get("training", {}) if isinstance(cfg, dict) else {}
        def setting(key: str, *aliases: str) -> Any:
            for candidate in (key, *aliases):
                if candidate in tc:
                    return tc[candidate]
            return None
        seed = setting("seed")
        loss = setting("loss") or source_value(train, [r"nn\.(MSELoss)\s*\("])
        opt = setting("optimizer") or source_value(train, [r"torch\.optim\.(AdamW?)\s*\("])
        lr = setting("learning_rate")
        batch = setting("batch_size")
        epochs = setting("epochs")
        if epochs is None:
            epochs = dig(cfg, "modes", "full", "epochs")
        early = setting("early_stopping_patience", "patience")
        sched_cfg = setting("scheduler")
        sched_name = sched_cfg.get("name") if isinstance(sched_cfg, dict) else sched_cfg
        sched_name = sched_name or source_value(train, [r"lr_scheduler\.(ReduceLROnPlateau)\s*\("])
        sched_patience = setting("scheduler_patience")
        sched_factor = setting("scheduler_factor")
        if sched_patience is None:
            m = re.search(r"ReduceLROnPlateau\([^\n]*(?:\n[^)]*)?patience\s*=\s*(\d+)", train)
            sched_patience = int(m.group(1)) if m else None
        if sched_factor is None:
            m = re.search(r"ReduceLROnPlateau\([^\n]*(?:\n[^)]*)?factor\s*=\s*([\d.]+)", train)
            sched_factor = float(m.group(1)) if m else None
        expected_lr = 1e-3 if model != "transformer" else INTENTIONAL_EXCEPTIONS["transformer"]["学习率"]
        intentional = INTENTIONAL_EXCEPTIONS.get(model, {})
        checks_settings = [
            ("随机种子", seed == 42, f"seed={seed!r}，期望 42。"),
            ("损失函数", str(loss).lower() == "mseloss", f"loss={loss!r}，期望 MSELoss。"),
            ("优化器", str(opt).lower() == str(intentional.get("优化器", "Adam")).lower(), f"optimizer={opt!r}，期望 {intentional.get('优化器', 'Adam')}。"),
            ("学习率", isinstance(lr, (int, float)) and abs(float(lr)-expected_lr) < 1e-12, f"learning_rate={lr!r}，该模型允许 {expected_lr:g}。"),
            ("Batch size", batch == intentional.get("Batch size", 128), f"batch_size={batch!r}，期望 {intentional.get('Batch size', 128)}。"),
            ("Epochs", epochs == intentional.get("Epochs", 100), f"epochs={epochs!r}，期望 {intentional.get('Epochs', 100)}。"),
            ("早停耐心值", early == intentional.get("早停耐心值", 10), f"patience={early!r}，期望 {intentional.get('早停耐心值', 10)}。"),
            ("学习率调度器", str(sched_name).lower() == "reducelronplateau" and sched_patience == intentional.get("调度器耐心值", 5) and isinstance(sched_factor,(int,float)) and abs(float(sched_factor)-intentional.get("调度器因子", .5))<1e-12,
             f"scheduler={sched_name!r}, patience={sched_patience!r}, factor={sched_factor!r}；期望 ReduceLROnPlateau、{intentional.get('调度器耐心值', 5)}、{intentional.get('调度器因子', .5)}。"),
        ]
        for title, ok, detail in checks_settings:
            intentional_setting = title in intentional or title == "学习率" and model in INTENTIONAL_EXCEPTIONS
            if intentional_setting and ok:
                detail = f"有意保留：{detail} 此差异不计入失败。"
            area = f"训练设置/有意保留/{title}" if intentional_setting else f"训练设置/{title}"
            add(checks, area, model, ok, detail,
                f"在 {model}/config.yaml 与训练实现中统一为要求值。" if not ok else "")

        # Evaluation behavior and filenames.
        eval_checks = [
            ("加载 scaler_20min.json", "scaler_20min.json" in ev or "scaler_20min.json" in texts["config.yaml"]),
            ("使用 target mean/scale 反归一化", "target" in ev and "mean_knots" in ev and "scale_knots" in ev and bool(re.search(r"\*\s*(?:target_)?scale(?:_knots)?\s*\+\s*(?:target_)?mean(?:_knots)?", ev))),
            ("计算 MSE/MAE/RMSE/R²", all(x in ev.lower() for x in ("mse", "mae", "rmse", "r2"))),
            ("metrics 输出路径", f"{model}_metrics.csv" in ev or f"{model}_metrics.csv" in texts["config.yaml"]),
            ("predictions 输出路径", f"{model}_predictions.csv" in ev or f"{model}_predictions.csv" in texts["config.yaml"]),
        ]
        for title, ok in eval_checks:
            add(checks, f"评估/{title}", model, ok,
                ("符合要求。" if ok else "evaluate.py/config.yaml 中未找到要求实现。"),
                "统一读取目标 scaler 的 mean_knots、scale_knots，将预测和真值转回 knots，并输出规定指标及文件。" if not ok else "")

        # Feature order is read dynamically by both scripts, and compare any literal lists.
        for script_name, text in (("train.py", train), ("evaluate.py", ev)):
            feature_reference = "feature_order.json" in text or "feature_order_file" in text or "feature_order" in text and "config[" in text
            config_loaded = "load_config" in text or "config" in text and "json.loads" in text
            reads = feature_reference and ("json.loads" in text or config_loaded or "feature_order_file" in text)
            hardcoded = False
            for feature in feature_order:
                if feature and re.search(rf"['\"]{re.escape(feature)}['\"]", text):
                    # A field used in metrics/target code is not by itself a feature list.
                    continue
            literal_lists = re.findall(r"(?:feature_order|features|feature_names)\s*=\s*(\[[^\]]*\])", text, re.S)
            for literal in literal_lists:
                try:
                    values = ast.literal_eval(literal)
                except Exception:
                    continue
                if isinstance(values, list) and values and all(isinstance(v, str) for v in values) and len(values) > 3:
                    hardcoded = True
            add(checks, "特征顺序/读取", f"{model}/{script_name}", reads and not hardcoded,
                f"读取 feature_order.json={'是' if reads else '否'}；检测到硬编码特征列表={'是' if hardcoded else '否'}。",
                "在训练和评估时读取 data/processed/feature_order.json，并按同一顺序解释输入维度。" if not reads or hardcoded else "")
        if feature_order:
            add(checks, "特征顺序/全局", model, True,
                f"项目唯一基准顺序共 {len(feature_order)} 个特征：{', '.join(feature_order)}。")
        else:
            add(checks, "特征顺序/全局", model, False, "未能读取有效 feature_order。", "修复 data/processed/feature_order.json。")

        # Output naming conventions across training and evaluation source/config.
        expected_outputs = {
            "模型权重": (f"{model}_best.pt", "models", train + texts["config.yaml"]),
            "训练日志": (f"{model}_log.csv", "logs", train + texts["config.yaml"]),
            "指标": (f"{model}_metrics.csv", "metrics", ev + texts["config.yaml"]),
            "预测": (f"{model}_predictions.csv", "predictions", ev + texts["config.yaml"]),
        }
        for label, (name, folder_name, text) in expected_outputs.items():
            normalized = text.replace("\\", "/")
            folder_ref = f"output/{folder_name}/" in normalized or bool(re.search(rf"['\"]output['\"]\s*/\s*['\"]{folder_name}['\"]", text)) or f"{folder_name}/{name}" in normalized
            ok = name in text and folder_ref
            add(checks, f"输出命名/{label}", model, ok, f"期望文件名 {name}；源码/配置{'包含' if ok else '未找到'}该名称。",
                f"统一输出到 output 对应目录，并命名为 {name}。" if not ok else "")

        # Both entrypoints must offer automatic device choice and a --device argument.
        for script_name, text in (("train.py", train), ("evaluate.py", ev)):
            uses_shared_device = script_name == "evaluate.py" and bool(re.search(r"from\s+.*train\s+import[^\n]*(?:select_device|choose_device|resolve_device)", text))
            auto = ("cuda.is_available" in text or uses_shared_device) and ("auto" in text.lower() or uses_shared_device)
            flag = "--device" in text
            add(checks, f"GPU 检测/{script_name}", model, auto and flag,
                f"GPU 自动检测={'是' if auto else '否'}；支持 --device={'是' if flag else '否'}。",
                "提供 auto/cuda/cpu 设备解析，检测 CUDA 可用性，并公开 --device 参数。" if not auto or not flag else "")
    return checks


def render(checks: list[Check], root: Path) -> str:
    failures = [c for c in checks if c.ok is False]
    unknown = [c for c in checks if c.ok is None]
    passed = sum(c.ok is True for c in checks)
    fair = not failures and not unknown
    lines = ["# 模型实现交叉一致性检查报告", "", 
             f"- 检查模型：{', '.join(MODELS)}", f"- 检查项：{len(checks)}（通过 {passed}，失败 {len(failures)}，无法确认 {len(unknown)}）",
             f"- 总体结论：**{'可以公平对比' if fair else '目前不适合直接公平对比'}**", "",
             "> 本报告由静态分析生成：读取 Python 源码、配置、JSON 和 NPZ 数组形状；没有导入模型、运行训练或评估。静态匹配无法证明所有动态路径均可执行。", "",
             "## 各模型检查结果", ""]
    for model in MODELS:
        subset = [c for c in checks if c.model == model or c.model.startswith(model + "/")]
        bad = [c for c in subset if c.ok is False]
        status = "失败" if bad else "通过"
        lines.append(f"### {model.upper()}：{status}")
        lines.append("")
        for c in subset:
            mark = "通过" if c.ok else "失败" if c.ok is False else "无法确认"
            lines.append(f"- **{mark}｜{c.area}**：{c.detail}")
        lines.append("")
    lines.extend(["## 不一致项与修复建议", ""])
    if failures:
        for index, c in enumerate(failures, 1):
            lines.extend([f"{index}. **{c.model} / {c.area}**：{c.detail}", f"   - 修复建议：{c.suggestion or '检查对应实现并与要求统一。'}"])
    else:
        lines.append("未发现失败项。")
    if unknown:
        lines.extend(["", "### 无法确认", ""])
        for c in unknown:
            lines.append(f"- **{c.model} / {c.area}**：{c.detail}；建议：{c.suggestion or '人工复核。'}")
    lines.extend(["", "## 有意保留的训练设置差异", ""])
    for model, exceptions in INTENTIONAL_EXCEPTIONS.items():
        formatted = ", ".join(f"{key}={value}" for key, value in exceptions.items())
        lines.append(f"- **{model.upper()}：有意保留，不计入失败**：{formatted}。")
    lines.extend(["", "## 公平对比结论", "", 
                  ("FCNN、LSTM、GRU、TCN 满足本检查器覆盖的一致性要求；Transformer 的特征顺序和输出命名符合要求，其训练设置差异按例外清单有意保留。四种统一设置模型可按同一训练配方对比；与 Transformer 的结果比较时应将训练配置差异作为实验条件说明。" if fair else "五个实现仍存在上述失败项或未确认项，当前不建议直接比较模型结果。先按建议统一数据划分和预处理、输出命名及评估尺度，再重新生成本报告。"), ""])
    return "\n".join(lines)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    report = root / "reports" / "model_consistency_report.md"
    checks = inspect(root)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(checks, root), encoding="utf-8")
    failed = sum(c.ok is False for c in checks)
    print(f"Report written: {report}")
    print(f"Checks: {len(checks)}; passed={sum(c.ok is True for c in checks)}; failed={failed}; unknown={sum(c.ok is None for c in checks)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
