"""Post-selection stress check, final retraining, and one-time test evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .compare import assert_shared_alignment, predict_recursive_baseline, score_by_source
from .data import load_multistep_dataset
from .metrics import score_by_lead
from .runner import MODEL_NAMES, _network_input, _predict, build_model, train_fixed_epochs

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "output_results" / "data"
OUT = ROOT / "output_results" / "output"
MANIFEST_DIR = ROOT / "output_results" / "manifests"
SELECTION_PATH = MANIFEST_DIR / "selection_manifest.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_selection():
    if not SELECTION_PATH.exists():
        raise FileNotFoundError("Selection manifest is not frozen")
    manifest = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    if manifest.get("test_metrics_loaded") is not False:
        raise ValueError("Selection manifest must be test-blind")
    return manifest


def evaluate_stress(device="cuda") -> dict:
    selection = _load_selection()
    stress, _ = load_multistep_dataset(DATA_DIR / "stress_daily.npz")
    from .runner import evaluate_candidate
    rows, details = [], {}
    for name in MODEL_NAMES:
        selected = selection["selected"][name]
        evaluated = evaluate_candidate(name, selected["checkpoint_path"], stress, device=device)
        by_source = score_by_source(evaluated["prediction_knots"], stress)
        details[name] = {"selection_candidate_id": selected["candidate_id"],
                         "selection_metrics": evaluated["metrics"], "source_metrics": by_source}
        for source, metrics in by_source.items():
            rows.append({"model": name, "source": source, **metrics})
    metric_path = OUT / "metrics" / "stress_2022_source.csv"
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "source", "status", "valid_count", "mae", "rmse", "r2", "bias"]
    with metric_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    out = {"status": "completed", "year": 2022, "origin_count": len(stress), "by_model": details,
           "aggregate_source_valid_target_count": int(((stress.source_labels == 2) & stress.target_mask).sum()),
           "aggregate_source_interpretation": "Only six labels; insufficient for stable ranking or causal claims.",
           "selection_manifest_sha256": _sha(SELECTION_PATH), "metrics_csv": str(metric_path)}
    report = ROOT / "reports" / "stress_2022_source_results.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    return out


def retrain_selected(device="cuda") -> dict:
    selection = _load_selection()
    train, _ = load_multistep_dataset(DATA_DIR / "final_training_2007_2018.npz")
    summary = {"status": "completed", "train_origins": len(train), "fit_years": "2007-2018",
               "issue_time_utc": "2026-10-10T00:00:00Z", "models": {}}
    for name in MODEL_NAMES:
        chosen = selection["selected"][name]
        epochs = int(chosen["best_epoch"])
        model_cfg = {key: value for key, value in chosen["config"].items()
                     if key not in ("candidate_id", "seed")}
        target_dir = OUT / "models" / "final_retrain" / name
        started = time.perf_counter()
        trained = train_fixed_epochs(name, model_cfg, train, target_dir, epochs=epochs, seed=42, device=device)
        checkpoint_copy = OUT / "models" / f"{name}_tuned_best.pt"
        checkpoint_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(trained["checkpoint"], checkpoint_copy)
        log_copy = OUT / "logs" / f"{name}_tuned_log.csv"
        log_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(trained["log"], log_copy)
        summary["models"][name] = {"candidate_id": chosen["candidate_id"], "config": chosen["config"],
            "epochs": epochs, "best_selection_earlystop_epoch": epochs, "runtime_seconds": trained["runtime_seconds"],
            "train_origins": len(train), "scaler": trained["scaler"],
            "checkpoint": str(checkpoint_copy), "checkpoint_sha256": _sha(checkpoint_copy),
            "log": str(log_copy), "selection_candidate_checkpoint": chosen["checkpoint_path"],
            "selection_checkpoint_sha256": chosen["checkpoint_sha256"]}
        torch.cuda.empty_cache() if device == "cuda" and torch.cuda.is_available() else None
        print(f"Final retrain {name}: {epochs} epochs, {trained['runtime_seconds']:.1f}s", flush=True)
    summary_path = ROOT / "worklog" / "retrain_summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# 五模型最终重训记录", "", f"训练数据：2007–2018 合并窗口，共 {len(train):,} 个起点。",
             "各模型使用超参数搜索在 2017–2018 日级早停分数达到最佳时对应的固定轮数；最终 scaler 在合并训练池重新拟合。",
             "搜索模型与最终模型训练样本量不同，最终模型不是候选 checkpoint 的原样拷贝。", ""]
    for name, record in summary["models"].items():
        lines.append(f"- **{name.upper()}**：{record['epochs']} epochs；耗时 {record['runtime_seconds']:.1f}s；checkpoint SHA256 `{record['checkpoint_sha256']}`；日志 `{record['log']}`。")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest_path = MANIFEST_DIR / "retrain_manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    return summary


def evaluate_test_once(device="cuda") -> dict:
    _load_selection()
    lock = MANIFEST_DIR / "test_evaluation_manifest.json"
    if lock.exists():
        raise RuntimeError("Final test evaluation has already started or completed; refusing a second look")
    checkpoint_paths = {name: OUT / "models" / f"{name}_tuned_best.pt" for name in MODEL_NAMES}
    missing = [str(path) for path in checkpoint_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Final tuned checkpoints are missing: {missing}")
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    lock.write_text(json.dumps({"status": "started", "started_at_utc": started,
                                "issue_time_utc": "2026-10-10T00:00:00Z"}, indent=2), encoding="utf-8")
    test, _ = load_multistep_dataset(DATA_DIR / "test_daily.npz")
    metrics_rows, model_predictions, lineage = [], {}, {}
    for name, checkpoint_path in checkpoint_paths.items():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = build_model(name, checkpoint["config"]).to(device).eval()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        x = test.X.copy()
        scaler = checkpoint["scaler"]
        means, scales = np.asarray(scaler["input_mean"], np.float32), np.asarray(scaler["input_scale"], np.float32)
        x[:, :, :7] = (x[:, :, :7] - means) / scales
        pred_scaled = _predict(model, name, x, torch.device(device))
        pred = pred_scaled * float(scaler["target_scale"]) + float(scaler["target_mean"])
        model_predictions[name] = pred
        scores = score_by_lead(pred, test.y_knots, test.target_mask)
        for band, values in scores.items():
            metrics_rows.append({"model": name, "forecast_type": "direct72", "lead_band": band, **values})
        lineage[name] = {"checkpoint": str(checkpoint_path), "checkpoint_sha256": _sha(checkpoint_path)}
        del model
        torch.cuda.empty_cache() if device == "cuda" and torch.cuda.is_available() else None

    # Frozen recursive baselines use the old one-step checkpoints and the original one-step scaler.
    legacy_scaler = json.loads((ROOT / "data" / "processed" / "scaler_20min.json").read_text(encoding="utf-8"))
    old_root = ROOT / "output_results" / "output" / "models"
    for name in MODEL_NAMES:
        checkpoint_path = old_root / f"{name}_best.pt"
        pred = predict_recursive_baseline(name, checkpoint_path, test, legacy_scaler, device=device, root=ROOT)
        model_predictions[f"{name}_recursive"] = pred
        scores = score_by_lead(pred, test.y_knots, test.target_mask)
        for band, values in scores.items():
            metrics_rows.append({"model": name, "forecast_type": "recursive_legacy", "lead_band": band, **values})
        lineage[f"{name}_recursive"] = {"checkpoint": str(checkpoint_path), "checkpoint_sha256": _sha(checkpoint_path),
                                         "covariate_assumption": "persist all future weather covariates at issue time"}

    assert_shared_alignment({name: test.origin_times_utc for name in model_predictions},
                            {name: test.target_times_utc for name in model_predictions},
                            {name: test.target_mask for name in model_predictions})
    metric_path = OUT / "metrics" / "all_models_tuned_metrics.csv"
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "forecast_type", "lead_band", "mae", "rmse", "r2", "bias", "valid_count",
              "coverage", "high_wind_count", "high_wind_mae", "high_wind_bias"]
    with metric_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(metrics_rows)
    comparison_path = OUT / "metrics" / "multistep_comparison.csv"
    with comparison_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(metrics_rows)
    prediction_path = OUT / "predictions" / "all_models_test_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    with prediction_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["origin_time_utc", "target_time_utc", "lead", "true_knots", "valid_target", "model", "predicted_knots"])
        for name, pred in model_predictions.items():
            for i in range(len(test)):
                for lead in range(pred.shape[1]):
                    writer.writerow([test.origin_times_utc[i], test.target_times_utc[i, lead], lead + 1,
                                     float(test.y_knots[i, lead]), bool(test.target_mask[i, lead]), name,
                                     float(pred[i, lead])])
    result = {"status": "completed", "started_at_utc": started,
              "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
              "test_origin_count": len(test), "origin_manifest_sha256": _sha(MANIFEST_DIR / "origins.json"),
              "selection_manifest_sha256": _sha(SELECTION_PATH), "models": lineage,
              "metrics_csv": str(metric_path), "predictions_csv": str(prediction_path),
              "test_metrics_loaded": True}
    lock.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stress", "retrain", "test"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.action == "stress":
        result = evaluate_stress(args.device)
    elif args.action == "retrain":
        result = retrain_selected(args.device)
    else:
        result = evaluate_test_once(args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=True)[:4000])


if __name__ == "__main__":
    main()
