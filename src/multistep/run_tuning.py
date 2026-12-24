"""Run deterministic candidate tuning, selection, and freeze manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_multistep_dataset
from .manifest import build_selection_manifest
from .runner import MODEL_NAMES, SEARCH_SPACE_PATH, evaluate_candidate, generate_candidates, model_parameter_count, train_candidate

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "output_results" / "data"
OUT = ROOT / "output_results" / "output"
MANIFEST_DIR = ROOT / "output_results" / "manifests"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_model(model_name: str, device: str = "cuda", max_epochs: int = 100) -> list[dict]:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")
    train, scaler = load_multistep_dataset(DATA_DIR / "train_sliding.npz")
    early, _ = load_multistep_dataset(DATA_DIR / "earlystop_daily.npz")
    selection, _ = load_multistep_dataset(DATA_DIR / "selection_daily.npz")
    candidates = generate_candidates(42)[model_name]
    records = []
    for config in candidates:
        candidate_dir = OUT / "models" / "tuning" / model_name / config["candidate_id"]
        started = time.perf_counter()
        try:
            training = train_candidate(model_name, config, train, early, candidate_dir,
                                       seed=42, max_epochs=max_epochs, patience=10,
                                       device=device, scaler=scaler)
            evaluated = evaluate_candidate(model_name, training["checkpoint"], selection, device=device)
            metrics = evaluated["metrics"]
            score = evaluated["selection_score"]
            log_path = Path(training["log"])
            record = {
                "candidate_id": config["candidate_id"], "config": config, "status": "completed",
                "selection_score": score, "band_metrics": {name: metrics[name] for name in ("1-12", "13-24", "25-48", "49-72")},
                "valid_label_counts": {name: metrics[name]["valid_count"] for name in ("1-12", "13-24", "25-48", "49-72")},
                "best_epoch": training["best_epoch"], "runtime_seconds": time.perf_counter() - started,
                "checkpoint_path": training["checkpoint"], "checkpoint_sha256": training["checkpoint_sha256"],
                "optimizer": "AdamW" if model_name == "transformer" else "Adam",
                "earlystop_score": training["best_earlystop_score"], "log_path": str(log_path),
                "log_sha256": _sha(log_path), "selection_metrics": metrics,
                "parameter_count": model_parameter_count(model_name, config),
            }
        except Exception as exc:
            record = {"candidate_id": config["candidate_id"], "config": config, "status": "failed",
                      "error": f"{type(exc).__name__}: {exc}", "selection_score": None,
                      "band_metrics": {}, "valid_label_counts": {}, "best_epoch": None,
                      "runtime_seconds": time.perf_counter() - started, "checkpoint_path": None,
                      "checkpoint_sha256": None, "optimizer": "AdamW" if model_name == "transformer" else "Adam",
                      "earlystop_score": None, "log_path": None, "log_sha256": None,
                      "parameter_count": model_parameter_count(model_name, config)}
        records.append(record)
        print(f"{model_name} {config['candidate_id']}: {record['status']} score={record['selection_score']} "
              f"epoch={record['best_epoch']} elapsed={record['runtime_seconds']:.1f}s", flush=True)
        with (MANIFEST_DIR / "runs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"model": model_name, **record}, ensure_ascii=False, allow_nan=True) + "\n")
    metric_path = OUT / "metrics" / f"{model_name}_tuning_results.csv"
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["candidate_id", "status", "selection_score", "best_epoch", "runtime_seconds",
              "checkpoint_path", "checkpoint_sha256", "optimizer", "config_json", "band_metrics_json",
              "valid_label_counts_json", "earlystop_score", "parameter_count", "error"]
    with metric_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for record in records:
            writer.writerow({"candidate_id": record["candidate_id"], "status": record["status"],
                             "selection_score": record.get("selection_score"), "best_epoch": record.get("best_epoch"),
                             "runtime_seconds": record["runtime_seconds"], "checkpoint_path": record.get("checkpoint_path"),
                             "checkpoint_sha256": record.get("checkpoint_sha256"), "optimizer": record["optimizer"],
                             "config_json": json.dumps(record["config"], ensure_ascii=False),
                             "band_metrics_json": json.dumps(record["band_metrics"], allow_nan=True),
                             "valid_label_counts_json": json.dumps(record["valid_label_counts"]),
                             "earlystop_score": record.get("earlystop_score"),
                             "parameter_count": record["parameter_count"], "error": record.get("error", "")})
    return records


def freeze_selection() -> dict:
    names = MODEL_NAMES
    candidates = {}
    selected = {}
    for name in names:
        path = OUT / "metrics" / f"{name}_tuning_results.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing tuning results for {name}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 8:
            raise ValueError(f"{name} has {len(rows)} records; exactly eight required")
        results = []
        for row in rows:
            config = json.loads(row["config_json"])
            bands = json.loads(row["band_metrics_json"])
            counts = json.loads(row["valid_label_counts_json"])
            results.append({"candidate_id": row["candidate_id"], "config": config, "status": row["status"],
                            "selection_score": float(row["selection_score"]) if row["selection_score"] else None,
                            "band_metrics": bands, "valid_label_counts": counts,
                            "best_epoch": int(row["best_epoch"]) if row["best_epoch"] else None,
                            "runtime_seconds": float(row["runtime_seconds"]), "checkpoint_path": row["checkpoint_path"],
                            "checkpoint_sha256": row["checkpoint_sha256"], "optimizer": row["optimizer"],
                            "earlystop_score": float(row["earlystop_score"]) if row["earlystop_score"] else None,
                            "parameter_count": int(row["parameter_count"]),
                            "log_path": next((r["log_path"] for r in _load_run_records(name) if r["candidate_id"] == row["candidate_id"]), None),
                            "log_sha256": next((r["log_sha256"] for r in _load_run_records(name) if r["candidate_id"] == row["candidate_id"]), None)})
        valid = [record for record in results if record["status"] == "completed" and record["selection_score"] is not None]
        if not valid:
            raise RuntimeError(f"No successful candidate for {name}; refusing to freeze a selection")
        winner = min(valid, key=lambda r: (r["selection_score"],
                    np.mean([r["band_metrics"][band]["rmse"] for band in ("1-12", "13-24", "25-48", "49-72")]),
                    np.mean([r["band_metrics"][band]["high_wind_mae"] for band in ("1-12", "13-24", "25-48", "49-72") if np.isfinite(r["band_metrics"][band]["high_wind_mae"])] or [float("inf")]),
                    int(r.get("parameter_count", model_parameter_count(name, r["config"])))))
        candidates[name] = results
        selected[name] = {"candidate_id": winner["candidate_id"], "config": winner["config"],
                          "score": winner["selection_score"],
                          "tie_break": "equal MAE score -> mean band RMSE -> mean high-wind MAE -> fewer parameters",
                          "optimizer": winner["optimizer"], "checkpoint_path": winner["checkpoint_path"],
                          "checkpoint_sha256": winner["checkpoint_sha256"], "best_epoch": winner["best_epoch"]}
    origin_manifest = MANIFEST_DIR / "origins.json"
    data_manifest = ROOT / "worklog" / "versions" / "data_manifest.json"
    code_hash = hashlib.sha256()
    source_files = list((ROOT / "src" / "multistep").rglob("*.py"))
    source_files += list((ROOT / "src" / "multistep").rglob("*.yaml"))
    source_files += [ROOT / "src" / "models" / name / "model.py" for name in MODEL_NAMES]
    for path in sorted(source_files):
        code_hash.update(str(path.relative_to(ROOT)).encode("utf-8"))
        code_hash.update(path.read_bytes())
    manifest = build_selection_manifest(experiment_id="five-model-direct72-20261004", selected=selected,
        candidates=candidates, code_snapshot_sha256=code_hash.hexdigest(), data_manifest_sha256=_sha(data_manifest),
        origin_manifest_sha256=_sha(origin_manifest), search_space_sha256=_sha(SEARCH_SPACE_PATH),
        issue_time_utc="2026-10-10T00:00:00Z")
    out = MANIFEST_DIR / "selection_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    manifest["selection_manifest_sha256"] = _sha(out)
    out.with_suffix(out.suffix + ".sha256").write_text(manifest["selection_manifest_sha256"] + "  selection_manifest.json\n", encoding="ascii")
    return manifest


def _load_run_records(model_name):
    path = MANIFEST_DIR / "runs.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("model") == model_name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--freeze-selection", action="store_true")
    args = parser.parse_args()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    if args.freeze_selection:
        result = freeze_selection()
        print(f"Selection manifest frozen: {MANIFEST_DIR / 'selection_manifest.json'}")
        return
    if not args.model:
        raise SystemExit("Provide --model for serial execution or --freeze-selection after all five models finish")
    run_model(args.model, args.device, args.max_epochs)


if __name__ == "__main__":
    main()
