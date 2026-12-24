"""Construct versioned direct multi-step datasets and daily-origin manifests."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from build_windows import load_split  # noqa: E402
from pipeline_common import load_config  # noqa: E402
from src.multistep.data import concatenate_batches, fit_scaler, save_multistep_dataset  # noqa: E402
from src.multistep.windows import build_origins, write_origin_manifest  # noqa: E402


def _source_map(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["valid"]: row["source"] for row in csv.DictReader(stream)}


def _attach_sources(data: dict, source_by_time: dict[str, str]) -> dict:
    labels = []
    for dt in data["timestamps"]:
        key = dt.strftime("%Y-%m-%d %H:%M")
        labels.append(source_by_time.get(key, "unknown"))
    return {**data, "source_labels": np.asarray(labels, dtype="U24")}


def _slice_years(data: dict, start_year: int, end_year: int) -> dict:
    keep = np.asarray([start_year <= dt.year < end_year for dt in data["timestamps"]], dtype=bool)
    result = {}
    for key, values in data.items():
        if key == "timestamps":
            result[key] = [v for v, selected in zip(values, keep) if selected]
        else:
            result[key] = values[keep]
    return result


def daily_origin_indices(data: dict) -> np.ndarray:
    times = data["timestamps"]
    return np.asarray([i for i, dt in enumerate(times)
                       if dt.hour == 0 and dt.minute == 15], dtype=np.int64)


def prepare(output_root: Path | None = None) -> dict:
    cfg = load_config()
    processed = ROOT / "data" / "processed"
    outdir = output_root or ROOT / "output_results" / "data"
    audit = _source_map(ROOT / "data" / "interim" / "aggregation_audit.csv")
    parts = {
        "train": _attach_sources(load_split(processed / "train_20min.csv", cfg), audit),
        "earlystop": _attach_sources(load_split(processed / "validation_20min.csv", cfg), audit),
        "reference": _attach_sources(load_split(processed / "reference_20min.csv", cfg), audit),
        "test": _attach_sources(load_split(processed / "test_20min.csv", cfg), audit),
    }
    parts["selection"] = _slice_years(parts["reference"], 2019, 2022)
    parts["stress"] = _slice_years(parts["reference"], 2022, 2023)
    del parts["reference"]

    batches = {}
    batches["train_sliding"] = build_origins(parts["train"], 72, 72)
    batches["earlystop_sliding"] = build_origins(parts["earlystop"], 72, 72)
    for name in ("train", "earlystop", "selection", "stress", "test"):
        data = parts[name]
        indices = daily_origin_indices(data)
        batches[name + "_daily"] = build_origins(data, 72, 72, origin_indices=indices)

    scaler = fit_scaler(batches["train_sliding"])
    for name, batch in batches.items():
        save_multistep_dataset(outdir / f"{name}.npz", batch, scaler)
    final_training = concatenate_batches([batches["train_sliding"], batches["earlystop_sliding"]])
    final_scaler = fit_scaler(final_training)
    save_multistep_dataset(outdir / "final_training_2007_2018.npz", final_training, final_scaler)
    manifest = write_origin_manifest(batches, ROOT / "output_results" / "manifests" / "origins.json")
    manifest["issue_time_utc"] = "2026-10-10T00:00:00Z"
    manifest["input_history_end_utc"] = "2026-10-09T23:55:00Z"
    manifest["source_code_map"] = {"0": "unknown", "1": "raw_20min", "2": "five_minute_aggregate"}
    manifest["daily_target_first_time_utc"] = "00:15:00Z"
    manifest["scaler"] = scaler
    manifest["final_training_2007_2018"] = {"origin_count": len(final_training), "scaler": final_scaler,
                                               "fit_years": "2007-2018"}
    manifest["data_files"] = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in outdir.glob("*.npz")}
    manifest_path = ROOT / "output_results" / "manifests" / "origins.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = prepare()
    for name, values in result["sets"].items():
        print(f"{name}: {values['origin_count']} origins; {values['first_origin_utc']} .. {values['last_origin_utc']}")
