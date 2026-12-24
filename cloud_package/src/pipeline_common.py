"""Shared helpers for the CNC observation data pipeline."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "data_pipeline.yaml"


def load_config():
    # Keep the pipeline dependency-free. The checked-in configuration uses JSON syntax,
    # which is also a valid subset of YAML, so parse it with the standard library.
    # This also makes routine runs independent of optional packages.
    with CONFIG_PATH.open(encoding="utf-8") as f:
        import json
        return json.load(f)


def source_files(config):
    paths = []
    for item in config["source"]["files"]:
        p = Path(item)
        paths.append(p if p.is_absolute() else ROOT / p)
    return paths


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def csv_reader(path: Path, encoding="utf-8-sig"):
    f = path.open("r", encoding=encoding, newline="")
    return f, csv.DictReader(f)


def parse_number(value, missing_tokens):
    if value is None or value.strip() in missing_tokens:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
