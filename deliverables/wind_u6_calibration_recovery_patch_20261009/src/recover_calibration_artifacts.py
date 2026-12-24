"""Recover calibration reports when the calibrated checkpoint was saved first."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from src.calibrate_uncertainty_model import _load, _loader, evaluate_model
from src.uncertainty.atlas import save_calibration_atlas


def parse_epoch_log(path: Path) -> pd.DataFrame:
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if value.get("stage") == "calibration_epoch":
            rows.append(value)
    columns = ["coefficient", "epoch", "nll", "soft_ece", "mean_confidence", "objective"]
    return pd.DataFrame(rows).reindex(columns=columns)


def recover(
    base_checkpoint: Path,
    calibrated_checkpoint: Path,
    calibration_log: Path,
    output_dir: Path,
) -> dict:
    output_dir = Path(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, schema, config, base_model = _load(base_checkpoint, device)
    calibrated_payload, calibrated_schema, calibrated_config, calibrated_model = _load(
        calibrated_checkpoint, device
    )
    if schema.to_dict() != calibrated_schema.to_dict() or config != calibrated_config:
        raise ValueError("base and calibrated checkpoints are incompatible")

    data_dir = Path(config["data"]["input_dir"])
    history = pd.read_csv(data_dir / "history_inputs.csv", low_memory=False)
    targets = pd.read_csv(data_dir / "future_targets.csv", low_memory=False)
    batch_size = int(config["training"]["batch_size"])
    passes = int(config["inference"]["mc_passes"])
    select = _loader(
        data_dir, schema, config["split"]["calibration_select"], batch_size, history, targets
    )
    audit = _loader(
        data_dir, schema, config["split"]["calibration_audit"], batch_size, history, targets
    )

    print(json.dumps({"stage": "recover_evaluate", "model": "before_calibration"}), flush=True)
    base_metrics = evaluate_model(base_model, select, passes)
    print(json.dumps({"stage": "recover_evaluate", "model": "after_calibration"}), flush=True)
    select_metrics = evaluate_model(calibrated_model, select, passes)
    audit_metrics = evaluate_model(calibrated_model, audit, passes)
    coefficient = float(calibrated_payload.get("calibration_coefficient", 0.0))
    candidates = [
        {"coefficient": 0.0, "metrics": base_metrics, "eligible": True},
    ]
    if coefficient != 0.0:
        candidates.append(
            {"coefficient": coefficient, "metrics": select_metrics, "eligible": True}
        )
    manifest = {
        "base_metrics": base_metrics,
        "best_coefficient": coefficient,
        "select_metrics": select_metrics,
        "audit_metrics": audit_metrics,
        "used_parabola": None,
        "recovered_after_report_serialization_failure": True,
        "candidate_metrics_note": "Only baseline and selected candidate were re-evaluated; all candidate epoch curves were recovered from the log.",
        "candidates": candidates,
    }
    epoch_log = parse_epoch_log(calibration_log)
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch_log.to_csv(output_dir / "calibration_epoch_log.csv", index=False)
    (output_dir / "calibration_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    save_calibration_atlas(manifest, epoch_log, output_dir / "figures")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--calibrated-checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            recover(
                args.base_checkpoint,
                args.calibrated_checkpoint,
                args.calibration_log,
                args.output_dir,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
