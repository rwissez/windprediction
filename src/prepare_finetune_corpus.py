"""Merge the frozen daily corpus with recent raw observations for deployment fine-tuning.

The recent CSV is screened and converted into labeled 24-hour windows with the
same 20-minute grid and <=60 minute interpolation rule as the main pipeline.
Recent windows are marked as ``train`` because they are adaptation data.  The
base test partition is included only when ``--include-base-test`` is passed.
That option is intended for a deployment model after the frozen test report;
it invalidates the frozen test set for further unbiased evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prepare_uncertainty_data import prepare as screen_raw
from src.build_uncertainty_training_data import build_daily_dataset


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def _rename_ids(frame: pd.DataFrame, suffix: str) -> pd.DataFrame:
    frame = frame.copy()
    if "sample_id" in frame:
        old = frame["sample_id"].astype(str)
        frame["sample_id"] = old + suffix
    return frame


def _union_concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    columns: list[str] = []
    for frame in frames:
        for column in frame.columns:
            if column not in columns:
                columns.append(column)
    return pd.concat([frame.reindex(columns=columns) for frame in frames], ignore_index=True)


def prepare_corpus(
    base_dir: Path,
    recent_csv: Path,
    output_dir: Path,
    *,
    gap_minutes: float = 60.0,
    fitted_target_weight: float = 0.5,
    include_base_test: bool = False,
) -> dict:
    base_dir, recent_csv, output_dir = map(Path, (base_dir, recent_csv, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"refusing existing output directory: {output_dir}")
    required = [base_dir / "daily_samples.csv", base_dir / "history_inputs.csv", base_dir / "future_targets.csv"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("base corpus missing: " + ", ".join(missing))
    if not recent_csv.is_file():
        raise FileNotFoundError(recent_csv)

    with tempfile.TemporaryDirectory(prefix="wind_u6_recent_") as temp:
        temp = Path(temp)
        screening = temp / "screening"
        recent_daily = temp / "daily_training"
        screen_raw(recent_csv, screening, gap_minutes)
        build_daily_dataset(screening, recent_daily, gap_minutes=gap_minutes,
                            fitted_target_weight=fitted_target_weight)

        base_daily = _read(base_dir / "daily_samples.csv")
        base_history = _read(base_dir / "history_inputs.csv")
        base_targets = _read(base_dir / "future_targets.csv")
        recent_daily_frame = _rename_ids(_read(recent_daily / "daily_samples.csv"), "__recent")
        recent_history = _rename_ids(_read(recent_daily / "history_inputs.csv"), "__recent")
        recent_targets = _rename_ids(_read(recent_daily / "future_targets.csv"), "__recent")

        # Recent labeled windows are adaptation samples. They are not future labels.
        recent_daily_frame["partition"] = "train"
        recent_daily_frame["development_role"] = "finetune_recent"
        recent_history["partition"] = "train"
        recent_history["development_role"] = "finetune_recent"
        recent_targets["partition"] = "train"
        recent_targets["development_role"] = "finetune_recent"

        selected_base_daily = base_daily.copy()
        selected_base_history = base_history.copy()
        selected_base_targets = base_targets.copy()
        if include_base_test:
            mask = selected_base_daily["partition"].eq("test")
            test_ids = set(selected_base_daily.loc[mask, "sample_id"].astype(str))
            selected_base_daily.loc[mask, "partition"] = "train"
            selected_base_daily.loc[mask, "development_role"] = "test_adaptation"
            selected_base_history.loc[selected_base_history["sample_id"].astype(str).isin(test_ids), "partition"] = "train"
            selected_base_history.loc[selected_base_history["sample_id"].astype(str).isin(test_ids), "development_role"] = "test_adaptation"
            selected_base_targets.loc[selected_base_targets["sample_id"].astype(str).isin(test_ids), "partition"] = "train"
            selected_base_targets.loc[selected_base_targets["sample_id"].astype(str).isin(test_ids), "development_role"] = "test_adaptation"
        else:
            selected_base_daily = selected_base_daily.loc[~selected_base_daily["partition"].eq("test")].copy()
            test_ids = set(base_daily.loc[base_daily["partition"].eq("test"), "sample_id"].astype(str))
            selected_base_history = selected_base_history.loc[~selected_base_history["sample_id"].astype(str).isin(test_ids)].copy()
            selected_base_targets = selected_base_targets.loc[~selected_base_targets["sample_id"].astype(str).isin(test_ids)].copy()

        output_dir.mkdir(parents=True)
        _union_concat([selected_base_daily, recent_daily_frame]).to_csv(output_dir / "daily_samples.csv", index=False)
        _union_concat([selected_base_history, recent_history]).to_csv(output_dir / "history_inputs.csv", index=False)
        _union_concat([selected_base_targets, recent_targets]).to_csv(output_dir / "future_targets.csv", index=False)

        # Keep base exclusions and add recent builder exclusions for audit.
        exclusions = []
        if (base_dir / "excluded_samples.csv").is_file():
            exclusions.append(_read(base_dir / "excluded_samples.csv"))
        if (recent_daily / "excluded_samples.csv").is_file():
            exclusions.append(_read(recent_daily / "excluded_samples.csv"))
        if exclusions:
            _union_concat(exclusions).to_csv(output_dir / "excluded_samples.csv", index=False)
        audits = []
        if (base_dir / "interpolation_audit.csv").is_file():
            audits.append(_read(base_dir / "interpolation_audit.csv"))
        if (recent_daily / "interpolation_audit.csv").is_file():
            audits.append(_rename_ids(_read(recent_daily / "interpolation_audit.csv"), "__recent"))
        if audits:
            _union_concat(audits).to_csv(output_dir / "interpolation_audit.csv", index=False)

    daily = _read(output_dir / "daily_samples.csv")
    manifest = {
        "base_corpus": str(base_dir.resolve()),
        "recent_raw_csv": str(recent_csv.resolve()),
        "recent_raw_sha256": __import__("hashlib").sha256(recent_csv.read_bytes()).hexdigest(),
        "gap_minutes": gap_minutes,
        "fitted_target_weight": fitted_target_weight,
        "include_base_test": include_base_test,
        "test_reuse_warning": bool(include_base_test),
        "rows_by_partition": {str(k): int(v) for k, v in daily["partition"].value_counts().items()},
        "rows_by_role": {str(k): int(v) for k, v in daily["development_role"].value_counts().items()},
        "sample_count": int(len(daily)),
    }
    (output_dir / "finetune_corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--recent-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gap-minutes", type=float, default=60.0)
    parser.add_argument("--fitted-target-weight", type=float, default=0.5)
    parser.add_argument("--include-base-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare_corpus(args.base_dir, args.recent_csv, args.output_dir,
                                    gap_minutes=args.gap_minutes,
                                    fitted_target_weight=args.fitted_target_weight,
                                    include_base_test=args.include_base_test),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
