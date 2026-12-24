"""Reproducibility manifests for tuning and selection decisions."""
from __future__ import annotations

from datetime import datetime, timezone


REQUIRED_SELECTION_FIELDS = (
    "schema_version", "created_at_utc", "experiment_id", "code_snapshot_sha256",
    "data_manifest_sha256", "origin_manifest_sha256", "search_space_sha256", "seed",
    "split_definitions", "issue_time_utc", "history_steps", "horizon_steps", "cadence_minutes",
    "feature_order", "scaler_policy", "loss_definition", "selection_score_definition",
    "per_model_candidate_count", "candidates", "selected", "selection_timestamp_utc",
    "test_metrics_loaded",
)
REQUIRED_CANDIDATE_FIELDS = ("candidate_id", "config", "status", "selection_score", "band_metrics",
                             "valid_label_counts", "best_epoch", "runtime_seconds", "checkpoint_path",
                             "checkpoint_sha256", "optimizer", "earlystop_score", "log_path", "log_sha256",
                             "parameter_count")
REQUIRED_SELECTED_FIELDS = ("candidate_id", "config", "score", "tie_break", "optimizer",
                            "checkpoint_path", "checkpoint_sha256")


def build_selection_manifest(*, experiment_id, selected, candidates, code_snapshot_sha256,
                             data_manifest_sha256, origin_manifest_sha256, search_space_sha256,
                             issue_time_utc):
    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "experiment_id": experiment_id,
        "code_snapshot_sha256": code_snapshot_sha256,
        "data_manifest_sha256": data_manifest_sha256,
        "origin_manifest_sha256": origin_manifest_sha256,
        "search_space_sha256": search_space_sha256,
        "seed": 42,
        "split_definitions": {"train": "2007-2016", "early_stop": "2017-2018",
                              "selection": "2019-2021", "stress": "2022", "test": "2023-2026-10-02"},
        "issue_time_utc": issue_time_utc,
        "history_steps": 72,
        "horizon_steps": 72,
        "cadence_minutes": 20,
        "feature_order": ["sknt", "drct_sin", "drct_cos", "tmpf", "dwpf", "relh", "alti",
                          "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"],
        "scaler_policy": "fit on valid training history inputs and targets only; refit on 2007-2018 for final models",
        "loss_definition": "mean of valid-label MSE per lead, then mean across leads with labels",
        "selection_score_definition": "equal-weight mean of MAE over leads 1-12, 13-24, 25-48, 49-72; all bands required",
        "per_model_candidate_count": 8,
        "candidates": candidates,
        "selected": selected,
        "selection_timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "test_metrics_loaded": False,
    }
    validate_selection_manifest(result)
    return result


def validate_selection_manifest(manifest):
    absent = [key for key in REQUIRED_SELECTION_FIELDS if key not in manifest]
    if absent:
        raise ValueError(f"Selection manifest missing fields: {absent}")
    if manifest["test_metrics_loaded"] is not False:
        raise ValueError("Selection manifest must explicitly remain test blind")
    if manifest["per_model_candidate_count"] != 8:
        raise ValueError("Each model must have exactly eight candidates")
    if not isinstance(manifest["candidates"], dict) or not isinstance(manifest["selected"], dict):
        raise ValueError("Candidate and selection details must be objects")
    if manifest["candidates"] or manifest["selected"]:
        models = ("fcnn", "gru", "lstm", "tcn", "transformer")
        if set(manifest["candidates"]) != set(models) or set(manifest["selected"]) != set(models):
            raise ValueError("Selection manifest must contain all five model families")
        for model_name in models:
            entries = manifest["candidates"][model_name]
            if len(entries) != 8:
                raise ValueError(f"{model_name} must have exactly eight candidate records")
            for entry in entries:
                absent_candidate = [key for key in REQUIRED_CANDIDATE_FIELDS if key not in entry]
                if absent_candidate:
                    raise ValueError(f"{model_name} candidate missing fields: {absent_candidate}")
            absent_selected = [key for key in REQUIRED_SELECTED_FIELDS if key not in manifest["selected"][model_name]]
            if absent_selected:
                raise ValueError(f"{model_name} selection missing fields: {absent_selected}")
    return True
