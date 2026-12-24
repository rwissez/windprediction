"""Report-ready calibration and frozen-test comparison figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LEAD_BINS = [0, 12, 24, 48, 72]
LEAD_LABELS = ["1-12", "13-24", "25-48", "49-72"]


def _valid_forecasts(frame: pd.DataFrame) -> pd.DataFrame:
    valid = frame.get("target_valid", pd.Series(True, index=frame.index)).astype(bool)
    required = ["true_wind_knots", "predicted_mean_knots"]
    finite = np.isfinite(frame[required].apply(pd.to_numeric, errors="coerce")).all(axis=1)
    return frame.loc[valid & finite].copy()


def _reliability(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    valid = _valid_forecasts(frame)
    if valid.empty:
        return pd.DataFrame(columns=["model", "bin", "confidence", "accuracy", "count"])
    confidence = pd.to_numeric(valid["confidence_within_1kn"], errors="coerce").clip(0, 1)
    hit = (
        pd.to_numeric(valid["true_wind_knots"], errors="coerce")
        - pd.to_numeric(valid["predicted_mean_knots"], errors="coerce")
    ).abs().le(1.0)
    bins = np.minimum((confidence.fillna(0).to_numpy() * 10).astype(int), 9)
    working = pd.DataFrame({"bin": bins, "confidence": confidence, "accuracy": hit.astype(float)})
    result = working.groupby("bin", as_index=False).agg(
        confidence=("confidence", "mean"), accuracy=("accuracy", "mean"), count=("accuracy", "size")
    )
    result.insert(0, "model", model)
    return result


def _metrics(frame: pd.DataFrame, model: str) -> dict[str, Any]:
    valid = _valid_forecasts(frame)
    error = valid["predicted_mean_knots"].to_numpy(float) - valid["true_wind_knots"].to_numpy(float)
    covered = (
        valid["true_wind_knots"].to_numpy(float) >= valid["p05_knots"].to_numpy(float)
    ) & (
        valid["true_wind_knots"].to_numpy(float) <= valid["p95_knots"].to_numpy(float)
    )
    reliability = _reliability(valid, model)
    total = max(int(reliability["count"].sum()), 1)
    ece = float(
        (
            reliability["count"]
            * (reliability["confidence"] - reliability["accuracy"]).abs()
        ).sum()
        / total
    )
    return {
        "model": model,
        "points": len(valid),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "ece": ece,
        "coverage90": float(covered.mean()),
        "width90": float((valid["p95_knots"] - valid["p05_knots"]).mean()),
        "data_std": float(valid["data_std_knots"].mean()),
        "model_std": float(valid["model_std_knots"].mean()),
        "total_std": float(valid["total_std_knots"].mean()),
    }


def _lead_summary(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    valid = _valid_forecasts(frame)
    valid["lead_band"] = pd.cut(valid["lead"], LEAD_BINS, labels=LEAD_LABELS)
    rows = []
    for band, group in valid.groupby("lead_band", observed=True):
        error = group["predicted_mean_knots"] - group["true_wind_knots"]
        coverage = (group["true_wind_knots"] >= group["p05_knots"]) & (
            group["true_wind_knots"] <= group["p95_knots"]
        )
        rows.append(
            {
                "model": model,
                "lead_band": str(band),
                "mae": float(error.abs().mean()),
                "coverage90": float(coverage.mean()),
                "width90": float((group["p95_knots"] - group["p05_knots"]).mean()),
                "total_std": float(group["total_std_knots"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_test_comparison_atlas(
    baseline: pd.DataFrame,
    calibrated: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {"before_calibration": baseline, "after_calibration": calibrated}
    metrics = pd.DataFrame([_metrics(frame, name) for name, frame in frames.items()])
    metrics.to_csv(output_dir / "test_before_after_metrics.csv", index=False)
    reliability = pd.concat([_reliability(frame, name) for name, frame in frames.items()], ignore_index=True)
    reliability.to_csv(output_dir / "test_reliability_before_after.csv", index=False)
    leads = pd.concat([_lead_summary(frame, name) for name, frame in frames.items()], ignore_index=True)
    leads.to_csv(output_dir / "test_lead_band_before_after.csv", index=False)

    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    for ax, column, title in zip(
        axes,
        ["mae", "rmse", "ece", "coverage90", "width90"],
        ["MAE", "RMSE", "ECE", "90% coverage", "90% width"],
    ):
        ax.bar(["Before", "After"], metrics[column], color=["#888888", "#2563eb"])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    _save(fig, output_dir / "test_metrics_before_after.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    for name, group in reliability.groupby("model"):
        ax.plot(group.confidence, group.accuracy, "o-", label=name.replace("_", " ").title())
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted confidence", ylabel="Observed accuracy", title="Test reliability")
    ax.legend()
    _save(fig, output_dir / "test_reliability_before_after.png")

    base_day = baseline[baseline.issue_time_utc == baseline.issue_time_utc.iloc[0]]
    cal_day = calibrated[calibrated.issue_time_utc == calibrated.issue_time_utc.iloc[0]]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(cal_day.lead, cal_day.true_wind_knots, color="black", label="Observed", linewidth=1.5)
    ax.plot(base_day.lead, base_day.predicted_mean_knots, color="#888888", label="Before calibration")
    ax.plot(cal_day.lead, cal_day.predicted_mean_knots, color="#2563eb", label="After calibration")
    ax.fill_between(cal_day.lead, cal_day.p05_knots, cal_day.p95_knots, color="#2563eb", alpha=0.18, label="After 90% interval")
    ax.set(xlabel="Lead", ylabel="Wind speed (knots)", title="Frozen-test forecast before and after calibration")
    ax.legend(ncol=2)
    _save(fig, output_dir / "test_fit_before_after.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, column, title in zip(axes, ["mae", "coverage90", "width90"], ["MAE", "90% coverage", "90% width"]):
        pivot = leads.pivot(index="lead_band", columns="model", values=column).reindex(LEAD_LABELS)
        pivot.plot.bar(ax=ax, color=["#2563eb", "#888888"])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    _save(fig, output_dir / "test_lead_band_before_after.png")
    return metrics


def _candidate_frame(manifest: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for order, candidate in enumerate(manifest.get("candidates", []), start=1):
        row = {"iteration": order, "coefficient": candidate["coefficient"], "eligible": candidate["eligible"]}
        row.update({key: value for key, value in candidate.get("metrics", {}).items() if np.isscalar(value)})
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_reliability(ax: plt.Axes, metrics: dict[str, Any], label: str) -> None:
    reliability = metrics.get("reliability", {})
    confidence = np.asarray(reliability.get("average_confidence", []), dtype=float)
    accuracy = np.asarray(reliability.get("accuracy", []), dtype=float)
    count = np.asarray(reliability.get("count", []), dtype=float)
    keep = count > 0
    if keep.any():
        ax.plot(confidence[keep], accuracy[keep], "o-", label=label)


def save_calibration_atlas(
    manifest: dict[str, Any],
    epoch_log: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = _candidate_frame(manifest)
    candidates.to_csv(output_dir / "calibration_candidates.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, column, title in zip(
        axes.flat,
        ["ece", "rece", "mae", "crps", "width90", "coverage90"],
        ["ECE", "Signed calibration error", "MAE", "CRPS", "90% width", "90% coverage"],
    ):
        if column in candidates:
            ax.plot(candidates.iteration, candidates[column], "o-")
            best = candidates.coefficient.eq(float(manifest["best_coefficient"]))
            if best.any():
                ax.scatter(candidates.loc[best, "iteration"], candidates.loc[best, column], color="#dc2626", zorder=3, label="Selected")
        ax.set(title=title, xlabel="Calibration candidate")
    _save(fig, output_dir / "calibration_candidate_metrics.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for coefficient, group in epoch_log.groupby("coefficient"):
        label = f"c={coefficient:g}"
        for ax, column, title in zip(axes.flat, ["nll", "soft_ece", "mean_confidence", "objective"], ["NLL", "Soft ECE", "Mean confidence", "Objective"]):
            ax.plot(group.epoch, group[column], label=label, alpha=0.8)
            ax.set(title=title, xlabel="Calibration epoch")
    if not epoch_log.empty:
        axes[0, 0].legend(fontsize=7, ncol=2)
    _save(fig, output_dir / "calibration_epoch_curves.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    _plot_reliability(ax, manifest.get("base_metrics", {}), "Before calibration")
    _plot_reliability(ax, manifest.get("select_metrics", {}), "After calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted confidence", ylabel="Observed accuracy", title="Selection reliability")
    ax.legend()
    _save(fig, output_dir / "calibration_reliability_before_after.png")

    comparison = pd.DataFrame(
        [
            {"stage": "Before", **{k: manifest.get("base_metrics", {}).get(k, np.nan) for k in ("ece", "mae", "crps", "width90", "coverage90")}},
            {"stage": "After", **{k: manifest.get("select_metrics", {}).get(k, np.nan) for k in ("ece", "mae", "crps", "width90", "coverage90")}},
            {"stage": "Audit", **{k: manifest.get("audit_metrics", {}).get(k, np.nan) for k in ("ece", "mae", "crps", "width90", "coverage90")}},
        ]
    )
    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    for ax, column in zip(axes, ["ece", "mae", "crps", "width90", "coverage90"]):
        ax.bar(comparison.stage, comparison[column], color=["#888888", "#2563eb", "#16a34a"])
        ax.set_title(column.upper())
        ax.tick_params(axis="x", rotation=20)
    _save(fig, output_dir / "calibration_metrics_before_after.png")
