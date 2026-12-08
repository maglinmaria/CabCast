"""Batch distribution drift checks for engineered inputs and forecasts.

Drift is a distribution change signal. It is not evidence by itself that model
quality has degraded; confirm impact against labeled outcomes and evaluation.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.monitoring.monitoring import (
    DEFAULT_MONITORING_DIR,
    _run_id,
    _run_timestamp,
    _write_json,
)
from src.processing.feature_engineering import FEATURE_COLUMNS

NUMERIC_DRIFT_WARN = 0.10
NUMERIC_DRIFT_THRESHOLD = 0.20
CATEGORICAL_DRIFT_WARN = 0.10
CATEGORICAL_DRIFT_THRESHOLD = 0.20
MINIMUM_SAMPLE_SIZE = 20
PSI_BINS = 10
CALENDAR_FEATURES = {
    "hour", "day_of_week", "month", "is_weekend", "is_holiday", "pickup_zone_id",
}
DATA_DRIFT_FEATURES = [column for column in FEATURE_COLUMNS if column != "pickup_hour"]
PREDICTION_COLUMN = "predicted_pickup_count"


def _period(frame: pd.DataFrame, column: str) -> dict | None:
    if column not in frame:
        return None
    timestamps = pd.to_datetime(frame[column], errors="coerce").dropna()
    if timestamps.empty:
        return None
    return {"start": timestamps.min().isoformat(), "end": timestamps.max().isoformat()}


def _psi(reference: np.ndarray, comparison: np.ndarray) -> float:
    """Population Stability Index using reference quantile bins."""
    quantiles = np.linspace(0.0, 1.0, PSI_BINS + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 2:
        # A narrow reference bin keeps a constant baseline sensitive to a shift.
        center = float(reference[0])
        delta = max(abs(center) * 1e-6, 1e-6)
        edges = np.array([-np.inf, center - delta, center + delta, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(reference, bins=edges)[0].astype(float)
    cmp_counts = np.histogram(comparison, bins=edges)[0].astype(float)
    epsilon = 1e-6
    ref_share = (ref_counts + epsilon) / (ref_counts.sum() + epsilon * len(ref_counts))
    cmp_share = (cmp_counts + epsilon) / (cmp_counts.sum() + epsilon * len(cmp_counts))
    return float(np.sum((cmp_share - ref_share) * np.log(cmp_share / ref_share)))


def _tvd(reference: pd.Series, comparison: pd.Series) -> float:
    """Total variation distance over the union of observed categories (0..1)."""
    ref = reference.astype("string").value_counts(normalize=True)
    cmp = comparison.astype("string").value_counts(normalize=True)
    categories = ref.index.union(cmp.index)
    return float(0.5 * (ref.reindex(categories, fill_value=0) - cmp.reindex(categories, fill_value=0)).abs().sum())


def _status(score: float, warning: float, threshold: float) -> str:
    if score >= threshold:
        return "DRIFT"
    if score >= warning:
        return "WARN"
    return "STABLE"


def _compare_feature(reference: pd.Series, comparison: pd.Series, feature: str) -> dict:
    if feature in CALENDAR_FEATURES or not pd.api.types.is_numeric_dtype(reference):
        score = _tvd(reference, comparison)
        method = "total_variation_distance"
        warning, threshold = CATEGORICAL_DRIFT_WARN, CATEGORICAL_DRIFT_THRESHOLD
    else:
        left = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(comparison, errors="coerce").to_numpy(dtype=float)
        left, right = left[np.isfinite(left)], right[np.isfinite(right)]
        if len(left) < MINIMUM_SAMPLE_SIZE or len(right) < MINIMUM_SAMPLE_SIZE:
            return {"feature": feature, "method": "population_stability_index", "score": None,
                    "status": "INSUFFICIENT_DATA", "reference_rows": len(left), "comparison_rows": len(right)}
        score = _psi(left, right)
        method = "population_stability_index"
        warning, threshold = NUMERIC_DRIFT_WARN, NUMERIC_DRIFT_THRESHOLD
    return {"feature": feature, "method": method, "score": score,
            "warning_threshold": warning, "drift_threshold": threshold,
            "status": _status(score, warning, threshold),
            "reference_rows": int(reference.notna().sum()),
            "comparison_rows": int(comparison.notna().sum())}


def _drift_report(
    *, monitoring_type: str, feature_reports: list[dict], reference_period: dict | None,
    comparison_period: dict | None, run_timestamp: datetime, report_path: Path | None,
    missing_features: list[str] | None = None,
) -> dict:
    affected = [item["feature"] for item in feature_reports if item["status"] == "DRIFT"]
    insufficient = bool(missing_features) or any(item["status"] == "INSUFFICIENT_DATA" for item in feature_reports)
    status = "INSUFFICIENT_DATA" if insufficient and not affected else "DRIFT" if affected else "STABLE"
    result = {
        "monitoring_timestamp": run_timestamp.isoformat(),
        "monitoring_run_timestamp": run_timestamp.isoformat(),
        "monitoring_run_id": _run_id(run_timestamp),
        "monitoring_type": monitoring_type,
        "scope": "historical_batch_comparison",
        "real_time_monitoring": False,
        "drift_status": status,
        "status": status,
        "drift_detected": bool(affected),
        "model_performance_degradation_confirmed": False,
        "interpretation": "Drift indicates a distribution change; confirm impact with labeled outcomes and evaluation.",
        "features_checked": [item["feature"] for item in feature_reports],
        "feature_scores": feature_reports,
        "affected_features": affected,
        "missing_features": missing_features or [],
        "comparison_periods": {"reference": reference_period, "comparison": comparison_period},
        "model_provenance": [],
        "report_path": str(report_path) if report_path else None,
    }
    return result


def _finish_report(report: dict, report_dir: Path | None, prefix: str) -> dict:
    if report_dir is not None:
        path = report_dir / f"{prefix}_{report['monitoring_run_id']}.json"
        report["report_path"] = str(path)
        _write_json(report, path)
    return report


def detect_data_drift(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    features: Sequence[str] | None = None,
    report_dir: Path | None = DEFAULT_MONITORING_DIR / "drift",
    run_timestamp: datetime | pd.Timestamp | None = None,
) -> dict:
    """Compare engineered feature distributions without repeating quality checks.

    Empty/undersized data and missing columns are reported as insufficient
    comparison data. Call `monitor_feature_dataset` separately for data quality.
    """
    if not isinstance(reference, pd.DataFrame) or not isinstance(comparison, pd.DataFrame):
        raise TypeError("reference and comparison must be pandas DataFrames")
    run_time = _run_timestamp(run_timestamp)
    selected = list(DATA_DRIFT_FEATURES if features is None else features)
    missing = sorted((set(selected) - set(reference.columns)) | (set(selected) - set(comparison.columns)))
    reports = []
    if not reference.empty and not comparison.empty:
        for feature in selected:
            if feature in missing:
                continue
            left, right = reference[feature].dropna(), comparison[feature].dropna()
            if len(left) < MINIMUM_SAMPLE_SIZE or len(right) < MINIMUM_SAMPLE_SIZE:
                reports.append({"feature": feature, "method": "not_computed", "score": None,
                                "status": "INSUFFICIENT_DATA", "reference_rows": len(left),
                                "comparison_rows": len(right)})
            else:
                reports.append(_compare_feature(left, right, feature))
    elif selected:
        reports = [{"feature": feature, "method": "not_computed", "score": None,
                    "status": "INSUFFICIENT_DATA", "reference_rows": len(reference),
                    "comparison_rows": len(comparison)} for feature in selected if feature not in missing]
    report = _drift_report(
        monitoring_type="feature_data_drift", feature_reports=reports,
        reference_period=_period(reference, "pickup_hour"),
        comparison_period=_period(comparison, "pickup_hour"),
        run_timestamp=run_time, report_path=None, missing_features=missing,
    )
    if missing or reference.empty or comparison.empty:
        report["drift_status"] = "INSUFFICIENT_DATA"
    report["status"] = report["drift_status"]
    return _finish_report(report, Path(report_dir) if report_dir is not None else None, "data_drift")


def detect_prediction_drift(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    prediction_column: str = PREDICTION_COLUMN,
    report_dir: Path | None = DEFAULT_MONITORING_DIR / "drift",
    run_timestamp: datetime | pd.Timestamp | None = None,
) -> dict:
    """Compare prediction-count distributions for two persisted forecast batches."""
    if not isinstance(reference, pd.DataFrame) or not isinstance(comparison, pd.DataFrame):
        raise TypeError("reference and comparison must be pandas DataFrames")
    run_time = _run_timestamp(run_timestamp)
    missing = [prediction_column] if prediction_column not in reference or prediction_column not in comparison else []
    reports = []
    if not missing:
        left = pd.to_numeric(reference[prediction_column], errors="coerce").dropna()
        right = pd.to_numeric(comparison[prediction_column], errors="coerce").dropna()
        if len(left) < MINIMUM_SAMPLE_SIZE or len(right) < MINIMUM_SAMPLE_SIZE:
            reports.append({"feature": prediction_column, "method": "not_computed", "score": None,
                            "status": "INSUFFICIENT_DATA", "reference_rows": len(left),
                            "comparison_rows": len(right)})
        else:
            reports.append(_compare_feature(left, right, prediction_column))
    report = _drift_report(
        monitoring_type="prediction_drift", feature_reports=reports,
        reference_period=_period(reference, "forecast_timestamp"),
        comparison_period=_period(comparison, "forecast_timestamp"),
        run_timestamp=run_time, report_path=None, missing_features=missing,
    )
    if missing or not reports or reports[0]["status"] == "INSUFFICIENT_DATA":
        report["drift_status"] = "INSUFFICIENT_DATA"
    report["status"] = report["drift_status"]
    if {"model_name", "model_version"}.issubset(reference.columns) and {"model_name", "model_version"}.issubset(comparison.columns):
        report["model_provenance"] = {
            "reference": [
                {"name": name, "version": version}
                for name, version in sorted({
                    (str(row.model_name), str(row.model_version))
                    for row in reference[["model_name", "model_version"]].dropna().itertuples(index=False)
                })
            ],
            "comparison": [
                {"name": name, "version": version}
                for name, version in sorted({
                    (str(row.model_name), str(row.model_version))
                    for row in comparison[["model_name", "model_version"]].dropna().itertuples(index=False)
                })
            ],
        }
    return _finish_report(report, Path(report_dir) if report_dir is not None else None, "prediction_drift")
