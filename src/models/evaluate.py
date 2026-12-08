"""Chronological evaluation utilities for the weekly seasonal baseline."""

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.baseline import baseline_predictions

BASE_DIR = Path("/opt/airflow")
FEATURE_DIR = BASE_DIR / "data" / "features"
OUTPUT_DIR = BASE_DIR / "output" / "model_evaluation"
TEST_YEAR = 2022
REQUIRED_FEATURE_COLUMNS = ["pickup_hour", "pickup_zone_id", "pickup_count", "lag_168h"]


def calculate_metrics(actual, prediction):
    """Calculate MAE, RMSE, and WAPE percent, excluding non-finite pairs."""
    actual_values = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    prediction_values = pd.to_numeric(pd.Series(prediction), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if len(actual_values) != len(prediction_values):
        raise ValueError("Actual and prediction arrays must have the same length")

    valid = np.isfinite(actual_values) & np.isfinite(prediction_values)
    errors = prediction_values[valid] - actual_values[valid]
    absolute_error_sum = float(np.abs(errors).sum())
    actual_absolute_sum = float(np.abs(actual_values[valid]).sum())
    count = int(valid.sum())
    return {
        "n": count,
        "excluded": int(len(valid) - count),
        "mae": absolute_error_sum / count if count else None,
        "rmse": math.sqrt(float(np.square(errors).sum()) / count) if count else None,
        "wape_percent": 100.0 * absolute_error_sum / actual_absolute_sum if actual_absolute_sum else None,
    }


def _add_group_stats(accumulator, frame, group_column):
    grouped = frame.groupby(group_column, sort=True).agg(
        n=("actual", "size"),
        absolute_error_sum=("absolute_error", "sum"),
        squared_error_sum=("squared_error", "sum"),
        actual_absolute_sum=("actual_absolute", "sum"),
    )
    for key, row in grouped.iterrows():
        key = int(key)
        current = accumulator.setdefault(
            key,
            {"n": 0, "absolute_error_sum": 0.0, "squared_error_sum": 0.0, "actual_absolute_sum": 0.0},
        )
        for metric in current:
            current[metric] += row[metric]


def _finalize_group_stats(accumulator, group_name):
    rows = []
    for key, values in sorted(accumulator.items()):
        count = int(values["n"])
        absolute_error_sum = float(values["absolute_error_sum"])
        actual_absolute_sum = float(values["actual_absolute_sum"])
        rows.append({
            group_name: key,
            "n": count,
            "mae": absolute_error_sum / count if count else None,
            "rmse": math.sqrt(float(values["squared_error_sum"]) / count) if count else None,
            "wape_percent": 100.0 * absolute_error_sum / actual_absolute_sum if actual_absolute_sum else None,
        })
    return rows


def evaluate_baseline(feature_dir=None, output_dir=None):
    """Evaluate 2022 only, streaming its monthly feature files independently."""
    feature_dir = Path(feature_dir) if feature_dir is not None else FEATURE_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    overall_sums = {"n": 0, "excluded": 0, "absolute_error_sum": 0.0, "squared_error_sum": 0.0, "actual_absolute_sum": 0.0}
    by_hour_sums = {}
    by_zone_sums = {}
    files_read = 0

    for month in range(1, 13):
        label = f"{TEST_YEAR}-{month:02d}"
        source = feature_dir / f"year={TEST_YEAR}" / f"month={month:02d}" / "part-00000.parquet"
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(f"2022 feature Parquet file is missing or empty for {label}: {source}")

        logging.info("Evaluating baseline for %s from %s", label, source)
        features = pd.read_parquet(source, columns=REQUIRED_FEATURE_COLUMNS + ["hour"])
        predictions = baseline_predictions(features)
        if predictions["pickup_hour"].dt.year.ne(TEST_YEAR).any() or predictions["pickup_hour"].dt.month.ne(month).any():
            raise ValueError(f"Feature rows do not match their 2022 monthly partition: {label}")

        actual = pd.to_numeric(predictions["actual"], errors="coerce")
        predicted = pd.to_numeric(predictions["prediction"], errors="coerce")
        valid = np.isfinite(actual.to_numpy(dtype=float, na_value=np.nan)) & np.isfinite(
            predicted.to_numpy(dtype=float, na_value=np.nan)
        )
        valid_rows = predictions.loc[valid, ["hour", "pickup_zone_id", "actual", "prediction"]].copy()
        valid_rows["error"] = valid_rows["prediction"] - valid_rows["actual"]
        valid_rows["absolute_error"] = valid_rows["error"].abs()
        valid_rows["squared_error"] = valid_rows["error"].pow(2)
        valid_rows["actual_absolute"] = valid_rows["actual"].abs()

        overall_sums["n"] += len(valid_rows)
        overall_sums["excluded"] += len(predictions) - len(valid_rows)
        overall_sums["absolute_error_sum"] += float(valid_rows["absolute_error"].sum())
        overall_sums["squared_error_sum"] += float(valid_rows["squared_error"].sum())
        overall_sums["actual_absolute_sum"] += float(valid_rows["actual_absolute"].sum())
        _add_group_stats(by_hour_sums, valid_rows, "hour")
        _add_group_stats(by_zone_sums, valid_rows, "pickup_zone_id")
        files_read += 1
        logging.info(
            "Finished %s: rows=%d evaluated=%d excluded_null_or_invalid=%d",
            label, len(predictions), len(valid_rows), len(predictions) - len(valid_rows),
        )

    count = int(overall_sums["n"])
    abs_sum = float(overall_sums["absolute_error_sum"])
    actual_abs_sum = float(overall_sums["actual_absolute_sum"])
    overall = {
        "n": count,
        "excluded": int(overall_sums["excluded"]),
        "mae": abs_sum / count if count else None,
        "rmse": math.sqrt(float(overall_sums["squared_error_sum"]) / count) if count else None,
        "wape_percent": 100.0 * abs_sum / actual_abs_sum if actual_abs_sum else None,
    }
    result = {
        "model": "168-hour lag baseline",
        "target": "pickup_count",
        "prediction_feature": "lag_168h",
        "test_period": f"{TEST_YEAR}-01 through {TEST_YEAR}-12",
        "monthly_files_read": files_read,
        "overall": overall,
        "by_hour": _finalize_group_stats(by_hour_sums, "hour"),
        "by_zone": _finalize_group_stats(by_zone_sums, "pickup_zone_id"),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(result["by_hour"]).to_csv(output_dir / "metrics_by_hour.csv", index=False)
    pd.DataFrame(result["by_zone"]).to_csv(output_dir / "metrics_by_zone.csv", index=False)
    _write_report(output_dir / "report.md", result)
    logging.info("Baseline evaluation complete: %s", overall)
    return {"overall": overall, "output_dir": str(output_dir), "monthly_files_read": files_read}


def _write_report(path: Path, result):
    overall = result["overall"]
    wape = "n/a" if overall["wape_percent"] is None else f"{overall['wape_percent']:.2f}%"
    mae = "n/a" if overall["mae"] is None else f"{overall['mae']:.3f}"
    rmse = "n/a" if overall["rmse"] is None else f"{overall['rmse']:.3f}"
    highest_error_hours = sorted(result["by_hour"], key=lambda row: row["mae"] or -1, reverse=True)[:3]
    highest_error_zones = sorted(result["by_zone"], key=lambda row: row["mae"] or -1, reverse=True)[:3]
    hour_text = ", ".join(f"{row['hour']:02d}:00 (MAE {row['mae']:.3f})" for row in highest_error_hours)
    zone_text = ", ".join(f"{row['pickup_zone_id']} (MAE {row['mae']:.3f})" for row in highest_error_zones)
    report = (
        "# Baseline model evaluation\n\n"
        "## Protocol\n\n"
        "The prediction is the same taxi zone's pickup count 168 hours earlier. "
        "Evaluation uses the untouched chronological 2022 test period; feature rows from 2019–2021 are not scored. "
        "Rows with a null or non-finite actual or lag prediction are excluded. WAPE is reported as a percentage.\n\n"
        f"- Test period: {result['test_period']}\n"
        f"- Monthly files read: {result['monthly_files_read']}\n"
        f"- Evaluated rows: {overall['n']:,}\n"
        f"- Excluded rows: {overall['excluded']:,}\n\n"
        "## Overall metrics\n\n"
        "| MAE | RMSE | WAPE |\n|---:|---:|---:|\n"
        f"| {mae} | {rmse} | {wape} |\n\n"
        "## Largest group MAE values\n\n"
        f"- Forecast hour: {hour_text or 'n/a'}\n"
        f"- Taxi zone ID: {zone_text or 'n/a'}\n\n"
        "Detailed metrics by hour and zone are in `metrics_by_hour.csv` and `metrics_by_zone.csv`.\n"
    )
    path.write_text(report, encoding="utf-8")
