"""Historical feature quality checks and batch prediction record storage.

These functions are deliberately separate from training, FastAPI, and forecast
execution. They can be called by a future scheduled workflow or request hook.
They report batch observations; they do not imply streaming or live monitoring.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.models.model_loader import ZONE_LOOKUP_PATH, load_valid_zone_ids
from src.models.train import BASE_DIR, FEATURE_DIR
from src.processing.feature_engineering import FEATURE_COLUMNS

LOGGER = logging.getLogger(__name__)

HISTORY_NULLABLE_COLUMNS = {
    "lag_1h", "lag_24h", "lag_168h", "rolling_24h_mean", "rolling_168h_mean",
}
PREDICTION_COLUMNS = [
    "forecast_timestamp", "pickup_zone_id", "predicted_pickup_count",
    "model_name", "model_version",
]
DEFAULT_MONITORING_DIR = BASE_DIR / "output" / "monitoring"


def _run_timestamp(value: datetime | pd.Timestamp | None = None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC").to_pydatetime()
    return stamp.tz_convert("UTC").to_pydatetime()


def _run_id(timestamp: datetime) -> str:
    return timestamp.strftime("%Y%m%dT%H%M%S%fZ")


def _check(name: str, status: str, observed, message: str) -> dict:
    return {"name": name, "status": status, "observed": observed, "message": message}


def _overall_status(checks: Sequence[dict]) -> str:
    statuses = {check["status"] for check in checks}
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _write_json(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def _period_bounds(year: int, month: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(year=int(year), month=int(month), day=1)
    return start, start + pd.offsets.MonthBegin(1)


def assess_feature_partition(
    frame: pd.DataFrame,
    year: int,
    month: int,
    valid_zone_ids: Iterable[int],
) -> dict:
    """Check one engineered monthly partition against the training data grid.

    Nulls in lag and rolling history fields are warnings because the existing
    feature pipeline intentionally leaves early-history values missing. Null
    timestamps, zone keys, calendar fields, or pickup counts are failures.
    """
    start, end = _period_bounds(year, month)
    allowed_zones = frozenset(int(zone) for zone in valid_zone_ids)
    missing_columns = sorted(set(FEATURE_COLUMNS).difference(frame.columns))
    checks = [
        _check(
            "feature_schema",
            "FAIL" if missing_columns else "PASS",
            {"missing_columns": missing_columns},
            "Required engineered feature columns are present." if not missing_columns
            else "Restore the required feature columns before monitoring this partition.",
        )
    ]

    missing_values = {
        column: int(frame[column].isna().sum())
        for column in FEATURE_COLUMNS
        if column in frame.columns
    }
    critical_nulls = {
        column: count for column, count in missing_values.items()
        if count and column not in HISTORY_NULLABLE_COLUMNS
    }
    history_nulls = {
        column: count for column, count in missing_values.items()
        if count and column in HISTORY_NULLABLE_COLUMNS
    }
    if missing_columns:
        missingness_status = "FAIL"
    elif critical_nulls:
        missingness_status = "FAIL"
    elif history_nulls:
        missingness_status = "WARN"
    else:
        missingness_status = "PASS"
    checks.append(_check(
        "missing_values",
        missingness_status,
        {"by_column": missing_values, "critical_columns": critical_nulls,
         "history_columns": history_nulls},
        "No unexpected nulls were found." if missingness_status == "PASS"
        else "Only early-history lag/rolling nulls are present; accepted by the feature pipeline." if missingness_status == "WARN"
        else "Required fields contain nulls or required columns are absent.",
    ))

    if "pickup_hour" in frame.columns:
        timestamps = pd.to_datetime(frame["pickup_hour"], errors="coerce")
    else:
        timestamps = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    timezone_aware = getattr(getattr(timestamps, "dt", None), "tz", None) is not None
    if "pickup_zone_id" in frame.columns:
        zones_numeric = pd.to_numeric(frame["pickup_zone_id"], errors="coerce")
    else:
        zones_numeric = pd.Series(np.nan, index=frame.index, dtype="float64")
    zone_integral = zones_numeric.notna() & zones_numeric.mod(1).eq(0)
    timestamps_valid = timestamps.notna()
    on_hour = timestamps_valid & timestamps.eq(timestamps.dt.floor("h"))
    in_month = timestamps_valid & timestamps.ge(start) & timestamps.lt(end)

    invalid_timestamps = int((~timestamps_valid).sum())
    off_hour_timestamps = int((timestamps_valid & ~on_hour).sum())
    out_of_month_timestamps = int((timestamps_valid & ~in_month).sum())
    timestamp_status = "FAIL" if timezone_aware or invalid_timestamps or off_hour_timestamps or out_of_month_timestamps else "PASS"
    checks.append(_check(
        "hourly_timestamp_validity",
        timestamp_status,
        {"timezone_aware": timezone_aware, "invalid": invalid_timestamps,
         "off_hour": off_hour_timestamps, "outside_partition": out_of_month_timestamps},
        "Timestamps are naive, hourly, and within the partition month." if timestamp_status == "PASS"
        else "Fix null, timezone-aware, off-hour, or out-of-month timestamps.",
    ))

    invalid_zone_values = int((~zone_integral).sum())
    observed_zone_ids = sorted({int(value) for value in zones_numeric[zone_integral].unique()})
    unexpected_zones = sorted(set(observed_zone_ids).difference(allowed_zones))
    zone_status = "FAIL" if invalid_zone_values or unexpected_zones or not allowed_zones else "PASS"
    checks.append(_check(
        "taxi_zone_ids",
        zone_status,
        {"invalid_values": invalid_zone_values, "unexpected_zone_ids": unexpected_zones,
         "lookup_zone_count": len(allowed_zones)},
        "All zone IDs are valid TLC lookup IDs." if zone_status == "PASS"
        else "Correct invalid or unexpected zone IDs and refresh the TLC reference lookup if needed.",
    ))

    key_valid = timestamps_valid & on_hour & in_month & zone_integral
    keys = pd.DataFrame({
        "pickup_hour": timestamps.loc[key_valid],
        "pickup_zone_id": zones_numeric.loc[key_valid].astype("int64"),
    })
    duplicate_mask = keys.duplicated(["pickup_hour", "pickup_zone_id"], keep=False)
    duplicate_records = int(duplicate_mask.sum())
    duplicate_examples = keys.loc[duplicate_mask].head(5).astype(str).to_dict("records")
    checks.append(_check(
        "duplicate_zone_hour_records",
        "FAIL" if duplicate_records else "PASS",
        {"duplicate_records": duplicate_records, "examples": duplicate_examples},
        "No duplicate zone-hour keys were found." if not duplicate_records
        else "Remove duplicate pickup_hour/pickup_zone_id rows before downstream use.",
    ))

    expected_hours = pd.date_range(start, end, freq="h", inclusive="left")
    expected_keys = pd.MultiIndex.from_product(
        [expected_hours, sorted(allowed_zones)], names=["pickup_hour", "pickup_zone_id"]
    )
    observed_keys = pd.MultiIndex.from_frame(keys.drop_duplicates())
    missing_keys = expected_keys.difference(observed_keys)
    missing_examples = [
        {"pickup_hour": timestamp.isoformat(), "pickup_zone_id": int(zone)}
        for timestamp, zone in list(missing_keys[:5])
    ]
    missing_record_count = int(len(missing_keys))
    hourly_status = "FAIL" if not allowed_zones or missing_record_count else "PASS"
    checks.append(_check(
        "missing_hourly_zone_records",
        hourly_status,
        {"expected_records": int(len(expected_keys)), "missing_records": missing_record_count,
         "examples": missing_examples},
        "The full hourly-by-zone grid is present." if hourly_status == "PASS"
        else "Restore or rebuild the missing hourly feature rows for this month and zone grid.",
    ))

    if "pickup_count" in frame.columns:
        count_values = pd.to_numeric(frame["pickup_count"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        invalid_counts = int((~np.isfinite(count_values)).sum())
        negative_counts = int((np.isfinite(count_values) & (count_values < 0)).sum())
    else:
        invalid_counts = len(frame)
        negative_counts = 0
    count_status = "FAIL" if invalid_counts or negative_counts else "PASS"
    checks.append(_check(
        "pickup_count_validity",
        count_status,
        {"invalid_or_missing": invalid_counts, "negative": negative_counts},
        "Pickup counts are present, finite, numeric, and nonnegative." if count_status == "PASS"
        else "Repair missing, nonnumeric, non-finite, or negative pickup_count values.",
    ))

    valid_dates = timestamps[timestamps_valid]
    return {
        "period": f"{int(year):04d}-{int(month):02d}",
        "row_count": int(len(frame)),
        "observed_timestamp_start": valid_dates.min().isoformat() if len(valid_dates) else None,
        "observed_timestamp_end": valid_dates.max().isoformat() if len(valid_dates) else None,
        "status": _overall_status(checks),
        "checks": checks,
    }


def _parse_partition_period(path: Path) -> tuple[int, int] | None:
    year = next((part[5:] for part in path.parts if part.startswith("year=")), None)
    month = next((part[6:] for part in path.parts if part.startswith("month=")), None)
    try:
        value = (int(year), int(month))
        _period_bounds(*value)
        if not 1 <= value[1] <= 12:
            return None
        return value
    except (TypeError, ValueError):
        return None


def _months_between(first: tuple[int, int], last: tuple[int, int]) -> list[tuple[int, int]]:
    result = []
    year, month = first
    while (year, month) <= last:
        result.append((year, month))
        month += 1
        if month == 13:
            month, year = 1, year + 1
    return result


def monitor_feature_dataset(
    feature_dir: Path = FEATURE_DIR,
    *,
    report_dir: Path | None = None,
    valid_zone_ids: Iterable[int] | None = None,
    expected_periods: Iterable[tuple[int, int]] | None = None,
    run_timestamp: datetime | pd.Timestamp | None = None,
) -> dict:
    """Scan monthly engineered feature partitions and write a JSON report.

    If ``expected_periods`` is omitted, the monitor checks all months between
    the first and last discovered partitions. Pass an explicit period range to
    detect missing leading or trailing partitions as well.
    """
    run_time = _run_timestamp(run_timestamp)
    run_id = _run_id(run_time)
    feature_dir = Path(feature_dir)
    report_dir = Path(report_dir) if report_dir is not None else DEFAULT_MONITORING_DIR / "data_quality"
    paths_by_period: dict[tuple[int, int], list[Path]] = {}
    for path in feature_dir.glob("year=*/month=*/part-00000.parquet"):
        period = _parse_partition_period(path)
        if period is not None:
            paths_by_period.setdefault(period, []).append(path)

    lookup_error = None
    if valid_zone_ids is None:
        try:
            valid_zone_ids = load_valid_zone_ids(ZONE_LOOKUP_PATH)
        except Exception as exc:
            valid_zone_ids = ()
            lookup_error = str(exc)
    zones = frozenset(int(value) for value in valid_zone_ids)

    if expected_periods is not None:
        periods = sorted(set((int(year), int(month)) for year, month in expected_periods))
        coverage_basis = "explicit expected_periods"
    elif paths_by_period:
        periods = _months_between(min(paths_by_period), max(paths_by_period))
        coverage_basis = "discovered first-to-last partitions"
    else:
        periods = []
        coverage_basis = "no partitions discovered"

    partition_reports = []
    for year, month in periods:
        candidates = paths_by_period.get((year, month), [])
        if len(candidates) != 1:
            message = "Feature partition is missing." if not candidates else "Multiple files map to the same feature partition."
            partition_reports.append({
                "period": f"{year:04d}-{month:02d}",
                "row_count": 0,
                "status": "FAIL",
                "checks": [_check("feature_partition", "FAIL", {"paths": [str(p) for p in candidates]}, message)],
            })
            continue
        path = candidates[0]
        try:
            frame = pd.read_parquet(path)
        except Exception as exc:
            partition_reports.append({
                "period": f"{year:04d}-{month:02d}",
                "row_count": 0,
                "status": "FAIL",
                "checks": [_check(
                    "feature_partition_readable", "FAIL", {"path": str(path), "error": str(exc)},
                    "Repair or replace the unreadable feature partition.",
                )],
            })
            continue
        report = assess_feature_partition(frame, year, month, zones)
        report["source_partition"] = str(path)
        if lookup_error:
            report["checks"].append(_check(
                "taxi_zone_lookup_available", "FAIL", {"error": lookup_error},
                "Restore the TLC taxi zone lookup before running feature monitoring.",
            ))
            report["status"] = _overall_status(report["checks"])
        partition_reports.append(report)

    if lookup_error and not partition_reports:
        partition_reports.append({
            "period": None,
            "row_count": 0,
            "status": "FAIL",
            "checks": [_check(
                "taxi_zone_lookup_available", "FAIL", {"error": lookup_error},
                "Restore the TLC taxi zone lookup before running feature monitoring.",
            )],
        })
    if not partition_reports:
        partition_reports.append({
            "period": None,
            "row_count": 0,
            "status": "FAIL",
            "checks": [_check(
                "feature_partitions_available", "FAIL", {"feature_dir": str(feature_dir)},
                "No monthly feature partitions were found at the configured path.",
            )],
        })

    missing_periods = [
        f"{year:04d}-{month:02d}" for year, month in periods
        if (year, month) not in paths_by_period
    ]
    top_checks = [
        _check(
            "expected_monthly_partitions",
            "FAIL" if missing_periods else "PASS",
            {"coverage_basis": coverage_basis, "missing_periods": missing_periods},
            "All expected monthly feature partitions are present." if not missing_periods
            else "Restore or rebuild the missing monthly feature partitions.",
        ),
        _check(
            "taxi_zone_lookup_available",
            "FAIL" if lookup_error or not zones else "PASS",
            {"zone_count": len(zones), "error": lookup_error},
            "Taxi zone lookup is available." if not lookup_error and zones
            else "Restore the TLC taxi zone lookup before running feature monitoring.",
        ),
    ]
    statuses = [report["status"] for report in partition_reports] + [check["status"] for check in top_checks]
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
    timestamp_starts = [report.get("observed_timestamp_start") for report in partition_reports if report.get("observed_timestamp_start")]
    timestamp_ends = [report.get("observed_timestamp_end") for report in partition_reports if report.get("observed_timestamp_end")]
    report_path = report_dir / f"feature_quality_{run_id}.json"
    result = {
        "monitoring_run_timestamp": run_time.isoformat(),
        "monitoring_timestamp": run_time.isoformat(),
        "monitoring_run_id": run_id,
        "monitoring_type": "feature_data_quality",
        "scope": "historical_batch",
        "real_time_monitoring": False,
        "model_provenance": None,
        "data_provenance": {"feature_dir": str(feature_dir),
                            "partitions": [report.get("source_partition") for report in partition_reports
                                           if report.get("source_partition")]},
        "status": overall,
        "feature_dir": str(feature_dir),
        "data_range": {"start": min(timestamp_starts) if timestamp_starts else None,
                       "end": max(timestamp_ends) if timestamp_ends else None},
        "partition_count": len(paths_by_period),
        "partition_reports": partition_reports,
        "checks": top_checks,
        "report_path": str(report_path),
    }
    _write_json(result, report_path)
    LOGGER.info("Feature quality monitoring finished: %s (%s)", run_id, overall)
    return result


def monitor_forecast_predictions(
    predictions: pd.DataFrame,
    *,
    output_dir: Path | None = None,
    run_timestamp: datetime | pd.Timestamp | None = None,
) -> dict:
    """Validate and persist one forecast batch with model/version provenance.

    The input is the DataFrame returned by ``forecast_next_24_hours``. Valid
    prediction rows are stored as Parquet; every run, including failed runs,
    gets a JSON status report. This records batches only and does not claim
    real-time collection.
    """
    run_time = _run_timestamp(run_timestamp)
    run_id = _run_id(run_time)
    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_MONITORING_DIR
    report_dir = output_dir / "prediction_reports"
    record_dir = output_dir / "prediction_records"
    report_path = report_dir / f"prediction_monitor_{run_id}.json"
    records_path = record_dir / f"predictions_{run_id}.parquet"
    checks = []

    if not isinstance(predictions, pd.DataFrame):
        checks.append(_check("prediction_schema", "FAIL", {"type": type(predictions).__name__},
                             "Pass the forecast service output as a pandas DataFrame."))
        missing_columns = PREDICTION_COLUMNS
        frame = pd.DataFrame()
    else:
        frame = predictions.copy()
        missing_columns = sorted(set(PREDICTION_COLUMNS).difference(frame.columns))
        checks.append(_check(
            "prediction_schema",
            "FAIL" if missing_columns else "PASS",
            {"missing_columns": missing_columns},
            "Required prediction columns are present." if not missing_columns
            else "Provide the service prediction timestamp, zone, count, model, and version columns.",
        ))

    rows = int(len(frame))
    if isinstance(predictions, pd.DataFrame) and not missing_columns:
        batch = frame[PREDICTION_COLUMNS].copy()
        nulls = {column: int(batch[column].isna().sum()) for column in PREDICTION_COLUMNS}
        null_count = sum(nulls.values())
        checks.append(_check(
            "prediction_missing_values",
            "FAIL" if null_count else "PASS",
            {"by_column": nulls},
            "Prediction records contain no null required values." if not null_count
            else "Do not persist forecast records with null required values.",
        ))

        timestamps = pd.to_datetime(batch["forecast_timestamp"], errors="coerce")
        timezone_aware = getattr(getattr(timestamps, "dt", None), "tz", None) is not None
        timestamp_valid = timestamps.notna()
        timestamp_hourly = timestamp_valid & timestamps.eq(timestamps.dt.floor("h"))
        invalid_times = int((~timestamp_valid).sum())
        off_hour = int((timestamp_valid & ~timestamp_hourly).sum())
        time_status = "FAIL" if timezone_aware or invalid_times or off_hour else "PASS"
        checks.append(_check(
            "forecast_timestamp_validity", time_status,
            {"timezone_aware": timezone_aware, "invalid": invalid_times, "off_hour": off_hour},
            "Prediction timestamps are naive hourly values." if time_status == "PASS"
            else "Use valid timezone-naive hourly forecast timestamps.",
        ))

        zones = pd.to_numeric(batch["pickup_zone_id"], errors="coerce")
        zones_valid = zones.notna() & zones.mod(1).eq(0) & zones.gt(0)
        zone_errors = int((~zones_valid).sum())
        checks.append(_check(
            "prediction_zone_ids", "FAIL" if zone_errors else "PASS",
            {"invalid_or_nonpositive": zone_errors},
            "Prediction rows use positive integer zone IDs." if not zone_errors
            else "Use positive integer taxi zone IDs from the forecast service.",
        ))

        counts = pd.to_numeric(batch["predicted_pickup_count"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        invalid_counts = int((~np.isfinite(counts)).sum())
        negative_counts = int((np.isfinite(counts) & (counts < 0)).sum())
        count_status = "FAIL" if invalid_counts or negative_counts else "PASS"
        checks.append(_check(
            "prediction_count_validity", count_status,
            {"non_finite": invalid_counts, "negative": negative_counts},
            "Predicted pickup counts are finite and nonnegative." if count_status == "PASS"
            else "Do not record non-finite or negative pickup predictions.",
        ))

        metadata_valid = batch["model_name"].astype("string").str.strip().ne("") & batch["model_version"].astype("string").str.strip().ne("")
        metadata_errors = int((~metadata_valid.fillna(False)).sum())
        checks.append(_check(
            "model_metadata", "FAIL" if metadata_errors else "PASS",
            {"missing_model_metadata": metadata_errors},
            "Each prediction row records its model name and version." if not metadata_errors
            else "Provide a model name and version for every prediction row.",
        ))

        normalized_zones = zones.where(zones_valid).astype("Int64")
        key_data = pd.DataFrame({
            "forecast_timestamp": timestamps,
            "pickup_zone_id": normalized_zones,
            "model_name": batch["model_name"],
            "model_version": batch["model_version"],
        })
        duplicate_count = int(key_data.duplicated(
            ["forecast_timestamp", "pickup_zone_id", "model_name", "model_version"], keep=False
        ).sum())
        checks.append(_check(
            "duplicate_prediction_records", "FAIL" if duplicate_count else "PASS",
            {"duplicate_records": duplicate_count},
            "No duplicate timestamp-zone-model prediction records were found." if not duplicate_count
            else "Remove duplicate timestamp/zone/model/version prediction rows before storing.",
        ))
    elif isinstance(predictions, pd.DataFrame):
        checks.append(_check(
            "prediction_validation", "FAIL", {"missing_columns": missing_columns},
            "Remaining prediction checks require all service output columns.",
        ))

    status = _overall_status(checks)
    records_written = None
    if status == "PASS":
        stored = frame[PREDICTION_COLUMNS].copy()
        stored["forecast_timestamp"] = pd.to_datetime(stored["forecast_timestamp"])
        stored["pickup_zone_id"] = pd.to_numeric(stored["pickup_zone_id"]).astype("int64")
        stored["predicted_pickup_count"] = pd.to_numeric(stored["predicted_pickup_count"]).astype("float64")
        stored["model_name"] = stored["model_name"].astype(str)
        stored["model_version"] = stored["model_version"].astype(str)
        stored["monitoring_run_timestamp"] = pd.Timestamp(run_time)
        record_dir.mkdir(parents=True, exist_ok=True)
        stored.to_parquet(records_path, index=False)
        records_written = str(records_path)

    result = {
        "monitoring_run_timestamp": run_time.isoformat(),
        "monitoring_timestamp": run_time.isoformat(),
        "monitoring_run_id": run_id,
        "monitoring_type": "forecast_prediction_batch",
        "scope": "batch_records",
        "real_time_monitoring": False,
        "model_provenance": [
            {"name": name, "version": version} for name, version in sorted({
                (str(name), str(version)) for name, version in
                frame.loc[:, ["model_name", "model_version"]].dropna().itertuples(index=False)
            })
        ] if {"model_name", "model_version"}.issubset(frame.columns) else [],
        "status": status,
        "row_count": rows,
        "model_versions": sorted({
            f"{row.model_name}:{row.model_version}"
            for row in frame.loc[:, ["model_name", "model_version"]].dropna().itertuples(index=False)
        }) if {"model_name", "model_version"}.issubset(frame.columns) else [],
        "checks": checks,
        "records_path": records_written,
        "report_path": str(report_path),
    }
    _write_json(result, report_path)
    LOGGER.info("Prediction batch monitoring finished: %s (%s)", run_id, status)
    return result
