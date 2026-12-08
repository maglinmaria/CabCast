import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monitoring import (
    assess_feature_partition,
    monitor_feature_dataset,
    monitor_forecast_predictions,
    detect_data_drift,
    detect_prediction_drift,
)
from src.processing.feature_engineering import FEATURE_COLUMNS


@pytest.fixture
def valid_january_features():
    hours = pd.date_range("2022-01-01", "2022-02-01", freq="h", inclusive="left")
    frame = pd.DataFrame({
        "pickup_hour": hours,
        "pickup_zone_id": np.ones(len(hours), dtype="int16"),
        "pickup_count": np.zeros(len(hours), dtype="int64"),
        "hour": hours.hour.astype("int8"),
        "day_of_week": hours.dayofweek.astype("int8"),
        "month": hours.month.astype("int8"),
        "is_weekend": hours.dayofweek.isin([5, 6]),
        "is_holiday": False,
        "lag_1h": 0.0,
        "lag_24h": 0.0,
        "lag_168h": 0.0,
        "rolling_24h_mean": 0.0,
        "rolling_168h_mean": 0.0,
    })
    frame.loc[0, "lag_1h"] = np.nan  # Allowed at the beginning of available history.
    return frame[FEATURE_COLUMNS]


def test_assess_feature_partition_accepts_pipeline_history_nulls(valid_january_features):
    report = assess_feature_partition(valid_january_features, 2022, 1, {1})

    assert report["status"] == "WARN"
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["missing_values"]["status"] == "WARN"
    assert checks["missing_hourly_zone_records"]["observed"]["missing_records"] == 0
    assert checks["duplicate_zone_hour_records"]["status"] == "PASS"


@pytest.mark.parametrize("mutation, check_name", [
    ("missing_row", "missing_hourly_zone_records"),
    ("duplicate", "duplicate_zone_hour_records"),
    ("unknown_zone", "taxi_zone_ids"),
    ("negative_count", "pickup_count_validity"),
    ("null_count", "missing_values"),
])
def test_assess_feature_partition_detects_quality_failures(
    valid_january_features, mutation, check_name
):
    frame = valid_january_features.copy()
    if mutation == "missing_row":
        frame = frame.iloc[1:].copy()
    elif mutation == "duplicate":
        frame = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)
    elif mutation == "unknown_zone":
        frame.loc[1, "pickup_zone_id"] = 999
    elif mutation == "negative_count":
        frame.loc[1, "pickup_count"] = -1
    else:
        frame.loc[1, "pickup_count"] = np.nan

    report = assess_feature_partition(frame, 2022, 1, {1})
    checks = {check["name"]: check for check in report["checks"]}
    assert checks[check_name]["status"] == "FAIL"
    assert report["status"] == "FAIL"


def test_feature_dataset_monitor_writes_historical_json_report(tmp_path, valid_january_features):
    partition = tmp_path / "features" / "year=2022" / "month=01" / "part-00000.parquet"
    partition.parent.mkdir(parents=True)
    valid_january_features.to_parquet(partition, index=False)
    report_dir = tmp_path / "reports"

    report = monitor_feature_dataset(
        partition.parents[2], report_dir=report_dir, valid_zone_ids={1},
        expected_periods=[(2022, 1)], run_timestamp="2026-12-05T12:00:00Z",
    )

    saved = json.loads(Path(report["report_path"]).read_text())
    assert report["status"] == "WARN"
    assert report["scope"] == "historical_batch"
    assert report["real_time_monitoring"] is False
    assert report["monitoring_run_timestamp"] == "2026-12-05T12:00:00+00:00"
    assert saved["monitoring_run_id"] == report["monitoring_run_id"]


def test_prediction_monitor_persists_records_and_report(tmp_path):
    predictions = pd.DataFrame({
        "forecast_timestamp": pd.to_datetime(["2022-12-01 00:00", "2022-12-01 01:00"]),
        "pickup_zone_id": [1, 2],
        "predicted_pickup_count": [2.5, 0.0],
        "model_name": ["CabCast_Demand_Forecaster"] * 2,
        "model_version": ["1"] * 2,
    })

    report = monitor_forecast_predictions(
        predictions, output_dir=tmp_path, run_timestamp="2026-12-05T12:00:00Z"
    )

    assert report["status"] == "PASS"
    assert report["real_time_monitoring"] is False
    assert report["model_versions"] == ["CabCast_Demand_Forecaster:1"]
    stored = pd.read_parquet(report["records_path"])
    assert list(stored["pickup_zone_id"]) == [1, 2]
    assert list(stored["predicted_pickup_count"]) == [2.5, 0.0]
    assert stored["monitoring_run_timestamp"].notna().all()
    assert json.loads(Path(report["report_path"]).read_text())["status"] == "PASS"


def test_prediction_monitor_reports_invalid_prediction_without_storing_rows(tmp_path):
    predictions = pd.DataFrame({
        "forecast_timestamp": ["2022-12-01 00:00"],
        "pickup_zone_id": [1],
        "predicted_pickup_count": [-1.0],
        "model_name": ["CabCast_Demand_Forecaster"],
        "model_version": ["1"],
    })

    report = monitor_forecast_predictions(predictions, output_dir=tmp_path)

    assert report["status"] == "FAIL"
    assert report["records_path"] is None
    assert Path(report["report_path"]).is_file()


def test_quality_monitor_then_feature_drift_integration(tmp_path, valid_january_features):
    partition = tmp_path / "features" / "year=2022" / "month=01" / "part-00000.parquet"
    partition.parent.mkdir(parents=True)
    valid_january_features.to_parquet(partition, index=False)
    quality = monitor_feature_dataset(
        partition.parents[2], report_dir=tmp_path / "quality", valid_zone_ids={1},
        expected_periods=[(2022, 1)],
    )
    comparison = valid_january_features.copy()
    comparison["lag_168h"] = 100.0
    drift = detect_data_drift(
        valid_january_features.dropna(subset=["lag_168h"]), comparison,
        report_dir=tmp_path / "drift",
    )

    assert quality["status"] == "WARN"  # Pipeline startup-history null.
    assert quality["monitoring_run_id"]
    assert drift["status"] == drift["drift_status"] == "DRIFT"
    assert "lag_168h" in drift["affected_features"]
    assert Path(quality["report_path"]).is_file()
    assert Path(drift["report_path"]).is_file()


def test_prediction_logging_then_prediction_drift_integration(tmp_path):
    def batch(start, values):
        return pd.DataFrame({
            "forecast_timestamp": pd.date_range(start, periods=len(values), freq="h"),
            "pickup_zone_id": [132] * len(values),
            "predicted_pickup_count": values,
            "model_name": ["CabCast_Demand_Forecaster"] * len(values),
            "model_version": ["1"] * len(values),
        })

    output_dir = tmp_path / "monitoring"
    reference_log = monitor_forecast_predictions(batch("2022-12-01", [1.0] * 25), output_dir=output_dir)
    comparison_log = monitor_forecast_predictions(batch("2022-12-02", [50.0] * 25), output_dir=output_dir)
    reference_records = pd.read_parquet(reference_log["records_path"])
    comparison_records = pd.read_parquet(comparison_log["records_path"])
    drift = detect_prediction_drift(
        reference_records, comparison_records, report_dir=tmp_path / "drift",
    )

    assert reference_log["status"] == comparison_log["status"] == "PASS"
    assert reference_log["model_provenance"] == [{"name": "CabCast_Demand_Forecaster", "version": "1"}]
    assert drift["drift_status"] == "DRIFT"
    assert drift["model_provenance"]["reference"] == reference_log["model_provenance"]
    assert Path(drift["report_path"]).is_file()
