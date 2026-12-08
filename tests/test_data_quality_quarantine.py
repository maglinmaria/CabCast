"""Tests for Data Quality Guard & Quarantine across files, trips, and features."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.dashboard.data_quality_page import summarize_quarantine_history
from src.monitoring.__main__ import main as monitoring_cli
from src.monitoring.quarantine import (
    guard_data_file,
    load_quarantine_history,
    load_quarantined_records,
    validate_and_quarantine_feature_frame,
    validate_and_quarantine_trip_frame,
)
from src.processing.feature_engineering import FEATURE_COLUMNS
from src.processing.silver_transform import transform_month


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_corrupt_and_missing_schema_files_are_quarantined_without_modifying_source(tmp_path):
    qdir = tmp_path / "quarantine"

    bad_parquet = tmp_path / "corrupt.parquet"
    bad_parquet.write_bytes(b"NOT_A_PARQUET_FILE")
    before_hash = _sha256(bad_parquet)

    accepted, audit = guard_data_file(bad_parquet, quarantine_dir=qdir)
    assert accepted.empty
    assert audit["validation_status"] == "QUARANTINED_FILE"
    assert audit["source_preserved"] is True
    assert "invalid_parquet_header" in audit["rejection_reason_counts"]
    assert Path(audit["quarantined_file_path"]).is_file()
    assert _sha256(bad_parquet) == before_hash

    missing_schema = tmp_path / "missing_cols.parquet"
    pd.DataFrame({"tpep_pickup_datetime": ["2022-01-01 00:00"], "PULocationID": [132]}).to_parquet(
        missing_schema, index=False,
    )
    schema_hash = _sha256(missing_schema)

    accepted2, audit2 = guard_data_file(missing_schema, dataset_layer="bronze_trip", quarantine_dir=qdir)
    assert accepted2.empty
    assert audit2["validation_status"] == "QUARANTINED_FILE"
    assert audit2["schema_valid"] is False
    assert "fare_amount" in audit2["missing_columns"]
    assert Path(audit2["quarantined_file_path"]).is_file()
    assert _sha256(missing_schema) == schema_hash


def test_trip_guard_quarantines_invalid_and_duplicate_records_with_reasons(tmp_path):
    qdir = tmp_path / "quarantine"
    frame = pd.DataFrame({
        "tpep_pickup_datetime": [
            "2022-01-05 10:00:00",  # valid
            "2022-01-05 10:00:00",  # exact duplicate
            "bad-timestamp",        # invalid timestamp
            "2022-01-05 10:00:00",  # unknown zone + negative fare
            "2022-02-01 01:00:00",  # unexpected period + >6 passengers
        ],
        "tpep_dropoff_datetime": [
            "2022-01-05 10:20:00",
            "2022-01-05 10:20:00",
            "2022-01-05 10:20:00",
            "2022-01-05 10:15:00",
            "2022-02-01 01:15:00",
        ],
        "PULocationID": [132, 132, 132, 999, 132],
        "DOLocationID": [161, 161, 161, 161, 161],
        "passenger_count": [2, 2, 1, 1, 9],
        "trip_distance": [3.0, 3.0, 1.0, 2.0, 2.0],
        "fare_amount": [12.0, 12.0, 8.0, -5.0, 10.0],
        "total_amount": [15.0, 15.0, 10.0, 10.0, 12.0],
        "extra_unexpected_col": ["a", "b", "c", "d", "e"],
    })

    accepted, audit = validate_and_quarantine_trip_frame(
        frame,
        source_name="yellow_tripdata_2022-01.parquet",
        quarantine_dir=qdir,
        valid_zone_ids={132, 161},
        expected_period=(2022, 1),
    )

    assert len(accepted) == 1
    assert audit["validation_status"] == "QUARANTINED_RECORDS"
    assert audit["accepted_records"] == 1
    assert audit["rejected_records"] == 4
    assert audit["unexpected_columns"] == ["extra_unexpected_col"]
    assert audit["rejection_reason_counts"]["duplicate_record"] == 1
    assert audit["rejection_reason_counts"]["invalid_timestamp"] == 1
    assert audit["rejection_reason_counts"]["invalid_zone_id"] == 1
    assert audit["rejection_reason_counts"]["invalid_fare_amount"] == 1
    assert audit["rejection_reason_counts"]["unexpected_period_timestamp"] == 1
    assert audit["rejection_reason_counts"]["invalid_passenger_count"] == 1

    quarantined = load_quarantined_records(audit["quarantined_records_path"])
    assert len(quarantined) == 4
    assert set(quarantined["source_row_index"]) == {1, 2, 3, 4}
    assert "duplicate_record" in quarantined["rejection_reasons"].tolist()


def test_feature_guard_and_silver_pipeline_integration(tmp_path):
    qdir = tmp_path / "quarantine"
    hours = pd.to_datetime(["2022-01-01 00:00", "2022-01-01 00:00", "2022-01-01 01:30"])
    feat = pd.DataFrame({
        "pickup_hour": hours,
        "pickup_zone_id": [132, 132, 999],
        "pickup_count": [5, 5, -2],
        "hour": [0, 0, 1],
        "day_of_week": [5, 5, 5],
        "month": [1, 1, 1],
        "is_weekend": [True, True, True],
        "is_holiday": [False, False, False],
        "lag_1h": [None, None, 1.0],
        "lag_24h": [1.0, 1.0, 1.0],
        "lag_168h": [1.0, 1.0, 1.0],
        "rolling_24h_mean": [1.0, 1.0, 1.0],
        "rolling_168h_mean": [1.0, 1.0, 1.0],
    })[FEATURE_COLUMNS]

    accepted_feat, feat_audit = validate_and_quarantine_feature_frame(
        feat, quarantine_dir=qdir, valid_zone_ids={132}, expected_period=(2022, 1),
    )
    assert len(accepted_feat) == 1
    assert feat_audit["rejected_records"] == 2
    assert feat_audit["rejection_reason_counts"]["duplicate_zone_hour_key"] == 1
    assert feat_audit["rejection_reason_counts"]["off_hour_timestamp"] == 1
    assert feat_audit["rejection_reason_counts"]["invalid_zone_id"] == 1
    assert feat_audit["rejection_reason_counts"]["invalid_pickup_count"] == 1

    bronze_path = tmp_path / "yellow_tripdata_2022-01.parquet"
    silver_path = tmp_path / "silver" / "yellow_tripdata_2022-01.parquet"
    pd.DataFrame({
        "tpep_pickup_datetime": ["2022-01-01 10:00:00", "2022-01-01 10:00:00"],
        "tpep_dropoff_datetime": ["2022-01-01 10:15:00", "2022-01-01 09:00:00"],
        "PULocationID": [132, 132],
        "DOLocationID": [161, 161],
        "passenger_count": [1, 1],
        "trip_distance": [2.0, 2.0],
        "fare_amount": [10.0, 10.0],
        "total_amount": [12.0, 12.0],
    }).to_parquet(bronze_path, index=False)

    summary = transform_month(bronze_path, silver_path, quarantine_dir=qdir, valid_zone_ids={132, 161})
    assert summary["output_rows"] == 1
    assert summary["rejected_rows"] == 1
    assert summary["quarantine_status"] == "QUARANTINED_RECORDS"

    exit_code = monitoring_cli([
        "data-guard", "--input", str(bronze_path), "--layer", "bronze_trip", "--quarantine-dir", str(qdir),
    ])
    assert exit_code == 0

    history = load_quarantine_history(qdir)
    dash_summary = summarize_quarantine_history(history)
    assert dash_summary["total_runs"] >= 3
    assert dash_summary["rejected_records"] >= 4
