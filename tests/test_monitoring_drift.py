import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring import detect_data_drift, detect_prediction_drift
from src.processing.feature_engineering import FEATURE_COLUMNS


def _features(seed=12, size=400):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2022-01-01", periods=size, freq="h")
    frame = pd.DataFrame({
        "pickup_hour": hours,
        "pickup_zone_id": rng.choice([1, 2, 3], size=size),
        "pickup_count": rng.poisson(12, size=size),
        "hour": hours.hour,
        "day_of_week": hours.dayofweek,
        "month": hours.month,
        "is_weekend": hours.dayofweek.isin([5, 6]),
        "is_holiday": False,
        "lag_1h": rng.normal(10, 2, size),
        "lag_24h": rng.normal(10, 2, size),
        "lag_168h": rng.normal(10, 2, size),
        "rolling_24h_mean": rng.normal(10, 2, size),
        "rolling_168h_mean": rng.normal(10, 2, size),
    })
    return frame[FEATURE_COLUMNS]


def test_data_drift_reports_stable_distribution():
    reference = _features()
    report = detect_data_drift(reference, reference.copy(), report_dir=None)

    assert report["drift_status"] == "STABLE"
    assert not report["drift_detected"]
    assert {"lag_1h", "lag_24h", "lag_168h", "rolling_24h_mean", "rolling_168h_mean"}.issubset(report["features_checked"])
    assert report["model_performance_degradation_confirmed"] is False
    assert report["comparison_periods"]["reference"] is not None


def test_data_drift_detects_shifted_demand_features():
    reference = _features()
    comparison = _features()
    comparison["lag_168h"] = comparison["lag_168h"] + 100
    comparison["rolling_24h_mean"] = comparison["rolling_24h_mean"] + 100

    report = detect_data_drift(reference, comparison, report_dir=None)

    assert report["drift_status"] == "DRIFT"
    assert "lag_168h" in report["affected_features"]
    assert "rolling_24h_mean" in report["affected_features"]


def test_data_drift_reports_missing_comparison_data():
    report = detect_data_drift(_features(), pd.DataFrame(), report_dir=None)

    assert report["drift_status"] == "INSUFFICIENT_DATA"
    assert not report["drift_detected"]
    assert "lag_168h" in report["missing_features"]


def test_prediction_drift_and_report_generation(tmp_path):
    reference = pd.DataFrame({
        "forecast_timestamp": pd.date_range("2022-10-01", periods=100, freq="h"),
        "predicted_pickup_count": np.random.default_rng(2).normal(10, 1, 100).clip(0),
    })
    comparison = reference.copy()
    comparison["forecast_timestamp"] = pd.date_range("2022-10-08", periods=100, freq="h")
    comparison["predicted_pickup_count"] += 50

    report = detect_prediction_drift(
        reference, comparison, report_dir=tmp_path,
        run_timestamp="2026-12-05T12:00:00Z",
    )

    assert report["drift_status"] == "DRIFT"
    assert report["affected_features"] == ["predicted_pickup_count"]
    assert report["comparison_periods"]["comparison"]["start"].startswith("2022-10-08")
    assert report["monitoring_timestamp"] == "2026-12-05T12:00:00+00:00"
    assert Path(report["report_path"]).is_file()
    assert json.loads(Path(report["report_path"]).read_text())["drift_status"] == "DRIFT"


def test_prediction_drift_reports_missing_batches():
    report = detect_prediction_drift(pd.DataFrame(), pd.DataFrame(), report_dir=None)
    assert report["drift_status"] == "INSUFFICIENT_DATA"
    assert report["missing_features"] == ["predicted_pickup_count"]
