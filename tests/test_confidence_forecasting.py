"""Tests for Confidence-Aware Forecasting (Mondrian CQR, service, API, Forecast Studio)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api
from src.dashboard.forecast_studio import (
    build_forecast_request,
    forecast_csv,
    parse_forecast_response,
    summarize_forecast,
)
from src.models.forecast_service import forecast_next_24_hours, validate_forecast_results
from src.models.model_loader import RegisteredDemandModel
from src.models.train import FEATURE_COLUMNS, MODEL_FEATURES
from src.models.uncertainty import (
    UncertaintyModelBundle,
    apply_cqr_calibration,
    calibrate_cqr_scores,
    evaluate_interval_metrics,
    load_uncertainty_bundle,
    predict_uncertainty_intervals,
)


class _ConstBooster:
    def __init__(self, value: float):
        self.value = float(value)

    def feature_name(self):
        return list(MODEL_FEATURES)

    def predict(self, features):
        return np.full(len(features), self.value, dtype="float64")


def _write_history(feature_dir: Path, origin: pd.Timestamp, zones=(1, 2)):
    rows = []
    for ts in pd.date_range(origin - pd.Timedelta(hours=168), origin, freq="h"):
        for zone in zones:
            rows.append({
                "pickup_hour": ts,
                "pickup_zone_id": np.int16(zone),
                "pickup_count": np.int64(10),
                "day_of_week": np.int8(ts.dayofweek),
                "month": np.int8(ts.month),
                "is_weekend": ts.dayofweek in (5, 6),
                "is_holiday": False,
                "lag_1h": 10.0,
                "lag_24h": 10.0,
                "lag_168h": 10.0,
                "rolling_24h_mean": 10.0,
                "rolling_168h_mean": 10.0,
            })
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    path = feature_dir / f"year={origin.year}" / f"month={origin.month:02d}" / "part-00000.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def test_cqr_calibration_achieves_target_finite_sample_coverage():
    rng = np.random.default_rng(7)
    n = 600
    raw_low = np.concatenate([np.zeros(200), np.full(200, 8.0), np.full(200, 30.0)])
    raw_high = np.concatenate([np.full(200, 2.0), np.full(200, 14.0), np.full(200, 45.0)])
    noise = rng.normal(0.0, scale=np.concatenate([np.full(200, 0.5), np.full(200, 4.0), np.full(200, 10.0)]))
    y_true = np.maximum(0.0, 0.5 * (raw_low + raw_high) + noise)
    horizons = np.tile(np.arange(1, 25), n // 24)

    cal = calibrate_cqr_scores(y_true, raw_low, raw_high, horizons, confidence_level=0.80)
    assert set(cal["q_cal_by_tier"]) == {"low", "moderate", "high"}
    assert cal["calibration_rows"] == n

    low_cal, high_cal = apply_cqr_calibration(
        raw_low, raw_high, horizons, cal, expected_predictions=0.5 * (raw_low + raw_high),
    )
    assert np.all(low_cal >= 0.0)
    assert np.all(low_cal <= high_cal)

    metrics = evaluate_interval_metrics(y_true, low_cal, high_cal, confidence_level=0.80)
    assert metrics["n"] == n
    assert metrics["empirical_coverage"] >= 0.78
    assert metrics["mean_width"] > 0.0
    assert metrics["mean_winkler_score"] >= metrics["mean_width"]


def test_uncertainty_loader_rejects_test_set_calibration_leakage(tmp_path):
    import lightgbm as lgb

    X = pd.DataFrame({col: [1.0, 2.0] for col in MODEL_FEATURES})
    y = np.array([1.0, 2.0])
    ds = lgb.Dataset(X, label=y)
    booster = lgb.train({"objective": "quantile", "alpha": 0.1, "verbosity": -1}, ds, num_boost_round=2)
    booster.save_model(str(tmp_path / "lightgbm_quantile_lower.txt"))
    booster.save_model(str(tmp_path / "lightgbm_quantile_upper.txt"))
    (tmp_path / "conformal_calibration.json").write_text(
        json.dumps({"protocol": {"final_test_accessed": True}, "q_cal_global": 0.0}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="final_test_accessed is False"):
        load_uncertainty_bundle(tmp_path)


def test_forecast_service_with_uncertainty_returns_valid_bracketing_bounds(tmp_path):
    origin = pd.Timestamp("2022-01-08 23:00")
    _write_history(tmp_path, origin, zones=(1, 2))
    model = RegisteredDemandModel(
        booster=_ConstBooster(12.0),
        name="CabCast_Demand_Forecaster",
        version="1",
        run_id="run-1",
        uri="models:/CabCast_Demand_Forecaster/1",
        metadata={},
        valid_zone_ids=frozenset({1, 2}),
    )
    bundle = UncertaintyModelBundle(
        lower_booster=_ConstBooster(7.0),
        upper_booster=_ConstBooster(18.0),
        calibration={
            "method": "Mondrian CQR",
            "confidence_level": 0.80,
            "scale_floor": 1.0,
            "q_cal_global": 0.1,
            "q_cal_by_tier": {"low": 0.0, "moderate": 0.1, "high": 0.1},
            "protocol": {
                "calibration_period": "2021-07 through 2021-09",
                "evaluation_period": "2021-10 through 2021-12",
                "final_test_accessed": False,
            },
            "evaluation_2021_q4": {
                "serving_interval": {"empirical_coverage": 0.89, "mean_width": 10.5},
            },
        },
        uncertainty_dir=tmp_path,
    )

    result = forecast_next_24_hours(
        origin, [1, 2], feature_dir=tmp_path, model=model,
        include_uncertainty=True, uncertainty_bundle=bundle,
    )
    assert {"predicted_lower", "predicted_upper", "confidence_level"}.issubset(result.columns)
    assert np.all(result["predicted_lower"] >= 0.0)
    assert np.all(result["predicted_lower"] <= result["predicted_pickup_count"])
    assert np.all(result["predicted_pickup_count"] <= result["predicted_upper"])
    assert result.attrs["uncertainty_metadata"]["evaluated_coverage"] == pytest.approx(0.89)

    bad = result.copy()
    bad.loc[0, "predicted_lower"] = bad.loc[0, "predicted_pickup_count"] + 5.0
    with pytest.raises(ValueError, match="must bracket"):
        validate_forecast_results(bad, expected_rows=len(bad))


def test_api_and_forecast_studio_handle_uncertainty_payload(monkeypatch):
    def fake_forecast(origin_timestamp, zone_ids, include_uncertainty=False):
        rows = []
        for step in range(1, 25):
            ts = pd.Timestamp(origin_timestamp) + pd.Timedelta(hours=step)
            for zone in zone_ids:
                row = {
                    "forecast_timestamp": ts,
                    "pickup_zone_id": zone,
                    "predicted_pickup_count": 10.0,
                    "model_name": "CabCast_Demand_Forecaster",
                    "model_version": "1",
                }
                if include_uncertainty:
                    row["predicted_lower"] = 6.0
                    row["predicted_upper"] = 16.0
                    row["confidence_level"] = 0.80
                rows.append(row)
        df = pd.DataFrame(rows)
        if include_uncertainty:
            df.attrs["uncertainty_metadata"] = {
                "method": "Mondrian CQR",
                "confidence_level": 0.80,
                "calibration_period": "2021-07 through 2021-09",
                "evaluation_period": "2021-10 through 2021-12",
                "evaluated_coverage": 0.894,
                "evaluated_mean_width": 10.57,
            }
        return df

    monkeypatch.setattr(api, "forecast_next_24_hours", fake_forecast)
    with TestClient(api.create_app()) as client:
        resp = client.post(
            "/forecast",
            json={
                "origin_timestamp": "2022-12-31T23:00:00",
                "zone_ids": [132],
                "include_uncertainty": True,
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["uncertainty"]["confidence_level"] == 0.80
    assert body["predictions"][0]["predicted_lower"] == 6.0
    assert body["predictions"][0]["predicted_upper"] == 16.0

    req = build_forecast_request(
        "2022-12-31", [132], valid_zone_ids=[132],
        available_periods=((2022, 12),), include_uncertainty=True,
    )
    assert req["include_uncertainty"] is True

    parsed = parse_forecast_response(
        body, request_origin="2022-12-31T23:00:00", requested_zone_ids=[132],
    )
    summary = summarize_forecast(
        parsed,
        origin_timestamp="2022-12-31T23:00:00",
        zone_records=[{"LocationID": 132, "Borough": "Queens", "Zone": "JFK Airport"}],
    )
    assert summary["has_uncertainty"] is True
    assert summary["total_lower_pickups"] == pytest.approx(144.0)
    assert summary["total_upper_pickups"] == pytest.approx(384.0)
    assert {"combined_lower", "combined_upper"}.issubset(summary["hourly"].columns)

    csv_text = forecast_csv(
        parsed, [{"LocationID": 132, "Borough": "Queens", "Zone": "JFK Airport"}],
    )
    assert "Lower bound" in csv_text and "Upper bound" in csv_text


def test_real_registered_model_and_cqr_bundle_serve_uncertainty_forecasts(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    registry_db = project_root / "output" / "mlflow.db"
    december = project_root / "data" / "features" / "year=2022" / "month=12" / "part-00000.parquet"
    cal_file = project_root / "output" / "models" / "uncertainty" / "conformal_calibration.json"
    if not all(p.is_file() for p in (registry_db, december, cal_file)):
        pytest.skip("Local Registry, 2022 features, or uncertainty artifacts unavailable")
    pytest.importorskip("mlflow")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with TestClient(api.create_app()) as client:
        resp = client.post(
            "/forecast",
            json={
                "origin_timestamp": "2022-12-31T23:00:00",
                "zone_ids": [132, 161],
                "include_uncertainty": True,
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["predictions"]) == 48
    assert body["uncertainty"]["confidence_level"] == pytest.approx(0.80)
    for row in body["predictions"]:
        assert 0.0 <= row["predicted_lower"] <= row["predicted_pickup_count"] <= row["predicted_upper"]
