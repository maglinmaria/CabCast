from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api
from src.models.forecast_service import (
    InsufficientHistoryError,
    InvalidForecastRequest,
)


def _service_result(zone_ids=(132, 161)):
    rows = []
    for hour in range(24):
        timestamp = pd.Timestamp("2023-01-01") + pd.Timedelta(hours=hour)
        for zone in zone_ids:
            rows.append({
                "forecast_timestamp": timestamp,
                "pickup_zone_id": zone,
                "predicted_pickup_count": float(hour + zone / 1000),
                "model_name": "CabCast_Demand_Forecaster",
                "model_version": "1",
            })
    return pd.DataFrame(rows)


def test_forecast_returns_hourly_predictions_and_calls_existing_service(monkeypatch):
    calls = {}

    def fake_forecast(origin_timestamp, zone_ids):
        calls["origin_timestamp"] = origin_timestamp
        calls["zone_ids"] = zone_ids
        return _service_result(zone_ids)

    monkeypatch.setattr(api, "forecast_next_24_hours", fake_forecast)
    with TestClient(api.create_app()) as client:
        response = client.post(
            "/forecast",
            json={"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132, 161]},
        )

    assert response.status_code == 200
    body = response.json()
    assert calls == {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132, 161]}
    assert body["origin_timestamp"] == "2022-12-31T23:00:00"
    assert body["model_name"] == "CabCast_Demand_Forecaster"
    assert body["model_version"] == "1"
    assert len(body["predictions"]) == 48
    assert body["predictions"][0] == {
        "forecast_timestamp": "2023-01-01T00:00:00",
        "pickup_zone_id": 132,
        "predicted_pickup_count": 0.132,
    }


@pytest.mark.parametrize(
    ("payload", "error_field"),
    [
        ({"origin_timestamp": "12/31/2022 11 PM", "zone_ids": [132]}, "origin_timestamp"),
        ({"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": []}, "zone_ids"),
        ({"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132, 132]}, "zone_ids"),
        ({"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": ["132"]}, "zone_ids"),
        ({"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [0]}, "zone_ids"),
        ({"zone_ids": [132]}, "origin_timestamp"),
    ],
)
def test_malformed_forecast_requests_return_sanitized_422(payload, error_field):
    with TestClient(api.create_app()) as client:
        response = client.post("/forecast", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert body["detail"] == "Invalid request"
    assert any(
        issue["field"] == error_field or issue["field"].startswith(f"{error_field}.")
        for issue in body["errors"]
    )


@pytest.mark.parametrize(
    ("origin", "expected_detail"),
    [
        ("2022-12-31T22:00:00", "23:00"),
        ("2022-12-31T23:00:00Z", "timezone-naive"),
    ],
)
def test_origin_contract_failures_return_422_without_loading_model(origin, expected_detail):
    with TestClient(api.create_app()) as client:
        response = client.post("/forecast", json={"origin_timestamp": origin, "zone_ids": [132]})

    assert response.status_code == 422
    assert expected_detail in response.json()["detail"]


def test_unknown_zone_request_returns_422(monkeypatch):
    def reject_unknown_zone(*args, **kwargs):
        raise InvalidForecastRequest("Unknown taxi zone ID(s) outside the training zone lookup: [999]")

    monkeypatch.setattr(api, "forecast_next_24_hours", reject_unknown_zone)
    with TestClient(api.create_app()) as client:
        response = client.post(
            "/forecast",
            json={"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [999]},
        )

    assert response.status_code == 422
    assert "Unknown taxi zone ID" in response.json()["detail"]


def test_insufficient_history_returns_actionable_safe_503(monkeypatch):
    def no_history(*args, **kwargs):
        raise InsufficientHistoryError("Missing rows under C:/private/data/features/2023")

    monkeypatch.setattr(api, "forecast_next_24_hours", no_history)
    with TestClient(api.create_app()) as client:
        response = client.post(
            "/forecast",
            json={"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132]},
        )

    assert response.status_code == 503
    assert "restore the required feature partitions" in response.json()["detail"]
    assert "C:/private" not in response.text


def test_model_loading_failure_returns_safe_503(monkeypatch):
    import src.models.forecast_service as service

    def model_unavailable():
        raise RuntimeError("Registry sqlite:///private/path is unavailable")

    monkeypatch.setattr(service, "load_registered_model", model_unavailable)
    with TestClient(api.create_app()) as client:
        response = client.post(
            "/forecast",
            json={"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132]},
        )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Registered model version 1 or its taxi zone reference data is unavailable."
    }
    assert "private" not in response.text


def test_unexpected_service_error_returns_safe_500(monkeypatch):
    def fail_unexpectedly(*args, **kwargs):
        raise RuntimeError("sensitive stack details")

    monkeypatch.setattr(api, "forecast_next_24_hours", fail_unexpectedly)
    with TestClient(api.create_app(), raise_server_exceptions=False) as client:
        response = client.post(
            "/forecast",
            json={"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132]},
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "sensitive stack" not in response.text


def test_forecast_endpoint_integrates_with_registered_model_and_2022_history(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    registry_db = project_root / "output" / "mlflow.db"
    december = project_root / "data" / "features" / "year=2022" / "month=12" / "part-00000.parquet"
    if not all(path.is_file() for path in (registry_db, december)):
        pytest.skip("Local Registry or 2022 feature partitions are not available")
    pytest.importorskip("mlflow")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with TestClient(api.create_app()) as client:
        response = client.post(
            "/forecast",
            json={"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132, 161]},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_name"] == "CabCast_Demand_Forecaster"
    assert body["model_version"] == "1"
    assert len(body["predictions"]) == 48
    assert body["predictions"][0]["forecast_timestamp"] == "2023-01-01T00:00:00"
    assert body["predictions"][-1]["forecast_timestamp"] == "2023-01-01T23:00:00"
    assert all(row["predicted_pickup_count"] >= 0 for row in body["predictions"])
