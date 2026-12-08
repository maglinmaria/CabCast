from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.forecast_service import (
    InsufficientHistoryError,
    forecast_next_24_hours,
    generate_forecast_timestamps,
    validate_origin_timestamp,
)
from src.models.model_loader import RegisteredDemandModel
from src.models.train import FEATURE_COLUMNS


def _write_history(feature_dir: Path, origin: pd.Timestamp, zones=(1, 2)):
    rows = []
    required_times = pd.date_range(origin - pd.Timedelta(hours=168), origin, freq="h")
    for timestamp in required_times:
        for zone in zones:
            rows.append({
                "pickup_hour": timestamp,
                "pickup_zone_id": np.int16(zone),
                "pickup_count": np.int64(4 if timestamp == origin else 3),
                "day_of_week": np.int8(timestamp.dayofweek),
                "month": np.int8(timestamp.month),
                "is_weekend": timestamp.dayofweek in (5, 6),
                "is_holiday": False,
                "lag_1h": 3.0,
                "lag_24h": 3.0,
                "lag_168h": 3.0,
                "rolling_24h_mean": 3.0,
                "rolling_168h_mean": 3.0,
            })
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    path = feature_dir / f"year={origin.year}" / f"month={origin.month:02d}" / "part-00000.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


class FakeBooster:
    def predict(self, features):
        assert len(features) % 24 == 0
        zone_count = len(features) // 24
        assert features["horizon"].tolist() == np.repeat(np.arange(1, 25), zone_count).tolist()
        assert features["target_lag_168h"].tolist() == [3.0] * len(features)
        return np.arange(len(features), dtype=float) - 2.0


def _model(zones=frozenset({1, 2})):
    return RegisteredDemandModel(
        booster=FakeBooster(),
        name="CabCast_Demand_Forecaster",
        version="1",
        run_id="registered-run",
        uri="models:/CabCast_Demand_Forecaster/1",
        metadata={"source_run_id": "93ab2e0a522949c892af67ebf8315098"},
        valid_zone_ids=zones,
    )


def test_generates_24_hourly_timestamps_from_model_origin():
    origin = validate_origin_timestamp("2022-01-08 23:00:00")
    targets = generate_forecast_timestamps(origin)
    assert len(targets) == 24
    assert targets[0] == pd.Timestamp("2022-01-09 00:00:00")
    assert targets[-1] == pd.Timestamp("2022-01-09 23:00:00")
    assert all((right - left) == pd.Timedelta(hours=1) for left, right in zip(targets, targets[1:]))

    with pytest.raises(ValueError, match="trained for daily origins"):
        generate_forecast_timestamps("2022-01-08 22:00")
    with pytest.raises(ValueError, match="timezone-naive"):
        generate_forecast_timestamps("2022-01-08T23:00:00Z")


def test_validates_zone_ids_and_rejects_invalid_requests(tmp_path):
    origin = pd.Timestamp("2022-01-08 23:00")
    _write_history(tmp_path, origin)
    with pytest.raises(ValueError, match="Unknown taxi zone ID"):
        forecast_next_24_hours(origin, [999], feature_dir=tmp_path, model=_model())
    with pytest.raises(TypeError, match="must be integers"):
        forecast_next_24_hours(origin, [1.0], feature_dir=tmp_path, model=_model())
    with pytest.raises(ValueError, match="must be unique"):
        forecast_next_24_hours(origin, [1, 1], feature_dir=tmp_path, model=_model())


def test_returns_structured_zone_hour_predictions_with_model_metadata(tmp_path):
    origin = pd.Timestamp("2022-01-08 23:00")
    _write_history(tmp_path, origin, zones=(1, 2))
    result = forecast_next_24_hours(origin, [1, 2], feature_dir=tmp_path, model=_model())

    assert list(result.columns) == [
        "forecast_timestamp", "pickup_zone_id", "predicted_pickup_count",
        "model_name", "model_version",
    ]
    assert len(result) == 48
    assert result["forecast_timestamp"].tolist() == [
        timestamp for timestamp in generate_forecast_timestamps(origin) for _ in (1, 2)
    ]
    assert result["pickup_zone_id"].tolist() == [1, 2] * 24
    assert result["model_name"].eq("CabCast_Demand_Forecaster").all()
    assert result["model_version"].eq("1").all()
    assert result["predicted_pickup_count"].tolist()[:3] == [0.0, 0.0, 0.0]
    assert np.isfinite(result["predicted_pickup_count"]).all()
    assert (result["predicted_pickup_count"] >= 0).all()


def test_missing_historical_rows_raise_instead_of_fabricating_features(tmp_path):
    origin = pd.Timestamp("2022-01-08 23:00")
    _write_history(tmp_path, origin, zones=(1,))
    path = tmp_path / "year=2022" / "month=01" / "part-00000.parquet"
    frame = pd.read_parquet(path)
    frame = frame.loc[frame["pickup_hour"].ne(pd.Timestamp("2022-01-03 00:00"))]
    frame.to_parquet(path, index=False)

    with pytest.raises(InsufficientHistoryError, match="Missing 1 historical hourly zone record"):
        forecast_next_24_hours(origin, [1], feature_dir=tmp_path, model=_model(zones=frozenset({1})))


def test_duplicate_zone_hour_and_unexpected_historical_zone_fail_clearly(tmp_path):
    origin = pd.Timestamp("2022-01-08 23:00")
    path = _write_history(tmp_path, origin, zones=(1, 2))
    frame = pd.read_parquet(path)
    frame = pd.concat([frame, frame.loc[frame["pickup_hour"].eq(origin)].iloc[[0]]], ignore_index=True)
    frame.to_parquet(path, index=False)
    with pytest.raises(InsufficientHistoryError, match="duplicate zone-hour records"):
        forecast_next_24_hours(origin, [1], feature_dir=tmp_path, model=_model())

    frame = pd.read_parquet(path).drop_duplicates(["pickup_hour", "pickup_zone_id"])
    rogue = frame.loc[frame["pickup_hour"].eq(origin)].iloc[[0]].copy()
    rogue["pickup_zone_id"] = np.int16(999)
    frame = pd.concat([frame, rogue], ignore_index=True)
    frame.to_parquet(path, index=False)
    with pytest.raises(InsufficientHistoryError, match="unexpected taxi zone ID"):
        forecast_next_24_hours(origin, [1], feature_dir=tmp_path, model=_model())


@pytest.mark.parametrize(
    ("bad_predictions", "message"),
    [([np.nan] * 24, "contains null"), ([np.inf] * 24, "non-finite"), ([-1.0] * 24, "negative")],
)
def test_invalid_prediction_outputs_are_rejected(tmp_path, monkeypatch, bad_predictions, message):
    import src.models.forecast_service as service

    origin = pd.Timestamp("2022-01-08 23:00")
    _write_history(tmp_path, origin, zones=(1,))
    monkeypatch.setattr(service, "predict_pickups", lambda model, features: bad_predictions)
    with pytest.raises(ValueError, match=message):
        forecast_next_24_hours(
            origin, [1], feature_dir=tmp_path, model=_model(zones=frozenset({1}))
        )
