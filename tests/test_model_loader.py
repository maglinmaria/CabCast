import sys
import types

import numpy as np
import pandas as pd
import pytest

from src.models.model_loader import (
    BOOLEAN_FEATURES,
    INTEGER_FEATURES,
    MODEL_FEATURES,
    RegisteredDemandModel,
    load_registered_model,
    predict_pickups,
    validate_feature_data,
)


def _features(rows=2):
    values = {
        "pickup_zone_id": pd.Series([1, 265][:rows], dtype="int16"),
        "horizon": pd.Series([1, 24][:rows], dtype="int8"),
        "target_day_of_week": pd.Series([0, 6][:rows], dtype="int8"),
        "target_month": pd.Series([1, 12][:rows], dtype="int8"),
        "target_is_weekend": pd.Series([False, True][:rows], dtype=bool),
        "target_is_holiday": pd.Series([False, False][:rows], dtype=bool),
        "target_lag_168h": pd.Series([np.nan, 3.0][:rows], dtype="float64"),
        "origin_pickup_count": pd.Series([np.nan, 4.0][:rows], dtype="float64"),
        "origin_lag_1h": pd.Series([np.nan, 2.0][:rows], dtype="float64"),
        "origin_lag_24h": pd.Series([np.nan, 3.0][:rows], dtype="float64"),
        "origin_lag_168h": pd.Series([np.nan, 4.0][:rows], dtype="float64"),
        "origin_rolling_24h_mean": pd.Series([np.nan, 2.5][:rows], dtype="float64"),
        "origin_rolling_168h_mean": pd.Series([np.nan, 3.5][:rows], dtype="float64"),
    }
    return pd.DataFrame(values, columns=MODEL_FEATURES)


class FakeBooster:
    def feature_name(self):
        return MODEL_FEATURES

    def predict(self, frame):
        return np.array([-1.0, 2.75][:len(frame)])


def _model():
    return RegisteredDemandModel(
        booster=FakeBooster(),
        name="CabCast_Demand_Forecaster",
        version="1",
        run_id="registration-run-id",
        uri="models:/CabCast_Demand_Forecaster/1",
        metadata={"source_run_id": "93ab2e0a522949c892af67ebf8315098"},
        valid_zone_ids=frozenset({1, 265}),
    )


def test_loads_registered_uri_and_returns_model_metadata(monkeypatch):
    calls = {}
    fake_mlflow = types.ModuleType("mlflow")
    fake_lightgbm = types.ModuleType("mlflow.lightgbm")
    fake_mlflow.set_tracking_uri = lambda uri: calls.update(tracking_uri=uri)
    fake_lightgbm.load_model = lambda uri: calls.update(model_uri=uri) or FakeBooster()

    class Version:
        status = "READY"
        version = "1"
        run_id = "registration-run-id"
        tags = {"source_run_id": "93ab2e0a522949c892af67ebf8315098"}

    class Client:
        def __init__(self, tracking_uri):
            calls["client_uri"] = tracking_uri

        def get_model_version(self, name, version):
            calls["lookup"] = (name, version)
            return Version()

    fake_mlflow.MlflowClient = Client
    fake_mlflow.lightgbm = fake_lightgbm
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.lightgbm", fake_lightgbm)
    monkeypatch.setattr("src.models.model_loader.load_valid_zone_ids", lambda path: frozenset({1, 265}))

    model = load_registered_model(tracking_uri="sqlite:///tracking.db")
    assert calls["model_uri"] == "models:/CabCast_Demand_Forecaster/1"
    assert calls["lookup"] == ("CabCast_Demand_Forecaster", "1")
    assert model.run_id == "registration-run-id"
    assert model.metadata["source_run_id"] == "93ab2e0a522949c892af67ebf8315098"


def test_validates_training_feature_order_types_and_supported_history_nulls():
    frame = _features()
    assert validate_feature_data(frame, {1, 265}) is frame
    assert INTEGER_FEATURES == ("pickup_zone_id", "horizon", "target_day_of_week", "target_month")
    assert BOOLEAN_FEATURES == ("target_is_weekend", "target_is_holiday")

    with pytest.raises(ValueError, match="out of order"):
        validate_feature_data(frame[MODEL_FEATURES[::-1]], {1, 265})
    bad_type = frame.copy()
    bad_type["horizon"] = bad_type["horizon"].astype(float)
    with pytest.raises(TypeError, match="horizon.*integer"):
        validate_feature_data(bad_type, {1, 265})


def test_rejects_missing_features_invalid_calendar_nulls_and_unknown_zones():
    with pytest.raises(ValueError, match="Missing required model features.*horizon"):
        validate_feature_data(_features().drop(columns="horizon"), {1, 265})

    null_calendar = _features()
    null_calendar["target_month"] = null_calendar["target_month"].astype("Int8")
    null_calendar.loc[0, "target_month"] = pd.NA
    with pytest.raises(ValueError, match="target_month cannot contain null"):
        validate_feature_data(null_calendar, {1, 265})

    unknown_zone = _features()
    unknown_zone.loc[0, "pickup_zone_id"] = 999
    with pytest.raises(ValueError, match="Unknown pickup_zone_id"):
        validate_feature_data(unknown_zone, {1, 265})

    inconsistent_weekend = _features()
    inconsistent_weekend.loc[0, "target_is_weekend"] = True
    with pytest.raises(ValueError, match="target_is_weekend must match"):
        validate_feature_data(inconsistent_weekend, {1, 265})


def test_prediction_clips_negative_values_and_rejects_nonfinite_model_output():
    predictions = predict_pickups(_model(), _features())
    np.testing.assert_allclose(predictions, [0.0, 2.75])
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()

    class InvalidBooster(FakeBooster):
        def predict(self, frame):
            return np.array([np.nan, np.inf][:len(frame)])

    model = _model()
    object.__setattr__(model, "booster", InvalidBooster())
    with pytest.raises(ValueError, match="non-finite pickup predictions"):
        predict_pickups(model, _features())


def test_load_registered_model_resolves_relocated_mlruns_artifact_dir(monkeypatch, tmp_path):
    rel_dir = tmp_path / "mlruns" / "1" / "models" / "m-test123" / "artifacts"
    rel_dir.mkdir(parents=True)
    (rel_dir / "MLmodel").write_text("flavors: {}", encoding="utf-8")

    load_calls = []
    fake_mlflow = types.ModuleType("mlflow")
    fake_lightgbm = types.ModuleType("mlflow.lightgbm")
    fake_mlflow.set_tracking_uri = lambda uri: None

    def fake_load_model(uri_or_path):
        load_calls.append(uri_or_path)
        if str(uri_or_path).startswith("models:/"):
            raise FileNotFoundError("file:C:/other-host/mlruns/1/models/m-test123/artifacts")
        return FakeBooster()

    fake_lightgbm.load_model = fake_load_model

    class Version:
        status = "READY"
        version = "1"
        run_id = "registration-run-id"
        tags = {"source_run_id": "93ab2e0a522949c892af67ebf8315098"}
        storage_location = "file:C:/other-host/mlruns/1/models/m-test123/artifacts"
        source = "models:/m-test123"

    class Client:
        def __init__(self, tracking_uri):
            pass

        def get_model_version(self, name, version):
            return Version()

    fake_mlflow.MlflowClient = Client
    fake_mlflow.lightgbm = fake_lightgbm
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.lightgbm", fake_lightgbm)
    monkeypatch.setattr("src.models.model_loader.BASE_DIR", tmp_path)
    monkeypatch.setattr("src.models.model_loader.load_valid_zone_ids", lambda path: frozenset({1, 265}))

    model = load_registered_model(tracking_uri="sqlite:///tracking.db")
    assert load_calls == ["models:/CabCast_Demand_Forecaster/1", str(rel_dir)]
    assert model.version == "1"
