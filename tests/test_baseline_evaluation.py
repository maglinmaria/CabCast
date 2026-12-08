import math

import pandas as pd
import pytest

from src.models.baseline import baseline_predictions
from src.models.evaluate import calculate_metrics


def test_baseline_prediction_copies_168_hour_lag_and_preserves_missing_values():
    features = pd.DataFrame({
        "pickup_hour": pd.date_range("2022-01-01", periods=3, freq="h"),
        "pickup_zone_id": [10, 10, 10],
        "pickup_count": [5, 8, 4],
        "lag_168h": [None, 3, 7],
        "hour": [0, 1, 2],
    })

    predictions = baseline_predictions(features)

    assert predictions.prediction.iloc[0] != predictions.prediction.iloc[0]
    assert predictions.prediction.iloc[1] == 3
    assert predictions.prediction.iloc[2] == 7
    assert predictions.actual.tolist() == [5, 8, 4]


def test_metrics_exclude_null_or_nonfinite_pairs_and_compute_expected_values():
    metrics = calculate_metrics(
        actual=[10, 20, 0, 100],
        prediction=[12, 16, 5, float("nan")],
    )

    assert metrics["n"] == 3
    assert metrics["excluded"] == 1
    assert metrics["mae"] == pytest.approx(11 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(15))
    assert metrics["wape_percent"] == pytest.approx(100 * 11 / 30)


def test_metrics_return_empty_values_when_every_lag_is_unavailable():
    metrics = calculate_metrics([3, 4], [None, float("inf")])

    assert metrics == {"n": 0, "excluded": 2, "mae": None, "rmse": None, "wape_percent": None}
