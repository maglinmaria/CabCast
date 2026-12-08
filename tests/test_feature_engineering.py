import pandas as pd

from src.processing.feature_engineering import build_features


def _demand_frame(values, zone_id=1, start="2022-01-01 00:00:00"):
    hours = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({
        "pickup_hour": hours,
        "pickup_zone_id": zone_id,
        "pickup_count": values,
    })


def test_lags_and_past_rolling_windows_use_previous_values_only():
    features = build_features(_demand_frame(list(range(1, 171))))

    assert pd.isna(features.loc[0, "lag_1h"])
    assert pd.isna(features.loc[0, "rolling_24h_mean"])
    assert features.loc[1, "rolling_24h_mean"] == 1
    assert features.loc[24, "lag_24h"] == 1
    assert features.loc[24, "lag_1h"] == 24
    assert features.loc[24, "rolling_24h_mean"] == 12.5
    assert features.loc[168, "lag_168h"] == 1
    assert features.loc[168, "rolling_168h_mean"] == 84.5


def test_features_keep_each_zone_history_isolated():
    frame = pd.concat([
        _demand_frame([10, 11, 12], zone_id=1),
        _demand_frame([100, 110, 120], zone_id=2),
    ], ignore_index=True)

    features = build_features(frame)
    second_hour = features.loc[features.pickup_hour == pd.Timestamp("2022-01-01 01:00:00")].set_index("pickup_zone_id")

    assert second_hour.loc[1, "lag_1h"] == 10
    assert second_hour.loc[2, "lag_1h"] == 100
    assert second_hour.loc[2, "rolling_24h_mean"] == 100


def test_changing_current_or_future_targets_does_not_change_existing_features():
    original = _demand_frame([5, 8, 13, 21])
    changed = original.copy()
    changed.loc[2, "pickup_count"] = 999

    before = build_features(original)
    after = build_features(changed)
    feature_names = ["lag_1h", "lag_24h", "lag_168h", "rolling_24h_mean", "rolling_168h_mean"]

    # A target change cannot affect features at its own timestamp or earlier.
    pd.testing.assert_frame_equal(before.loc[:2, feature_names], after.loc[:2, feature_names])
    # It only becomes available as history at a later timestamp.
    assert before.loc[3, "lag_1h"] == 13
    assert after.loc[3, "lag_1h"] == 999
