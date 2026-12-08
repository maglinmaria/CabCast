import numpy as np
import pandas as pd
import pytest

from src.models.train import (
    MODEL_FEATURES,
    build_direct_horizon_samples,
    forecast_timing,
    predict_nonnegative,
    split_for_target_year,
)


def _rows(start, count, zone=7, offset=0):
    frame = pd.DataFrame({"pickup_hour": pd.date_range(start, periods=count, freq="h")})
    frame["pickup_zone_id"] = zone
    frame["pickup_count"] = np.arange(offset, offset + count, dtype=float)
    frame["day_of_week"] = frame.pickup_hour.dt.dayofweek
    frame["month"] = frame.pickup_hour.dt.month
    frame["is_weekend"] = frame.day_of_week.isin([5, 6])
    frame["is_holiday"] = False
    frame["lag_1h"] = frame.pickup_count - 1
    frame["lag_24h"] = frame.pickup_count - 24
    frame["lag_168h"] = frame.pickup_count - 168
    frame["rolling_24h_mean"] = frame.pickup_count - 12.5
    frame["rolling_168h_mean"] = frame.pickup_count - 84.5
    return frame


def test_chronological_split_keeps_2022_as_final_test_only():
    assert split_for_target_year(2019) == "train"
    assert split_for_target_year(2020) == "train"
    assert split_for_target_year(2021) == "validation"
    assert split_for_target_year(2022) == "test"
    with pytest.raises(ValueError):
        split_for_target_year(2023)


def test_forecast_timing_is_after_prior_day_23_and_horizons_following_day():
    targets = pd.Series(pd.to_datetime(["2021-12-31 00:00", "2021-12-31 23:00"]))
    horizon, origin = forecast_timing(targets)
    assert list(horizon) == [1, 24]
    assert list(origin) == [pd.Timestamp("2021-12-30 23:00")] * 2


def test_weekly_lag_is_target_aligned_and_available_at_origin():
    rows = _rows("2021-12-30 00:00", 96)
    sample = build_direct_horizon_samples(rows)
    row = sample.loc[sample.pickup_hour == pd.Timestamp("2021-12-31 00:00")].iloc[0]
    assert row.horizon == 1
    assert row.origin_hour == pd.Timestamp("2021-12-30 23:00")
    assert row.target_lag_168h == rows.loc[rows.pickup_hour == pd.Timestamp("2021-12-31 00:00"), "lag_168h"].item()
    # Lag is 167 hours behind the issue origin at h=1, and 144 hours at h=24.
    assert (row.pickup_hour - pd.Timedelta(hours=168)) <= row.origin_hour
    assert "target_lag_168h" in MODEL_FEATURES


def test_origin_predictors_are_same_zone_last_completed_hour_and_leak_free():
    rows = _rows("2021-12-30 00:00", 72)
    extra_zone = _rows("2021-12-30 00:00", 72, zone=8, offset=1000)
    rows = pd.concat([rows, extra_zone], ignore_index=True)
    original = build_direct_horizon_samples(rows)
    target_time = pd.Timestamp("2021-12-31 01:00")
    changed = rows.copy()
    changed.loc[changed.pickup_hour == target_time, ["pickup_count", "lag_1h", "lag_24h", "rolling_24h_mean"]] = [9999, 8888, 7777, 6666]
    altered = build_direct_horizon_samples(changed)
    before = original.loc[(original.pickup_hour == target_time) & (original.pickup_zone_id == 7)].iloc[0]
    after = altered.loc[(altered.pickup_hour == target_time) & (altered.pickup_zone_id == 7)].iloc[0]
    assert before.origin_hour == pd.Timestamp("2021-12-30 23:00")
    assert before.origin_pickup_count == rows.loc[(rows.pickup_hour == before.origin_hour) & (rows.pickup_zone_id == 7), "pickup_count"].item()
    origin_columns = ["origin_pickup_count", "origin_lag_1h", "origin_lag_24h", "origin_lag_168h", "origin_rolling_24h_mean", "origin_rolling_168h_mean"]
    assert before[origin_columns].equals(after[origin_columns])
    assert after.target == 9999
    zone8 = original.loc[(original.pickup_hour == target_time) & (original.pickup_zone_id == 8)].iloc[0]
    assert zone8.origin_pickup_count != before.origin_pickup_count


def test_three_day_sampling_preserves_full_origin_source_and_targets():
    rows = _rows("2021-12-01 00:00", 24 * 9)
    sampled = build_direct_horizon_samples(rows, sample_stride_days=3)
    assert sampled.pickup_hour.dt.normalize().nunique() == 3
    # Every selected day has 24 target horizons and joins an unsampled prior day's origin.
    assert sampled.groupby(sampled.pickup_hour.dt.normalize()).size().eq(24).all()
    assert sampled.origin_pickup_count.notna().all()


class _NegativePredictor:
    def predict(self, frame):
        return np.full(len(frame), -2.0)


def test_predictions_are_never_negative():
    frame = pd.DataFrame({name: [0] for name in MODEL_FEATURES})
    assert np.array_equal(predict_nonnegative(_NegativePredictor(), frame), [0.0])
