from datetime import datetime

import pandas as pd
import pytest
import geopandas as gpd
from shapely.geometry import box

from src.dashboard.forecast_studio import (
    ForecastAPIError,
    build_historical_comparison,
    historical_comparison_dates,
)
from src.dashboard.hotspot_recommendations import (
    rank_hotspots,
    submit_hotspot_recommendations,
)
from src.dashboard.geography import build_demand_map_data, normalize_zone_boundaries


FEATURE_PERIODS = tuple(
    (year, month) for year in range(2019, 2023) for month in range(1, 13)
)
ZONES = [
    {"LocationID": 10, "Borough": "Manhattan", "Zone": "Alpha"},
    {"LocationID": 20, "Borough": "Queens", "Zone": "Beta"},
    {"LocationID": 30, "Borough": "Bronx", "Zone": "Gamma"},
    {"LocationID": 264, "Borough": "Unknown", "Zone": "N/A"},
]


def _predictions(zone_ids=(10, 20, 30)):
    timestamps = pd.date_range("2023-01-01 00:00", periods=24, freq="h")
    per_hour = {10: 10.0, 20: 5.0, 30: 4.0}
    return pd.DataFrame([
        {
            "forecast_timestamp": timestamp,
            "pickup_zone_id": zone,
            "predicted_pickup_count": per_hour[zone],
            "model_name": "CabCast_Demand_Forecaster",
            "model_version": "1",
        }
        for zone in zone_ids for timestamp in timestamps
    ])


def _historical():
    return {
        "available": True,
        "dates": [pd.Timestamp("2022-12-25").date()],
        "zone_frame": pd.DataFrame([
            {"pickup_zone_id": 10, "hour": hour, "historical_average_pickups": 8.0}
            for hour in range(24)
        ] + [
            {"pickup_zone_id": 20, "hour": hour, "historical_average_pickups": 0.0}
            for hour in range(24)
        ]),
    }


def test_ranking_uses_forecast_baseline_uplift_peak_and_consistency():
    result = rank_hotspots(
        _predictions(), _historical(), ZONES,
        ["Manhattan", "Queens", "Bronx", "Unknown"],
    )

    assert result.iloc[0].pickup_zone_id == 10
    alpha = result.set_index("pickup_zone_id").loc[10]
    assert alpha.forecast_total == pytest.approx(240)
    assert alpha.historical_total == pytest.approx(192)
    assert alpha.absolute_change == pytest.approx(48)
    assert alpha.percentage_change == pytest.approx(25)
    assert alpha.recommendation_type == "High demand · increasing"
    assert alpha.peak_forecast_timestamp == pd.Timestamp("2023-01-01 00:00")
    assert alpha.consistency_score == pytest.approx(1.0)
    assert "25.0%" in alpha.explanation


def test_zero_baseline_and_missing_history_are_not_fabricated():
    result = rank_hotspots(_predictions(), _historical(), ZONES, ["Manhattan", "Queens", "Bronx"])
    indexed = result.set_index("pickup_zone_id")

    assert indexed.loc[20, "historical_total"] == 0
    assert pd.isna(indexed.loc[20, "percentage_change"])
    assert indexed.loc[20, "historical_status"] == "Zero baseline; percentage change unavailable"
    assert indexed.loc[20, "recommendation_type"] == "Increasing demand"
    assert indexed.loc[30, "historical_status"] == "Unavailable"
    assert pd.isna(indexed.loc[30, "historical_total"])
    assert "history is unavailable" in indexed.loc[30, "explanation"]
    assert pd.isna(indexed.loc[30, "absolute_change"])


def test_unavailable_comparison_keeps_forecast_ranking_with_no_change_claims():
    missing = {"available": False, "message": "No comparable dates.", "zone_frame": pd.DataFrame()}
    result = rank_hotspots(_predictions(), missing, ZONES, ["Manhattan", "Queens", "Bronx"])

    assert len(result) == 3
    assert result["historical_total"].isna().all()
    assert result["percentage_change"].isna().all()
    assert result["absolute_change"].isna().all()
    assert result["historical_status"].eq("Unavailable").all()


def test_rejects_predictions_outside_selected_borough_and_incomplete_hour_grid():
    with pytest.raises(ValueError, match="outside the selected NYC boroughs"):
        rank_hotspots(_predictions((10,)), _historical(), ZONES, ["Queens"])
    incomplete = _predictions((10,)).iloc[:-1]
    with pytest.raises(ValueError, match="exactly 24 hourly"):
        rank_hotspots(incomplete, _historical(), ZONES, ["Manhattan"])


def test_gold_comparison_returns_per_zone_same_weekday_hourly_averages():
    dates, message = historical_comparison_dates("2022-12-31T23:00:00", FEATURE_PERIODS)
    assert message is None and len(dates) == 8

    def gold_query(start, end, hours, zones, gold_dir):
        return pd.DataFrame([
            (pd.Timestamp(day) + pd.Timedelta(hour, unit="h"), zone, 2 if zone == 10 else 0)
            for day in dates for hour in range(24) for zone in zones
        ], columns=["pickup_hour", "pickup_zone_id", "pickup_count"])

    result = build_historical_comparison(
        "2022-12-31T23:00:00", [10, 20],
        available_periods=FEATURE_PERIODS, gold_query=gold_query,
    )

    assert result["available"]
    assert set(result["zone_frame"]["pickup_zone_id"]) == {10, 20}
    assert result["zone_frame"].loc[
        result["zone_frame"]["pickup_zone_id"].eq(10), "historical_average_pickups"
    ].eq(2).all()
    assert result["zone_frame"].loc[
        result["zone_frame"]["pickup_zone_id"].eq(20), "historical_average_pickups"
    ].eq(0).all()


def test_incomplete_gold_comparison_has_no_zone_baselines():
    dates = historical_comparison_dates("2022-12-31T23:00:00", FEATURE_PERIODS)[0]

    def missing_gold(start, end, hours, zones, gold_dir):
        rows = [
            (pd.Timestamp(day) + pd.Timedelta(hour, unit="h"), zone, 1)
            for day in dates for hour in range(24) for zone in zones
        ]
        return pd.DataFrame(rows[:-1], columns=["pickup_hour", "pickup_zone_id", "pickup_count"])

    result = build_historical_comparison(
        "2022-12-31T23:00:00", [10], available_periods=FEATURE_PERIODS, gold_query=missing_gold,
    )
    assert not result["available"]
    assert result["zone_frame"].empty


def test_api_failure_preserves_last_success_and_does_not_query_gold_again():
    prior = {"origin_timestamp": "2022-12-24T23:00:00", "recommendations": "prior"}
    state = {"hotspot_result": prior}
    gold_calls = []

    def api_failure(*args, **kwargs):
        raise ForecastAPIError("Forecast API is unavailable.")

    def gold_builder(*args, **kwargs):
        gold_calls.append(True)
        raise AssertionError("Gold should not be queried when the API request failed.")

    success = submit_hotspot_recommendations(
        state, base_url="http://api", origin="2022-12-31", zone_ids=[10],
        selected_boroughs=["Manhattan"], valid_zone_ids=[10], feature_periods=FEATURE_PERIODS,
        gold_periods=FEATURE_PERIODS, zone_records=ZONES, forecast_call=api_failure,
        comparison_builder=gold_builder,
    )

    assert not success
    assert state["hotspot_result"] is prior
    assert state["hotspot_error"] == "Forecast API is unavailable."
    assert gold_calls == []


def test_successful_submission_calls_api_once_and_stores_comparison():
    state = {}
    calls = []
    history = _historical()

    def api_call(url, payload):
        calls.append((url, payload))
        return _predictions((10,))

    def gold_builder(origin, zones, **kwargs):
        return history

    success = submit_hotspot_recommendations(
        state, base_url="http://api", origin="2022-12-31", zone_ids=[10],
        selected_boroughs=["Manhattan"], valid_zone_ids=[10], feature_periods=FEATURE_PERIODS,
        gold_periods=FEATURE_PERIODS, zone_records=ZONES, forecast_call=api_call,
        comparison_builder=gold_builder, now=datetime(2026, 1, 1),
    )

    assert success
    assert len(calls) == 1
    assert calls[0][0] == "http://api"
    assert calls[0][1] == {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [10]}
    assert state["hotspot_result"]["recommendations"].iloc[0]["pickup_zone_id"] == 10
    assert state["hotspot_result"]["generated_at"] == "2026-01-01T00:00:00+00:00"


def test_forecast_recommendations_join_to_actual_zone_polygons_without_nonspatial_ids():
    boundaries = gpd.GeoDataFrame(
        {"LocationID": [10, 20, 30, 1]},
        geometry=[
            box(-74.01, 40.70, -74.00, 40.71),
            box(-73.91, 40.70, -73.90, 40.71),
            box(-73.92, 40.80, -73.91, 40.81),
            box(-74.20, 40.60, -74.19, 40.61),
        ],
        crs="EPSG:4326",
    )
    lookup = pd.DataFrame([
        *ZONES,
        {"LocationID": 1, "Borough": "EWR", "Zone": "Newark Airport"},
    ])
    normalized, _ = normalize_zone_boundaries(boundaries, lookup)
    recommendations = rank_hotspots(_predictions(), _historical(), ZONES, ["Manhattan", "Queens", "Bronx"])
    forecast_totals = recommendations[["pickup_zone_id", "forecast_total"]].rename(
        columns={"forecast_total": "pickup_count"}
    )

    forecast_map, non_spatial = build_demand_map_data(
        normalized, lookup, forecast_totals, [10, 20, 30],
    )

    assert set(forecast_map["LocationID"]) == {10, 20, 30}
    assert forecast_map.set_index("LocationID")["pickup_count"].to_dict() == {
        10: pytest.approx(240), 20: pytest.approx(120), 30: pytest.approx(96),
    }
    assert non_spatial.empty
    assert forecast_map.geometry.is_valid.all()
