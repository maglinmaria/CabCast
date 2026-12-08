"""Tests for the Forecast Studio request and result helpers."""
from datetime import date, datetime, timezone

import httpx
import pandas as pd
import pytest

from src.dashboard.forecast_studio import (
    ForecastStudioError,
    build_forecast_request,
    build_historical_comparison,
    call_forecast_api,
    forecast_csv,
    forecast_origin_date_bounds,
    historical_comparison_dates,
    parse_forecast_response,
    submit_forecast,
    summarize_forecast,
    validate_forecast_origin,
    validate_zone_selection,
)

FEATURE_PERIODS = tuple((year, month) for year in range(2019, 2023) for month in range(1, 13))
ZONE_RECORDS = [
    {"LocationID": 132, "Borough": "Queens", "Zone": "JFK Airport"},
    {"LocationID": 161, "Borough": "Manhattan", "Zone": "Midtown Center"},
]


def _response(origin="2022-12-31T23:00:00", zone_ids=(132, 161)):
    origin_time = pd.Timestamp(origin)
    rows = []
    for step in range(1, 25):
        for zone in zone_ids:
            rows.append({
                "forecast_timestamp": (origin_time + pd.Timedelta(step, unit="h")).isoformat(),
                "pickup_zone_id": int(zone),
                "predicted_pickup_count": float(step * (1 if zone == 132 else 2)),
            })
    return {
        "origin_timestamp": origin,
        "model_name": "CabCast_Demand_Forecaster",
        "model_version": "1",
        "predictions": rows,
    }


def test_valid_origin_is_timezone_naive_2300_and_within_feature_window():
    assert validate_forecast_origin(date(2022, 12, 31), FEATURE_PERIODS) == (
        "2022-12-31T23:00:00", None,
    )


def test_origin_after_history_window_is_rejected():
    timestamp, error = validate_forecast_origin(date(2023, 1, 1), FEATURE_PERIODS)
    assert timestamp is None
    assert "stored features end" in error


def test_origin_bounds_and_exact_request_shape():
    assert forecast_origin_date_bounds(FEATURE_PERIODS) == (date(2019, 1, 8), date(2022, 12, 31))
    assert build_forecast_request(
        date(2022, 12, 31), [132, 161], valid_zone_ids=[132, 161],
        available_periods=FEATURE_PERIODS,
    ) == {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132, 161]}


@pytest.mark.parametrize(
    ("value", "periods", "message"),
    [
        ("not-a-date", FEATURE_PERIODS, "valid calendar date"),
        ("2022-12-31T22:00:00", FEATURE_PERIODS, "exactly 23:00"),
        ("2022-12-31T23:00:00+00:00", FEATURE_PERIODS, "timezone-naive"),
        (date(2019, 1, 7), FEATURE_PERIODS, "from 2019-01-08 through 2022-12-31"),
        (date(2020, 1, 1), ((2019, 12), (2020, 2)), "partitions that are unavailable"),
        (date(2020, 1, 1), (), "No historical feature partitions"),
    ],
)
def test_invalid_origins_are_explained(value, periods, message):
    timestamp, error = validate_forecast_origin(value, periods)
    assert timestamp is None
    assert message in error


def test_explicit_datetime_origin_must_use_naive_2300():
    timestamp, error = validate_forecast_origin(
        datetime(2022, 12, 31, 22), FEATURE_PERIODS,
    )
    assert timestamp is None
    assert "exactly 23:00" in error
    timestamp, error = validate_forecast_origin(
        datetime(2022, 12, 31, 23, tzinfo=timezone.utc), FEATURE_PERIODS,
    )
    assert timestamp is None
    assert "timezone-naive" in error


def test_zone_selection_validates_lookup_members_and_unique_positive_ints():
    assert validate_zone_selection([132, 161], [132, 161]) == ([132, 161], None)
    for values, message in [
        ([], "at least one"),
        ([132, 132], "duplicate"),
        ([999], "Unknown taxi zone"),
        (["132"], "integer"),
        ([True], "integer"),
    ]:
        selected, error = validate_zone_selection(values, [132, 161])
        assert selected is None
        assert message in error


def test_response_parser_checks_complete_24_hour_grid_and_metadata():
    parsed = parse_forecast_response(
        _response(), request_origin="2022-12-31T23:00:00", requested_zone_ids=[132, 161],
    )
    assert len(parsed) == 48
    assert parsed.forecast_timestamp.min() == pd.Timestamp("2023-01-01T00:00:00")
    assert parsed.forecast_timestamp.max() == pd.Timestamp("2023-01-01T23:00:00")
    assert parsed.model_version.unique().tolist() == ["1"]

    incomplete = _response()
    incomplete["predictions"].pop()
    with pytest.raises(ForecastStudioError, match="incomplete"):
        parse_forecast_response(
            incomplete, request_origin="2022-12-31T23:00:00", requested_zone_ids=[132, 161],
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda body: body.update(predictions=[]), "no prediction rows"),
        (lambda body: body.update(model_version=""), "missing model name or version"),
        (lambda body: body.update(origin_timestamp="2022-12-30T23:00:00"), "does not match"),
        (lambda body: body["predictions"][0].update(predicted_pickup_count=float("inf")), "non-finite or negative"),
        (lambda body: body["predictions"][0].update(predicted_pickup_count=-1), "non-finite or negative"),
        (lambda body: body["predictions"][1].update(forecast_timestamp="2023-02-01T00:00:00"), "unexpected forecast timestamp"),
    ],
)
def test_response_parser_rejects_malformed_payload_values(mutate, message):
    payload = _response()
    mutate(payload)
    with pytest.raises(ForecastStudioError, match=message):
        parse_forecast_response(
            payload, request_origin="2022-12-31T23:00:00", requested_zone_ids=[132, 161],
        )


def test_api_request_posts_exact_endpoint_and_payload():
    calls = {}

    def post(url, *, json, timeout):
        calls.update(url=url, json=json, timeout=timeout)
        return httpx.Response(200, json=_response())

    payload = {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132, 161]}
    result = call_forecast_api("http://127.0.0.1:8000/", payload, post=post)
    assert calls == {"url": "http://127.0.0.1:8000/forecast", "json": payload, "timeout": 60.0}
    assert len(result) == 48


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (422, {"detail": "Invalid request", "errors": [{"field": "zone_ids", "message": "unknown ID"}]},
         "zone_ids: unknown ID"),
        (503, {"detail": "Historical features are unavailable or incomplete."},
         "Historical features are unavailable"),
        (500, {"detail": "Internal server error"}, "internal details are hidden"),
    ],
)
def test_http_errors_are_actionable_without_internal_details(status, body, message):
    with pytest.raises(ForecastStudioError, match=message):
        call_forecast_api(
            "http://api", {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132]},
            post=lambda *args, **kwargs: httpx.Response(status, json=body),
        )


def test_connection_failure_and_malformed_success_response():
    def offline(*args, **kwargs):
        raise httpx.ConnectError("private network path", request=httpx.Request("POST", "http://api"))

    with pytest.raises(ForecastStudioError, match="Could not connect") as error:
        call_forecast_api(
            "http://api", {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132]},
            post=offline,
        )
    assert "private network path" not in str(error.value)
    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("request exceeded timeout", request=httpx.Request("POST", "http://api"))

    with pytest.raises(ForecastStudioError, match="timed out"):
        call_forecast_api(
            "http://api", {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132]},
            post=timeout,
        )
    with pytest.raises(ForecastStudioError, match="malformed JSON"):
        call_forecast_api(
            "http://api", {"origin_timestamp": "2022-12-31T23:00:00", "zone_ids": [132]},
            post=lambda *args, **kwargs: httpx.Response(200, content=b"not json"),
        )


def test_failed_request_keeps_last_success_and_successful_request_updates_session():
    state = {"forecast_result": pd.DataFrame({"existing": [1]}), "forecast_request": {"old": True}}
    fail = lambda *args, **kwargs: httpx.Response(503, json={"detail": "historical data unavailable"})
    assert submit_forecast(
        state, base_url="http://api", origin=date(2022, 12, 31), zone_ids=[132, 161],
        valid_zone_ids=[132, 161], available_periods=FEATURE_PERIODS, post=fail,
    ) is False
    assert state["forecast_request"] == {"old": True}
    assert state["forecast_result"].to_dict("records") == [{"existing": 1}]
    assert "historical data unavailable" in state["forecast_error"]

    assert submit_forecast(
        state, base_url="http://api", origin=date(2022, 12, 31), zone_ids=[132, 161],
        valid_zone_ids=[132, 161], available_periods=FEATURE_PERIODS,
        post=lambda *args, **kwargs: httpx.Response(200, json=_response()),
        now=datetime(2026, 1, 1, tzinfo=timezone.utc),
    ) is True
    assert len(state["forecast_result"]) == 48
    assert state["forecast_request"]["zone_ids"] == [132, 161]
    assert state["forecast_generated_at"] == "2026-01-01T00:00:00+00:00"
    assert "forecast_error" not in state


def test_summary_calculates_hourly_total_peaks_and_zone_ranking():
    frame = parse_forecast_response(
        _response(), request_origin="2022-12-31T23:00:00", requested_zone_ids=[132, 161],
    )
    summary = summarize_forecast(
        frame, origin_timestamp="2022-12-31T23:00:00", zone_records=ZONE_RECORDS,
    )
    assert summary["horizon_hours"] == 24
    assert summary["zone_count"] == 2
    assert summary["total_predicted_pickups"] == 900
    assert summary["average_hourly_predicted_pickups"] == pytest.approx(37.5)
    assert summary["peak_timestamp"] == pd.Timestamp("2023-01-01T23:00:00")
    assert summary["peak_combined_pickups"] == 72
    assert summary["highest_demand_zone"]["pickup_zone_id"] == 161
    assert summary["zone_comparison"]["pickup_zone_id"].tolist() == [161, 132]
    assert summary["zone_comparison"]["rank"].tolist() == [1, 2]
    assert summary["zone_total_difference"] == 300


def test_csv_uses_actual_prediction_values_and_zone_lookup_labels():
    from io import StringIO

    frame = parse_forecast_response(
        _response(), request_origin="2022-12-31T23:00:00", requested_zone_ids=[132, 161],
    )
    exported = pd.read_csv(StringIO(forecast_csv(frame, ZONE_RECORDS)))
    assert exported.columns.tolist() == [
        "Forecast timestamp", "Zone ID", "Zone name", "Borough",
        "Predicted pickups", "Model name", "Model version",
    ]
    assert len(exported) == 48
    row = exported.loc[exported["Zone ID"].eq(132)].iloc[0]
    assert row["Zone name"] == "JFK Airport"
    assert row["Borough"] == "Queens"
    assert row["Predicted pickups"] == pytest.approx(1.0)


def test_historical_comparison_uses_prior_matching_weekdays_and_zone_subset():
    dates, error = historical_comparison_dates("2022-12-31T23:00:00", FEATURE_PERIODS)
    assert error is None
    assert len(dates) == 8
    assert all(pd.Timestamp(day).day_name() == "Sunday" for day in dates)
    calls = {}

    def fake_gold(start, end, hours, zones, gold_dir):
        calls.update(start=start, end=end, hours=hours, zones=zones)
        return pd.DataFrame([
            (pd.Timestamp(day) + pd.Timedelta(hour, unit="h"), zone, hour + zone)
            for day in dates for hour in range(24) for zone in zones
        ], columns=["pickup_hour", "pickup_zone_id", "pickup_count"])

    result = build_historical_comparison(
        "2022-12-31T23:00:00", [132, 161], available_periods=FEATURE_PERIODS,
        gold_query=fake_gold,
    )
    assert result["available"] is True
    assert result["weekday"] == "Sunday"
    assert result["frame"].loc[result["frame"]["hour"].eq(0), "historical_average_pickups"].iloc[0] == 293
    assert result["frame"]["observed_comparison_dates"].eq(8).all()
    assert calls["zones"] == (132, 161)
    assert calls["hours"] == (0, 23)


def test_historical_comparison_is_withheld_when_too_few_comparison_dates_exist():
    dates, message = historical_comparison_dates(
        "2019-01-08T23:00:00", ((2019, 1),), minimum_dates=4,
    )
    assert dates == []
    assert "fewer than 4 prior" in message


def test_historical_comparison_withholds_incomplete_zone_hour_grid():
    dates = historical_comparison_dates("2022-12-31T23:00:00", FEATURE_PERIODS)[0]

    def incomplete_gold(start, end, hours, zones, gold_dir):
        rows = [
            (pd.Timestamp(day) + pd.Timedelta(hour, unit="h"), zone, 1)
            for day in dates for hour in range(24) for zone in zones
        ]
        return pd.DataFrame(
            rows[:-1], columns=["pickup_hour", "pickup_zone_id", "pickup_count"],
        )

    result = build_historical_comparison(
        "2022-12-31T23:00:00", [132, 161], available_periods=FEATURE_PERIODS,
        gold_query=incomplete_gold,
    )
    assert result["available"] is False
    assert "incomplete" in result["message"]
