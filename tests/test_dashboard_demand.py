from datetime import date

import pandas as pd
import pytest

from src.dashboard.data import (
    GOLD_COLUMNS,
    aggregate_demand_analytics,
    demand_trend_series,
    finalize_demand_aggregates,
    filter_demand_rows,
    query_gold_demand,
    query_gold_demand_aggregates,
    validate_demand_selection,
)


@pytest.fixture
def zone_lookup():
    return pd.DataFrame({
        "LocationID": [1, 2, 3, 4],
        "Borough": ["Manhattan", "Queens", "Brooklyn", "Bronx"],
        "Zone": ["Alpha", "Beta", "Gamma", "Delta"],
    })


@pytest.fixture
def demand_rows():
    return pd.DataFrame([
        ("2022-01-03 00:00", 1, 5), ("2022-01-03 00:00", 2, 3), ("2022-01-03 00:00", 3, 2),
        ("2022-01-03 01:00", 1, 4), ("2022-01-03 01:00", 2, 1), ("2022-01-03 01:00", 3, 2),
        ("2022-01-04 00:00", 1, 8), ("2022-01-04 00:00", 2, 2), ("2022-01-04 00:00", 3, 1),
        ("2022-01-04 01:00", 1, 2), ("2022-01-04 01:00", 2, 6), ("2022-01-04 01:00", 3, 2),
    ], columns=GOLD_COLUMNS).assign(pickup_hour=lambda frame: pd.to_datetime(frame.pickup_hour))


def test_date_hour_and_zone_selection_validation():
    valid, message = validate_demand_selection(
        date(2022, 1, 3), date(2022, 1, 4), (0, 1), [1, 2],
        [(2022, 1)], [1, 2, 3, 4],
    )
    assert valid and message is None

    for start, end, hours, zones, expected in [
        (date(2022, 2, 1), date(2022, 2, 1), (0, 23), [1], "unavailable"),
        (date(2022, 1, 1), date(2022, 2, 5), (0, 23), [1], "31 days"),
        (date(2022, 1, 3), date(2022, 1, 4), (5, 2), [1], "hour range"),
        (date(2022, 1, 3), date(2022, 1, 4), (0, 1), [99], "Unknown taxi zone"),
        (date(2022, 1, 3), date(2022, 1, 4), (0, 1), ["bad"], "integer TLC LocationIDs"),
        (date(2022, 1, 3), date(2022, 1, 4), (0, 1), [], "at least one taxi zone"),
    ]:
        valid, message = validate_demand_selection(start, end, hours, zones, [(2022, 1)], [1, 2, 3, 4], max_days=31)
        assert not valid
        assert expected in message


def test_valid_selection_has_no_arbitrary_month_limit():
    valid, message = validate_demand_selection(
        date(2019, 1, 1), date(2022, 12, 31), (0, 23), [1],
        [(year, month) for year in range(2019, 2023) for month in range(1, 13)],
        [1, 2, 3],
    )
    assert valid and message is None


def test_borough_and_zone_filters_join_on_location_id(demand_rows, zone_lookup):
    filtered = filter_demand_rows(
        demand_rows, boroughs=["Queens", "Manhattan"], zone_ids=[2], zone_lookup=zone_lookup,
    )

    assert set(filtered.pickup_zone_id) == {2}
    assert int(filtered.pickup_count.sum()) == 12
    with pytest.raises(ValueError, match="not present"):
        filter_demand_rows(demand_rows, boroughs=None, zone_ids=[99], zone_lookup=zone_lookup)


def test_gold_query_reads_selected_partition_date_hour_and_zone(tmp_path, demand_rows):
    path = tmp_path / "year=2022" / "month=01" / "part-00000.parquet"
    path.parent.mkdir(parents=True)
    demand_rows.to_parquet(path, index=False)

    result = query_gold_demand("2022-01-03", "2022-01-03", (1, 1), (1, 3), tmp_path)

    assert list(result.columns) == list(GOLD_COLUMNS)
    assert len(result) == 2
    assert set(result.pickup_hour.dt.hour) == {1}
    assert set(result.pickup_zone_id) == {1, 3}
    assert int(result.pickup_count.sum()) == 6


def test_actual_count_aggregations_heatmap_ranking_and_selected_zone_profile(demand_rows, zone_lookup):
    analytics = aggregate_demand_analytics(demand_rows, zone_lookup, selected_zone_id=2)

    assert analytics["empty"] is False
    assert analytics["total_pickups"] == 38
    assert analytics["hourly"].set_index("hour").loc[0, "pickups"] == 21
    assert analytics["hourly"].set_index("hour").loc[1, "pickups"] == 17
    assert list(analytics["weekly"].day_of_week) == [0, 1]
    assert analytics["heatmap"].set_index(["day_of_week", "hour"]).loc[(0, 0), "average_pickups_per_date"] == 10
    assert analytics["ranking"].iloc[0]["zone_id"] == 1
    assert analytics["selected_zone"]["zone_name"] == "Beta"
    assert analytics["selected_zone"]["borough"] == "Queens"
    assert analytics["selected_zone"]["rank"] == 2
    profile = analytics["profile_hourly"].set_index("hour")
    assert profile.loc[0, "zone_average_pickups"] == 2.5
    assert profile.loc[1, "zone_average_pickups"] == 3.5


def test_streaming_gold_aggregates_match_raw_fixture_analytics(tmp_path, demand_rows, zone_lookup):
    path = tmp_path / "year=2022" / "month=01" / "part-00000.parquet"
    path.parent.mkdir(parents=True)
    demand_rows.to_parquet(path, index=False)
    tables = query_gold_demand_aggregates(
        "2022-01-03", "2022-01-04", (0, 1), (1, 2, 3), tmp_path,
    )
    streamed = finalize_demand_aggregates(tables, zone_lookup, selected_zone_id=2)
    expected = aggregate_demand_analytics(demand_rows, zone_lookup, selected_zone_id=2)

    assert streamed["source_rows"] == len(demand_rows)
    assert streamed["total_pickups"] == expected["total_pickups"] == 38
    assert streamed["hourly"].to_dict("records") == expected["hourly"].to_dict("records")
    assert streamed["ranking"]["zone_id"].tolist() == expected["ranking"]["zone_id"].tolist()
    assert streamed["selected_zone"]["zone_name"] == expected["selected_zone"]["zone_name"]
    assert streamed["profile_hourly"]["zone_average_pickups"].tolist() == expected["profile_hourly"]["zone_average_pickups"].tolist()
    assert int(streamed["selected_zone_daily"]["pickups"].sum()) == 12


def test_streaming_aggregates_apply_weekday_selection_before_summing(tmp_path, demand_rows):
    path = tmp_path / "year=2022" / "month=01" / "part-00000.parquet"
    path.parent.mkdir(parents=True)
    demand_rows.to_parquet(path, index=False)
    monday = query_gold_demand_aggregates(
        "2022-01-03", "2022-01-04", (0, 23), (1, 2, 3), tmp_path, weekdays=(0,),
    )
    assert monday["source_rows"] == 6
    assert int(monday["daily"]["pickup_count"].sum()) == 17
    assert monday["zone_totals"]["pickup_zone_id"].nunique() == 3


def test_empty_query_aggregation_returns_explicit_empty_result(zone_lookup):
    analytics = aggregate_demand_analytics(pd.DataFrame(columns=GOLD_COLUMNS), zone_lookup)
    assert analytics["empty"] is True
    assert analytics["total_pickups"] == 0
    assert analytics["ranking"].empty
    assert analytics["selected_zone"] is None


def test_long_range_trend_is_monthly_and_reports_partial_boundary_coverage():
    dates = pd.date_range("2022-01-15", "2022-04-10", freq="D")
    daily = pd.DataFrame({"date": dates, "pickups": [100] * len(dates)})

    trend, grain = demand_trend_series(daily, "2022-01-15", "2022-04-10")

    assert grain == "monthly"
    assert trend.observed_dates.tolist() == [17, 28, 31, 10]
    assert trend.expected_dates.tolist() == [17, 28, 31, 10]
    assert trend.pickups.tolist() == [1700, 2800, 3100, 1000]


def test_unmapped_zone_ids_are_reported_and_excluded_from_rankings(demand_rows, zone_lookup):
    data = pd.concat([
        demand_rows,
        pd.DataFrame({"pickup_hour": [pd.Timestamp("2022-01-03 00:00")],
                      "pickup_zone_id": [999], "pickup_count": [500]}),
    ], ignore_index=True)

    analytics = aggregate_demand_analytics(data, zone_lookup)

    assert analytics["unmapped_zone_ids"] == [999]
    assert 999 not in set(analytics["ranking"].zone_id)
    assert analytics["total_pickups"] == 38
