import json

import pandas as pd
import pytest

from src.dashboard.covid_demand_replay import (
    PHASE_LABELS,
    compare_period_aggregates,
    find_matching_saved_drift_report,
    load_evaluation_comparison,
    period_bounds,
    replay_feature_drift,
    sample_feature_period,
)
from src.processing.feature_engineering import FEATURE_COLUMNS


LOOKUP = [
    {"LocationID": 10, "Borough": "Manhattan", "Zone": "Alpha"},
    {"LocationID": 20, "Borough": "Queens", "Zone": "Beta"},
    {"LocationID": 264, "Borough": "Unknown", "Zone": "N/A"},
]


def _gold_tables(dates, daily_counts, zone_counts, hourly_counts):
    dates = pd.to_datetime(dates)
    daily = pd.DataFrame({"date": dates, "pickup_count": daily_counts})
    return {
        "daily": daily,
        "hourly": pd.DataFrame({"hour": [0, 12], "pickup_count": hourly_counts}),
        "day_hour": pd.DataFrame({
            "date": [dates[0], dates[0], dates[-1], dates[-1]],
            "hour": [0, 12, 0, 12],
            "pickup_count": [10, 20, 30, 40],
        }),
        "zone_totals": pd.DataFrame({
            "pickup_zone_id": [10, 20],
            "pickup_count": zone_counts,
        }),
        "zone_hourly": pd.DataFrame({
            "pickup_zone_id": [10, 10, 20, 20],
            "hour": [0, 12, 0, 12],
            "pickup_count": [10, 20, 30, 40],
        }),
        "source_rows": int(sum(daily_counts)),
    }


@pytest.fixture
def period_tables():
    return {
        PHASE_LABELS[0]: _gold_tables(
            ["2019-01-01", "2019-01-02"], [100, 120], [120, 100], [40, 60],
        ),
        PHASE_LABELS[1]: _gold_tables(
            ["2020-01-01", "2020-01-02"], [50, 60], [40, 70], [20, 30],
        ),
        PHASE_LABELS[2]: _gold_tables(
            ["2021-01-01", "2021-01-02", "2022-01-01", "2022-01-02"],
            [80, 100, 90, 110], [200, 180], [80, 110],
        ),
    }


def test_period_definitions_cover_pre_pandemic_pandemic_and_recovery():
    assert len(PHASE_LABELS) == 3
    assert period_bounds(PHASE_LABELS[0]) == (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31"))
    assert period_bounds(PHASE_LABELS[1]) == (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31"))
    assert period_bounds(PHASE_LABELS[2]) == (pd.Timestamp("2021-01-01"), pd.Timestamp("2022-12-31"))
    with pytest.raises(ValueError, match="Unknown historical demand phase"):
        period_bounds("2023")


def test_overall_borough_and_zone_aggregates_are_normalized_and_filtered(period_tables):
    result = compare_period_aggregates(period_tables, LOOKUP, ["Manhattan", "Queens", "Unknown"], PHASE_LABELS[0])

    overall = result["overall"].set_index("period")
    assert overall.loc[PHASE_LABELS[0], "average_daily_pickups"] == pytest.approx(110)
    assert overall.loc[PHASE_LABELS[1], "average_daily_pickups"] == pytest.approx(55)
    assert overall.loc[PHASE_LABELS[2], "average_daily_pickups"] == pytest.approx(95)
    assert overall.loc[PHASE_LABELS[1], "percentage_change"] == pytest.approx(-50)

    borough = result["borough"].set_index(["period", "Borough"])
    assert borough.loc[(PHASE_LABELS[0], "Manhattan"), "average_daily_pickups"] == pytest.approx(60)
    assert borough.loc[(PHASE_LABELS[1], "Manhattan"), "average_daily_pickups"] == pytest.approx(20)
    assert borough.loc[(PHASE_LABELS[1], "Manhattan"), "percentage_change"] == pytest.approx(-200 / 3)
    assert set(result["zones"]["Borough"]) == {"Manhattan", "Queens"}
    assert 264 not in set(result["zones"]["LocationID"])


def test_hourly_and_weekday_patterns_are_aggregated_from_gold(period_tables):
    result = compare_period_aggregates(period_tables, LOOKUP, ["Manhattan", "Queens"], PHASE_LABELS[0])
    hourly = result["hourly"].loc[result["hourly"]["period"].eq(PHASE_LABELS[0])].set_index("hour")
    assert hourly.loc[0, "average_daily_pickups"] == pytest.approx(20)
    assert hourly.loc[12, "average_daily_pickups"] == pytest.approx(30)
    weekday = result["weekday"].loc[result["weekday"]["period"].eq(PHASE_LABELS[0])]
    assert set(weekday["weekday"]) == {1, 2}  # The fixture spans Tuesday and Wednesday.
    assert weekday.set_index("weekday").loc[1, "average_daily_pickups"] == pytest.approx(30)
    assert weekday.set_index("weekday").loc[2, "average_daily_pickups"] == pytest.approx(70)


def test_missing_zone_records_remain_missing_not_zero(period_tables):
    period_tables[PHASE_LABELS[1]]["zone_totals"] = period_tables[PHASE_LABELS[1]]["zone_totals"].iloc[:1]
    result = compare_period_aggregates(period_tables, LOOKUP, ["Manhattan", "Queens"], PHASE_LABELS[0])
    missing = result["zones"].loc[
        result["zones"]["period"].eq(PHASE_LABELS[1]) & result["zones"]["LocationID"].eq(20)
    ]
    assert missing.empty


def _feature_partition(path, year, month, offset):
    count = 60
    frame = pd.DataFrame({
        "pickup_hour": pd.date_range(f"{year}-{month:02d}-01", periods=count, freq="h"),
        "pickup_zone_id": [10] * count,
        "pickup_count": [float(index + offset) for index in range(count)],
        "hour": [(index + offset) % 24 for index in range(count)],
        "day_of_week": [(index // 24) % 7 for index in range(count)],
        "month": [month] * count,
        "is_weekend": [index % 7 >= 5 for index in range(count)],
        "is_holiday": [False] * count,
        "lag_1h": [float(index + offset) for index in range(count)],
        "lag_24h": [float(index + offset * 2) for index in range(count)],
        "lag_168h": [float(index + offset * 3) for index in range(count)],
        "rolling_24h_mean": [float(index + offset) for index in range(count)],
        "rolling_168h_mean": [float(index + offset) for index in range(count)],
    })
    missing = set(FEATURE_COLUMNS).difference(frame.columns)
    for column in missing:
        frame[column] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def test_feature_sample_is_bounded_zone_scoped_and_drift_uses_existing_monitor(tmp_path):
    _feature_partition(tmp_path / "year=2019" / "month=01" / "part-00000.parquet", 2019, 1, 0)
    _feature_partition(tmp_path / "year=2020" / "month=01" / "part-00000.parquet", 2020, 1, 1000)

    sample, metadata = sample_feature_period(tmp_path, [2019], [10], rows_per_partition=30)
    assert len(sample) == 30
    assert metadata["source_rows_after_zone_filter"] == 60
    assert metadata["sample_rows"] == 30

    result = replay_feature_drift(
        PHASE_LABELS[0], PHASE_LABELS[1], [10], tmp_path, rows_per_partition=40,
    )
    report = result["report"]
    assert report["monitoring_type"] == "feature_data_drift"
    assert report["scope"] == "historical_batch_comparison"
    assert report["real_time_monitoring"] is False
    assert report["report_path"] is None
    scores = pd.DataFrame(report["feature_scores"]).set_index("feature")
    assert scores.loc["lag_1h", "method"] == "population_stability_index"
    assert scores.loc["lag_1h", "score"] > 0
    assert scores.loc["hour", "method"] == "total_variation_distance"


def test_missing_persisted_monitor_report_is_explicit(tmp_path):
    assert find_matching_saved_drift_report(tmp_path / "missing", [2019], [2020]) is None
    report_dir = tmp_path / "drift"
    report_dir.mkdir()
    assert find_matching_saved_drift_report(report_dir, [2019], [2020]) is None
    saved = {
        "monitoring_type": "feature_data_drift",
        "comparison_periods": {
            "reference": {"start": "2019-01-01T00:00:00", "end": "2019-12-31T23:00:00"},
            "comparison": {"start": "2020-01-01T00:00:00", "end": "2020-12-31T23:00:00"},
        },
    }
    (report_dir / "data_drift_example.json").write_text(json.dumps(saved), encoding="utf-8")
    match = find_matching_saved_drift_report(report_dir, [2019], [2020])
    assert match is not None
    assert match["monitoring_type"] == "feature_data_drift"


def test_archived_evaluation_loader_uses_only_reported_metrics(tmp_path):
    validation = tmp_path / "lightgbm_validation_2021.json"
    final = tmp_path / "lightgbm_final_test_2022.json"
    validation.write_text(json.dumps({
        "protocol": {"validation_year": 2021},
        "metrics": {"overall": {"lightgbm": {"n": 25, "mae": 2.5, "rmse": 8.5, "wape_percent": 20.2}}},
    }), encoding="utf-8")
    final.write_text(json.dumps({
        "period": "2022-01 through 2022-12",
        "rows_scored": 40,
        "model_retrained_or_tuned_on_test": False,
        "overall": {"lightgbm": {"n": 40, "mae": 3.2, "rmse": 11.4, "wape_percent": 20.1}},
    }), encoding="utf-8")

    result = load_evaluation_comparison(validation, final)

    assert result["year"].tolist() == ["2021", "2022"]
    assert result["evaluation_role"].tolist() == ["Validation", "Final holdout"]
    assert result["mae"].tolist() == [2.5, 3.2]
    assert result["rows"].tolist() == [25, 40]
