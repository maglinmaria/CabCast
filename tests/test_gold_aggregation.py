import pandas as pd

from src.processing.gold_aggregation import aggregate_month


def test_aggregates_pickups_by_hour_and_zone():
    silver = pd.DataFrame({
        "pickup_datetime": ["2019-01-01 00:01", "2019-01-01 00:59", "2019-01-01 01:00"],
        "pickup_zone_id": [1, 1, 2],
    })

    gold = aggregate_month(silver, 2019, 1, [1, 2])

    assert list(gold.columns) == ["pickup_hour", "pickup_zone_id", "pickup_count"]
    assert len(gold) == 31 * 24 * 2
    assert gold.loc[(gold.pickup_hour == pd.Timestamp("2019-01-01 00:00")) & (gold.pickup_zone_id == 1), "pickup_count"].item() == 2
    assert gold.loc[(gold.pickup_hour == pd.Timestamp("2019-01-01 01:00")) & (gold.pickup_zone_id == 2), "pickup_count"].item() == 1


def test_zero_pickup_zone_hour_combinations_are_retained():
    silver = pd.DataFrame({
        "pickup_datetime": ["2020-02-01 10:10"],
        "pickup_zone_id": [1],
    })

    gold = aggregate_month(silver, 2020, 2, [1, 2, 3])

    zero_demand = gold.loc[(gold.pickup_hour == pd.Timestamp("2020-02-01 10:00")) & (gold.pickup_zone_id.isin([2, 3]))]
    assert len(zero_demand) == 2
    assert zero_demand.pickup_count.eq(0).all()
    assert len(gold) == 29 * 24 * 3


def test_month_boundary_pickups_are_assigned_to_their_calendar_month():
    silver = pd.DataFrame({
        "pickup_datetime": ["2021-03-31 23:59:00", "2021-04-01 00:00:00"],
        "pickup_zone_id": [1, 1],
    })

    march = aggregate_month(silver, 2021, 3, [1])

    assert march.pickup_count.sum() == 1
    assert march.loc[march.pickup_hour == pd.Timestamp("2021-03-31 23:00"), "pickup_count"].item() == 1
    assert march.pickup_hour.max() == pd.Timestamp("2021-03-31 23:00")
