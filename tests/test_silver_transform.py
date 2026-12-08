import pandas as pd
import pytest

from src.processing.silver_transform import clean_month


@pytest.mark.parametrize(
    "columns",
    [
        {
            "tpep_pickup_datetime": ["2020-01-01 10:00:00"],
            "tpep_dropoff_datetime": ["2020-01-01 10:20:00"],
            "PULocationID": [132],
            "DOLocationID": [230],
            "passenger_count": [2],
            "trip_distance": [3.5],
            "fare_amount": [12.0],
            "total_amount": [17.0],
            "congestion_surcharge": [2.5],
        },
        {
            "Tpep_Pickup_Datetime": ["2022-06-01 10:00:00"],
            "Tpep_Dropoff_Datetime": ["2022-06-01 10:20:00"],
            "PUlocationID": [132],
            "DOlocationID": [230],
            "passenger_count": [1],
            "trip_distance": [2.0],
            "fare_amount": [9.0],
            "total_amount": [13.0],
            "Airport_fee": [1.25],
        },
    ],
)
def test_schema_variants_standardize_to_same_columns(columns):
    cleaned, rejected = clean_month(pd.DataFrame(columns))

    assert rejected == 0
    assert list(cleaned.columns) == [
        "pickup_datetime", "dropoff_datetime", "pickup_zone_id", "dropoff_zone_id",
        "passenger_count", "trip_distance", "fare_amount", "total_amount",
    ]
    assert len(cleaned) == 1


def test_rejects_invalid_timestamp_duration_zone_passengers_and_negative_amounts():
    base = {
        "tpep_pickup_datetime": ["2020-01-01 10:00", "2020-01-01 10:00", "bad", "2020-01-01 10:00", "2020-01-01 10:00", "2020-01-01 10:00"],
        "tpep_dropoff_datetime": ["2020-01-01 10:20", "2020-01-01 09:59", "2020-01-01 10:20", "2020-01-01 10:20", "2020-01-01 10:20", "2020-01-01 10:20"],
        "PULocationID": [132, 132, 132, 0, 132, 132],
        "DOLocationID": [230, 230, 230, 230, 230, 230],
        "passenger_count": [1, 1, 1, 1, 7, 1],
        "trip_distance": [3.0, 3.0, 3.0, 3.0, 3.0, -1.0],
        "fare_amount": [10.0] * 6,
        "total_amount": [12.0] * 6,
    }

    cleaned, rejected = clean_month(pd.DataFrame(base))

    assert len(cleaned) == 1
    assert rejected == 5


def test_rejects_trip_longer_than_24_hours_and_negative_fare_or_total():
    frame = pd.DataFrame({
        "pickup_datetime": ["2020-01-01", "2020-01-01", "2020-01-01"],
        "dropoff_datetime": ["2020-01-01 00:30", "2020-01-01 00:30", "2020-01-02 01:00"],
        "pickup_zone_id": [1, 1, 1], "dropoff_zone_id": [2, 2, 2],
        "passenger_count": [1, 1, 1], "trip_distance": [1, 1, 1],
        "fare_amount": [-1, 1, 1], "total_amount": [2, -1, 2],
    })

    cleaned, rejected = clean_month(frame)

    assert cleaned.empty
    assert rejected == 3
