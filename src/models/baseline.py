"""Naive weekly seasonal baseline for hourly zone demand."""

import pandas as pd

TARGET_COLUMN = "pickup_count"
BASELINE_FEATURE = "lag_168h"
PREDICTION_COLUMN = "prediction"


def baseline_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Return actuals and last-week predictions, preserving null predictions.

    Each row predicts its current pickup count with the same zone's demand at
    the same hour one week earlier. Missing historical lags remain null for
    the evaluation layer to exclude safely.
    """
    required = {"pickup_hour", "pickup_zone_id", TARGET_COLUMN, BASELINE_FEATURE}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Feature input is missing required columns: {', '.join(sorted(missing))}")

    result = frame[["pickup_hour", "pickup_zone_id", TARGET_COLUMN, BASELINE_FEATURE]].copy()
    result["pickup_hour"] = pd.to_datetime(result["pickup_hour"], errors="raise")
    result["hour"] = (
        pd.to_numeric(frame["hour"], errors="coerce")
        if "hour" in frame.columns
        else result["pickup_hour"].dt.hour
    )
    result["actual"] = pd.to_numeric(result[TARGET_COLUMN], errors="coerce")
    result[PREDICTION_COLUMN] = pd.to_numeric(result[BASELINE_FEATURE], errors="coerce")
    return result[["pickup_hour", "pickup_zone_id", "hour", "actual", PREDICTION_COLUMN]]
