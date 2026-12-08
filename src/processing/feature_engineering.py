"""Build calendar, lag, and past-only rolling features from Gold demand."""

import calendar
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

BASE_DIR = Path("/opt/airflow/data")
GOLD_DIR = BASE_DIR / "gold"
FEATURE_DIR = BASE_DIR / "features"
GOLD_COLUMNS = ["pickup_hour", "pickup_zone_id", "pickup_count"]
FEATURE_COLUMNS = [
    *GOLD_COLUMNS,
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_24h_mean",
    "rolling_168h_mean",
]
MAX_HISTORY_HOURS = 168


def _observed(day: date) -> date:
    """Return the weekday observed for a federal holiday falling on a weekend."""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    weeks = calendar.monthcalendar(year, month)
    return date(year, month, [week[weekday] for week in weeks if week[weekday]][occurrence - 1])


def _last_weekday(year: int, month: int, weekday: int) -> date:
    weeks = calendar.monthcalendar(year, month)
    return date(year, month, [week[weekday] for week in weeks if week[weekday]][-1])


def us_federal_holidays(start_year: int, end_year: int):
    """Observed US federal holidays (including Juneteenth from 2021 onward)."""
    holidays = set()
    for year in range(start_year - 1, end_year + 2):
        fixed_days = [date(year, 1, 1), date(year, 7, 4), date(year, 11, 11), date(year, 12, 25)]
        if year >= 2021:
            fixed_days.append(date(year, 6, 19))
        holidays.update(_observed(day) for day in fixed_days)
        holidays.update({
            _nth_weekday(year, 1, 0, 3),   # Martin Luther King Jr. Day
            _nth_weekday(year, 2, 0, 3),   # Washington's Birthday
            _last_weekday(year, 5, 0),     # Memorial Day
            _nth_weekday(year, 9, 0, 1),   # Labor Day
            _nth_weekday(year, 10, 0, 2),  # Columbus Day
            _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        })
    return holidays


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add per-zone features using only target values from earlier hours.

    Missing lag values at the start of available history remain null. Rolling
    means use whatever past observations are available, up to their window.
    """
    missing = set(GOLD_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Gold input is missing required columns: {', '.join(sorted(missing))}")

    features = frame[GOLD_COLUMNS].copy()
    features["pickup_hour"] = pd.to_datetime(features["pickup_hour"], errors="raise")
    features["pickup_zone_id"] = pd.to_numeric(features["pickup_zone_id"], errors="raise").astype("int16")
    features["pickup_count"] = pd.to_numeric(features["pickup_count"], errors="raise")
    if features["pickup_hour"].isna().any() or features.duplicated(["pickup_hour", "pickup_zone_id"]).any():
        raise ValueError("Gold input must have non-null, unique pickup_hour and pickup_zone_id keys")

    features = features.sort_values(["pickup_zone_id", "pickup_hour"]).reset_index(drop=True)
    features["hour"] = features["pickup_hour"].dt.hour.astype("int8")
    features["day_of_week"] = features["pickup_hour"].dt.dayofweek.astype("int8")
    features["month"] = features["pickup_hour"].dt.month.astype("int8")
    features["is_weekend"] = features["day_of_week"].isin([5, 6])
    if len(features):
        holidays = us_federal_holidays(
            int(features["pickup_hour"].dt.year.min()),
            int(features["pickup_hour"].dt.year.max()),
        )
        features["is_holiday"] = features["pickup_hour"].dt.date.isin(holidays)
    else:
        features["is_holiday"] = pd.Series(dtype=bool)

    by_zone = features.groupby("pickup_zone_id", sort=False)["pickup_count"]
    for lag in (1, 24, 168):
        features[f"lag_{lag}h"] = by_zone.shift(lag)
    features["rolling_24h_mean"] = by_zone.transform(
        lambda values: values.shift(1).rolling(window=24, min_periods=1).mean()
    )
    features["rolling_168h_mean"] = by_zone.transform(
        lambda values: values.shift(1).rolling(window=168, min_periods=1).mean()
    )
    return features.sort_values(["pickup_hour", "pickup_zone_id"]).reset_index(drop=True)[FEATURE_COLUMNS]


def _validate_gold_month(frame: pd.DataFrame, year: int, month: int, expected_zones=None):
    missing = set(GOLD_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Gold input is missing required columns: {', '.join(sorted(missing))}")
    if frame["pickup_hour"].isna().any():
        raise ValueError(f"Gold input contains missing timestamps for {year}-{month:02d}")

    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    timestamps = pd.to_datetime(frame["pickup_hour"], errors="raise")
    if timestamps.lt(start).any() or timestamps.ge(end).any() or timestamps.ne(timestamps.dt.floor("h")).any():
        raise ValueError(f"Gold input contains timestamps outside the hourly partition {year}-{month:02d}")
    if frame.duplicated(["pickup_hour", "pickup_zone_id"]).any():
        raise ValueError(f"Gold input contains duplicate hour-zone keys for {year}-{month:02d}")

    zone_ids = sorted(pd.to_numeric(frame["pickup_zone_id"], errors="raise").astype(int).unique().tolist())
    if expected_zones is not None and zone_ids != expected_zones:
        raise ValueError(f"Gold zone IDs changed in {year}-{month:02d}")
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    expected_rows = len(hours) * len(zone_ids)
    if len(frame) != expected_rows or timestamps.nunique() != len(hours):
        raise ValueError(f"Gold hourly-zone grid is incomplete for {year}-{month:02d}")
    if frame["pickup_count"].isna().any() or (pd.to_numeric(frame["pickup_count"], errors="raise") < 0).any():
        raise ValueError(f"Gold input contains invalid pickup counts for {year}-{month:02d}")
    return zone_ids


def _feature_path(year: int, month: int) -> Path:
    return FEATURE_DIR / f"year={year}" / f"month={month:02d}" / "part-00000.parquet"


def run_feature_engineering():
    """Build 2019–2022 monthly features, retaining only 168 hours of history."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.DataFrame(columns=GOLD_COLUMNS)
    expected_zones = None
    summaries = []

    for year in range(2019, 2023):
        for month in range(1, 13):
            label = f"{year}-{month:02d}"
            source = GOLD_DIR / f"year={year}" / f"month={month:02d}" / "part-00000.parquet"
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"Gold Parquet file is missing or empty for {label}: {source}")

            logging.info("Reading Gold month %s: %s", label, source)
            current = pd.read_parquet(source, columns=GOLD_COLUMNS)
            expected_zones = _validate_gold_month(current, year, month, expected_zones)
            combined = pd.concat([history, current], ignore_index=True)
            featured = build_features(combined)
            start = pd.Timestamp(year=year, month=month, day=1)
            end = start + pd.offsets.MonthBegin(1)
            monthly_features = featured.loc[
                featured["pickup_hour"].ge(start) & featured["pickup_hour"].lt(end)
            ].copy()
            if len(monthly_features) != len(current):
                raise ValueError(f"Feature row count changed for {label}")

            destination = _feature_path(year, month)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = destination.with_suffix(destination.suffix + ".part")
            try:
                monthly_features.to_parquet(temporary_path, index=False)
                temporary_path.replace(destination)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()

            null_lags = {
                name: int(monthly_features[name].isna().sum())
                for name in ("lag_1h", "lag_24h", "lag_168h")
            }
            logging.info(
                "Features written for %s: rows=%d missing_lags=%s path=%s",
                label, len(monthly_features), null_lags, destination,
            )
            summaries.append({"month": label, "rows": len(monthly_features), "path": str(destination)})

            history = (
                combined.sort_values(["pickup_zone_id", "pickup_hour"])
                .groupby("pickup_zone_id", group_keys=False, sort=False)
                .tail(MAX_HISTORY_HOURS)[GOLD_COLUMNS]
                .reset_index(drop=True)
            )

    logging.info("Feature engineering complete: %d monthly files written", len(summaries))
    return summaries
