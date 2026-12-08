"""Build and serve next-day forecasts with the registered CabCast model.

The training pipeline supports daily forecast origins after the 23:00 bucket
closes. This service requires that origin, then uses the observed origin row
and target-aligned 168-hour lag rows. It does not fill gaps or read target-day
demand data. It requires a complete 169-hour zone grid through the origin for
all zones in the model's taxi zone lookup. The repository's feature partitions
currently end in 2022-12; origins without complete historical coverage fail.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from numbers import Integral
from typing import Iterable
from itertools import product

import numpy as np
import pandas as pd

from src.models.model_loader import (
    RegisteredDemandModel,
    load_registered_model,
    predict_pickups,
)
from src.models.uncertainty import (
    UncertaintyModelBundle,
    load_uncertainty_bundle,
    predict_uncertainty_intervals,
)
from src.models.train import (
    FEATURE_COLUMNS as TRAIN_FEATURE_COLUMNS,
    FEATURE_DIR as DEFAULT_FEATURE_DIR,
    MODEL_FEATURES,
    _monthly_path,
    build_direct_horizon_samples,
)
from src.processing.feature_engineering import us_federal_holidays

LOGGER = logging.getLogger(__name__)


class InsufficientHistoryError(ValueError):
    """Required engineered historical rows are absent or unusable."""


class InvalidForecastRequest(ValueError):
    """Forecast origin or requested zones do not match the model contract."""


class InvalidZoneType(TypeError):
    """A requested taxi zone ID is not an integer."""


class ModelUnavailableError(RuntimeError):
    """The registered model or required model metadata could not be loaded."""


def validate_origin_timestamp(origin_timestamp: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Require a naive hourly timestamp at the model's trained 23:00 origin."""
    try:
        origin = pd.Timestamp(origin_timestamp)
    except (TypeError, ValueError) as exc:
        raise InvalidForecastRequest(f"Invalid forecast origin timestamp: {origin_timestamp!r}") from exc
    if pd.isna(origin):
        raise InvalidForecastRequest("Forecast origin timestamp cannot be null")
    if origin.tz is not None:
        raise InvalidForecastRequest("Forecast origin must be timezone-naive to match stored feature timestamps")
    if origin.minute or origin.second or origin.microsecond or origin.nanosecond:
        raise InvalidForecastRequest("Forecast origin must be aligned to an exact hourly bucket")
    if origin.hour != 23:
        raise InvalidForecastRequest("This model is trained for daily origins after the 23:00 bucket closes")
    return origin


def generate_forecast_timestamps(origin_timestamp: str | datetime | pd.Timestamp) -> list[pd.Timestamp]:
    """Return the next 24 target hours for a trained daily forecast origin."""
    origin = validate_origin_timestamp(origin_timestamp)
    return [origin + pd.Timedelta(hours=step) for step in range(1, 25)]


def _validate_zone_ids(zone_ids: Iterable[int], allowed_zone_ids: Iterable[int]) -> list[int]:
    if isinstance(zone_ids, (str, bytes)):
        raise InvalidZoneType("zone_ids must be an iterable of integer taxi zone IDs")
    try:
        requested = list(zone_ids)
    except TypeError as exc:
        raise InvalidZoneType("zone_ids must be an iterable of integer taxi zone IDs") from exc
    if not requested:
        raise InvalidForecastRequest("At least one taxi zone ID is required")
    normalized: list[int] = []
    for value in requested:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Integral, np.integer)):
            raise InvalidZoneType(f"Taxi zone IDs must be integers; received {value!r}")
        normalized.append(int(value))
    if len(set(normalized)) != len(normalized):
        raise InvalidForecastRequest("Requested taxi zone IDs must be unique")
    allowed = frozenset(int(value) for value in allowed_zone_ids)
    unknown = sorted(set(normalized).difference(allowed))
    if unknown:
        raise InvalidForecastRequest(f"Unknown taxi zone ID(s) outside the training zone lookup: {unknown}")
    return normalized


def _month_starts(start: pd.Timestamp, end: pd.Timestamp):
    current = start.normalize().replace(day=1)
    last = end.normalize().replace(day=1)
    while current <= last:
        yield current
        current = current + pd.offsets.MonthBegin(1)


def _read_historical_rows(
    feature_dir: Path,
    origin: pd.Timestamp,
    needed_timestamps: set[pd.Timestamp],
    valid_zone_ids: Iterable[int],
) -> pd.DataFrame:
    """Read and validate the full historical zone-hour grid through origin."""
    earliest = min(needed_timestamps)
    if any(timestamp > origin for timestamp in needed_timestamps):
        raise ValueError("Internal request included a historical timestamp after the forecast origin")
    pieces = []
    for month_start in _month_starts(earliest, origin):
        path = _monthly_path(feature_dir, month_start.year, month_start.month)
        if not path.is_file() or not path.stat().st_size:
            raise InsufficientHistoryError(
                f"Required engineered feature partition is missing or empty: {path}"
            )
        # The upper predicate prevents future rows in the origin month's
        # partition from entering the service's input frame.
        try:
            part = pd.read_parquet(
                path,
                columns=TRAIN_FEATURE_COLUMNS,
                filters=[
                    ("pickup_hour", ">=", earliest.to_pydatetime()),
                    ("pickup_hour", "<=", origin.to_pydatetime()),
                ],
            )
        except Exception as exc:
            raise InsufficientHistoryError(
                f"Unable to read required feature columns with a bounded-time filter from {path}: {exc}"
            ) from exc
        if not part.empty:
            part = part.copy()
            try:
                part["pickup_hour"] = pd.to_datetime(part["pickup_hour"], errors="raise")
            except (TypeError, ValueError) as exc:
                raise InsufficientHistoryError(
                    f"Historical feature partition contains an invalid pickup_hour: {path}"
                ) from exc
            # Filters may return unrelated hours in the bounded past interval;
            # retain in-range rows so off-hour/unknown-zone corruption is visible.
            pieces.append(part)
    if not pieces:
        raise InsufficientHistoryError(
            f"No engineered history was found for the requested zones from {earliest} through {origin}"
        )
    history = pd.concat(pieces, ignore_index=True)
    if history[["pickup_hour", "pickup_zone_id"]].isna().any().any():
        raise InsufficientHistoryError("Historical feature keys contain null timestamps or zone IDs")
    if getattr(history["pickup_hour"].dt, "tz", None) is not None:
        raise InsufficientHistoryError("Historical feature timestamps must be timezone-naive")
    if history["pickup_hour"].lt(earliest).any() or history["pickup_hour"].gt(origin).any():
        raise InsufficientHistoryError("Historical feature partition returned rows outside the allowed origin window")
    off_hour = history["pickup_hour"].ne(history["pickup_hour"].dt.floor("h"))
    if off_hour.any():
        examples = history.loc[off_hour, "pickup_hour"].head(3).astype(str).tolist()
        raise InsufficientHistoryError(f"Historical data contains non-hourly timestamps: {examples}")
    if not pd.api.types.is_integer_dtype(history["pickup_zone_id"].dtype):
        raise InsufficientHistoryError("Historical pickup_zone_id must have an integer dtype")
    duplicate = history.duplicated(["pickup_hour", "pickup_zone_id"], keep=False)
    if duplicate.any():
        examples = history.loc[duplicate, ["pickup_hour", "pickup_zone_id"]].head(3).to_dict("records")
        raise InsufficientHistoryError(f"Historical features contain duplicate zone-hour records: {examples}")

    valid_zones = frozenset(int(zone) for zone in valid_zone_ids)
    found_zones = set(history["pickup_zone_id"].astype(int).unique())
    unexpected_zones = sorted(found_zones.difference(valid_zones))
    if unexpected_zones:
        raise InsufficientHistoryError(
            f"Historical features contain unexpected taxi zone ID(s): {unexpected_zones[:10]}"
        )

    expected = set(product(sorted(needed_timestamps), sorted(valid_zones)))
    found = set(zip(history["pickup_hour"], history["pickup_zone_id"].astype(int)))
    missing = sorted(expected.difference(found))
    if missing:
        preview = ", ".join(f"({time}, zone {zone})" for time, zone in missing[:5])
        suffix = " ..." if len(missing) > 5 else ""
        raise InsufficientHistoryError(
            f"Missing {len(missing)} historical hourly zone record(s) in the required 169-hour window: "
            f"{preview}{suffix}. Restore/rebuild the affected feature partition before forecasting."
        )

    value_columns = (
        "pickup_count", "lag_1h", "lag_24h", "lag_168h",
        "rolling_24h_mean", "rolling_168h_mean",
    )
    for column in value_columns:
        values = pd.to_numeric(history[column], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        if column == "pickup_count":
            if not np.isfinite(values).all() or (values < 0).any():
                raise InsufficientHistoryError(
                    "Historical pickup_count must be present, finite, and nonnegative for every zone-hour"
                )
        elif np.isinf(values).any() or (values[np.isfinite(values)] < 0).any():
            raise InsufficientHistoryError(
                f"Historical {column} contains an infinite or negative feature value"
            )
    return history


def validate_forecast_results(result: pd.DataFrame, expected_rows: int) -> pd.DataFrame:
    """Reject incomplete, malformed, non-finite, or negative forecast output."""
    required = [
        "forecast_timestamp", "pickup_zone_id", "predicted_pickup_count",
        "model_name", "model_version",
    ]
    missing = [column for column in required if column not in result.columns]
    if missing:
        raise ValueError(f"Forecast output is missing required columns: {', '.join(missing)}")
    if len(result) != expected_rows:
        raise ValueError(f"Forecast output has {len(result)} rows; expected {expected_rows}")
    if result[required].isna().any().any():
        raise ValueError("Forecast output contains null timestamps, zone IDs, predictions, or model metadata")
    try:
        prediction = pd.to_numeric(result["predicted_pickup_count"], errors="raise").to_numpy(dtype="float64")
    except (TypeError, ValueError) as exc:
        raise ValueError("Forecast predictions must be numeric pickup counts") from exc
    if not np.isfinite(prediction).all():
        raise ValueError("Forecast predictions contain non-finite pickup counts")
    if (prediction < 0).any():
        raise ValueError("Forecast predictions contain negative pickup counts")
    timestamps = pd.to_datetime(result["forecast_timestamp"], errors="coerce")
    if timestamps.isna().any() or timestamps.dt.tz is not None:
        raise ValueError("Forecast timestamps must be present and timezone-naive")
    if timestamps.ne(timestamps.dt.floor("h")).any():
        raise ValueError("Forecast timestamps must align to exact hourly buckets")
    if {"predicted_lower", "predicted_upper"}.issubset(result.columns):
        lower = pd.to_numeric(result["predicted_lower"], errors="coerce").to_numpy(dtype="float64")
        upper = pd.to_numeric(result["predicted_upper"], errors="coerce").to_numpy(dtype="float64")
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise ValueError("Forecast uncertainty bounds contain non-finite values")
        if (lower < 0).any() or (upper < 0).any():
            raise ValueError("Forecast uncertainty bounds contain negative values")
        if (lower > prediction + 1e-9).any() or (upper + 1e-9 < prediction).any():
            raise ValueError("Forecast uncertainty bounds must bracket predicted_pickup_count")
    return result


def _build_model_features(
    origin: pd.Timestamp,
    target_timestamps: list[pd.Timestamp],
    zone_ids: list[int],
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Use the training sample builder to assemble target and origin features."""
    origin_rows = history.loc[history["pickup_hour"].eq(origin)].copy()
    origin_rows = origin_rows.loc[origin_rows["pickup_zone_id"].isin(zone_ids)]
    historical_index = history.set_index(["pickup_hour", "pickup_zone_id"])
    holidays = us_federal_holidays(
        min(timestamp.year for timestamp in target_timestamps),
        max(timestamp.year for timestamp in target_timestamps),
    )

    # In the training builder, pickup_count is the target label and is never a
    # model feature. Keep it explicitly null rather than inventing a future
    # target. lag_168h below is read from an observed historical feature row.
    future_rows = []
    for target in target_timestamps:
        lag_timestamp = target - pd.Timedelta(hours=168)
        for zone in zone_ids:
            lag_value = historical_index.loc[(lag_timestamp, zone), "pickup_count"]
            future_rows.append({
                "pickup_hour": target,
                "pickup_zone_id": zone,
                "pickup_count": np.nan,
                "day_of_week": target.dayofweek,
                "month": target.month,
                "is_weekend": target.dayofweek in (5, 6),
                "is_holiday": target.date() in holidays,
                "lag_1h": np.nan,
                "lag_24h": np.nan,
                "lag_168h": float(lag_value),
                "rolling_24h_mean": np.nan,
                "rolling_168h_mean": np.nan,
            })
    future = pd.DataFrame(future_rows, columns=TRAIN_FEATURE_COLUMNS)
    samples = build_direct_horizon_samples(future, history=origin_rows)
    if len(samples) != len(target_timestamps) * len(zone_ids):
        raise InsufficientHistoryError("Training feature builder did not produce the complete forecast grid")
    return samples.loc[:, MODEL_FEATURES]


def forecast_next_24_hours(
    origin_timestamp: str | datetime | pd.Timestamp,
    zone_ids: Iterable[int],
    *,
    feature_dir: Path = DEFAULT_FEATURE_DIR,
    model: RegisteredDemandModel | None = None,
    include_uncertainty: bool = False,
    uncertainty_bundle: UncertaintyModelBundle | None = None,
) -> pd.DataFrame:
    """Forecast 24 hourly pickup counts for the requested zones.

    ``origin_timestamp`` identifies the last completed 23:00 feature bucket.
    If ``model`` is omitted, the registered model loader fetches the active
    Champion version. When ``include_uncertainty`` is True, calibrated
    lower/upper intervals from ``src.models.uncertainty`` are attached.
    """
    origin = validate_origin_timestamp(origin_timestamp)
    if model is None:
        try:
            model = load_registered_model()
        except Exception as exc:
            raise ModelUnavailableError("Registered CabCast model could not be loaded") from exc
    if include_uncertainty and uncertainty_bundle is None:
        try:
            uncertainty_bundle = load_uncertainty_bundle()
        except Exception as exc:
            raise ModelUnavailableError("Uncertainty quantile models or calibration could not be loaded") from exc
    requested_zones = _validate_zone_ids(zone_ids, model.valid_zone_ids)
    targets = generate_forecast_timestamps(origin)
    # The origin's 168-hour lag and rolling window require 168 preceding
    # buckets; target-aligned weekly lags are included in this same interval.
    required_timestamps = set(pd.date_range(origin - pd.Timedelta(hours=168), origin, freq="h"))
    history = _read_historical_rows(
        Path(feature_dir), origin, required_timestamps, model.valid_zone_ids
    )
    model_features = _build_model_features(origin, targets, requested_zones, history)
    predictions = predict_pickups(model, model_features)
    expected_rows = len(targets) * len(requested_zones)
    if np.ndim(predictions) != 1 or len(predictions) != expected_rows:
        raise ValueError(
            f"Prediction output must contain exactly {expected_rows} values; "
            f"received shape {np.shape(predictions)!r}"
        )

    result = model_features[["pickup_zone_id"]].copy()
    result.insert(0, "forecast_timestamp", [timestamp for timestamp in targets for _ in requested_zones])
    result["predicted_pickup_count"] = predictions
    uncertainty_meta = None
    if include_uncertainty and uncertainty_bundle is not None:
        lower, upper, uncertainty_meta = predict_uncertainty_intervals(
            uncertainty_bundle, model_features, predictions
        )
        result["predicted_lower"] = lower
        result["predicted_upper"] = upper
        result["confidence_level"] = float(uncertainty_meta["confidence_level"])
    result["model_name"] = model.name
    result["model_version"] = model.version
    result["pickup_zone_id"] = result["pickup_zone_id"].astype("int16")
    result = validate_forecast_results(result, expected_rows=expected_rows)
    if uncertainty_meta is not None:
        result.attrs["uncertainty_metadata"] = uncertainty_meta
    LOGGER.info(
        "Generated CabCast 24-hour forecast",
        extra={"model_name": model.name, "model_version": model.version,
               "model_run_id": model.run_id, "model_uri": model.uri,
               "forecast_origin": origin.isoformat(), "forecast_rows": len(result),
               "forecast_zone_count": len(requested_zones)},
    )
    return result.reset_index(drop=True)
