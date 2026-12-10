"""Forecast Studio helpers and page, using the existing FastAPI service."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Iterable, Mapping

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components import section_heading, status_panel, subsection
from src.dashboard.data import FEATURE_DIR, GOLD_DIR, gold_data_availability, query_gold_demand
from src.dashboard.forecast_evaluation import (
    MAX_BACKTEST_ORIGINS,
    evaluate_forecast_against_gold,
    run_historical_backtest,
    select_backtest_origin_dates,
)

FORECAST_COLUMNS = (
    "forecast_timestamp", "pickup_zone_id", "predicted_pickup_count",
    "model_name", "model_version",
)
FORECAST_TIMEOUT_SECONDS = 60.0
HISTORICAL_WEEKS = 8
MIN_HISTORICAL_WEEKDAYS = 4
PAPER = "#F4F6F8"
NAVY = "#101820"
SLATE = "#1C2935"
TEAL = "#087B66"
AMBER = "#F2B84B"
GRID = "#D6DEE2"
ZONE_COLORS = ("#087B66", "#356A8A", "#8B5D2B", "#67528A", "#527B4A", "#A34F5C")


class ForecastStudioError(ValueError):
    """A safe, user-displayable forecast validation or API error."""


class ForecastAPIError(ForecastStudioError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def feature_partition_periods(feature_dir: Path = FEATURE_DIR) -> tuple[tuple[int, int], ...]:
    """Return actual nonempty monthly feature partitions available locally."""
    periods = set()
    for path in Path(feature_dir).glob("year=*/month=*/part-00000.parquet"):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        try:
            year = int(next(part[5:] for part in path.parts if part.startswith("year=")))
            month = int(next(part[6:] for part in path.parts if part.startswith("month=")))
        except (StopIteration, ValueError):
            continue
        if 1 <= month <= 12:
            periods.add((year, month))
    return tuple(sorted(periods))


def forecast_origin_date_bounds(
    available_periods: Iterable[tuple[int, int]],
) -> tuple[date, date] | None:
    """Bound origins to dates with at least 168 preceding hours in partitions.

    Partition names alone cannot prove the complete feature row grid. The API
    remains authoritative and verifies all 169 hours and every model zone.
    """
    periods = tuple(sorted(set((int(year), int(month)) for year, month in available_periods)))
    if not periods:
        return None
    first_year, first_month = periods[0]
    last_year, last_month = periods[-1]
    first = date(first_year, first_month, 1) + timedelta(days=7)
    last = (pd.Timestamp(last_year, last_month, 1) + pd.offsets.MonthEnd(1)).date()
    return first, last


def validate_zone_selection(
    zone_ids: Iterable[int], valid_zone_ids: Iterable[int],
) -> tuple[list[int] | None, str | None]:
    """Validate unique integer LocationIDs from the loaded TLC lookup."""
    try:
        values = list(zone_ids)
    except TypeError:
        return None, "Select one or more taxi zones from the TLC zone list."
    if not values:
        return None, "Select at least one taxi zone before generating a forecast."
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in values):
        return None, "Taxi zone IDs must be integer TLC LocationIDs."
    normalized = [int(value) for value in values]
    if len(set(normalized)) != len(normalized):
        return None, "Remove duplicate taxi zone IDs from the selection."
    allowed = {int(value) for value in valid_zone_ids}
    unknown = sorted(set(normalized).difference(allowed))
    if unknown:
        return None, f"Unknown taxi zone ID(s): {unknown}. Refresh the taxi-zone lookup."
    return normalized, None


def _months_for_window(start: pd.Timestamp, end: pd.Timestamp) -> set[tuple[int, int]]:
    months = set()
    cursor = start.normalize().replace(day=1)
    end_month = end.normalize().replace(day=1)
    while cursor <= end_month:
        months.add((int(cursor.year), int(cursor.month)))
        cursor += pd.offsets.MonthBegin(1)
    return months


def validate_forecast_origin(
    value: date | datetime | str,
    available_periods: Iterable[tuple[int, int]],
) -> tuple[str | None, str | None]:
    """Create the exact timezone-naive 23:00 request timestamp if supportable."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return None, "Forecast origins must be timezone-naive; choose a date without a timezone offset."
        if value.time() != time(23, 0):
            return None, "The model requires a forecast origin at exactly 23:00."
        origin_date = value.date()
    elif isinstance(value, date):
        origin_date = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None, "Choose a valid calendar date for the forecast origin."
        if parsed.tzinfo is not None:
            return None, "Forecast origins must be timezone-naive; choose a date without a timezone offset."
        if parsed.time() not in {time(0, 0), time(23, 0)}:
            return None, "The model requires a forecast origin at exactly 23:00."
        origin_date = parsed.date()
    else:
        return None, "Choose a valid calendar date for the forecast origin."

    origin_text = f"{origin_date.isoformat()}T23:00:00"
    origin = pd.Timestamp(origin_text)
    periods = set((int(year), int(month)) for year, month in available_periods)
    if not periods:
        return None, "No historical feature partitions are available for forecasting."
    bounds = forecast_origin_date_bounds(periods)
    if bounds is None or not bounds[0] <= origin_date <= bounds[1]:
        first_text = bounds[0].isoformat() if bounds else "unavailable"
        last_text = bounds[1].isoformat() if bounds else "unavailable"
        return None, f"Choose an origin date from {first_text} through {last_text}; stored features end in the historical window."
    required_start = origin - pd.Timedelta(168, unit="h")
    missing = _months_for_window(required_start, origin).difference(periods)
    if missing:
        month_text = ", ".join(f"{year:04d}-{month:02d}" for year, month in sorted(missing))
        return None, f"This origin needs feature partitions that are unavailable: {month_text}. Choose a date with full preceding history."
    return origin_text, None


def build_forecast_request(
    origin: date | datetime | str,
    zone_ids: Iterable[int],
    *,
    valid_zone_ids: Iterable[int],
    available_periods: Iterable[tuple[int, int]],
    include_uncertainty: bool = False,
) -> dict:
    timestamp, message = validate_forecast_origin(origin, available_periods)
    if message:
        raise ForecastStudioError(message)
    selected, message = validate_zone_selection(zone_ids, valid_zone_ids)
    if message:
        raise ForecastStudioError(message)
    payload: dict = {"origin_timestamp": timestamp, "zone_ids": selected}
    if include_uncertainty:
        payload["include_uncertainty"] = True
    return payload


def _safe_api_detail(response: httpx.Response) -> str:
    status = response.status_code
    if status == 500 or (status >= 500 and status != 503):
        return f"Forecast API encountered an internal error (HTTP {status}); internal details are hidden."
    try:
        payload = response.json()
    except (ValueError, TypeError):
        return f"Forecast API returned HTTP {status} without a readable error message."
    if status == 422 and isinstance(payload, Mapping):
        issues = payload.get("errors") or []
        details = [
            f'{issue.get("field", "request")}: {issue.get("message", "invalid value")}'
            for issue in issues if isinstance(issue, dict)
        ]
        if details:
            return "Invalid forecast request — " + "; ".join(details)
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return f"Forecast API returned HTTP {status}. Check the request and service status."


def parse_forecast_response(
    payload: object,
    *,
    request_origin: str,
    requested_zone_ids: Iterable[int],
) -> pd.DataFrame:
    """Validate API response metadata and the complete requested 24-hour grid."""
    if not isinstance(payload, Mapping):
        raise ForecastStudioError("Forecast API response is malformed: expected a JSON object.")
    model_name, model_version = payload.get("model_name"), payload.get("model_version")
    if not isinstance(model_name, str) or not model_name.strip() or not isinstance(model_version, str) or not model_version.strip():
        raise ForecastStudioError("Forecast API response is missing model name or version metadata.")
    if payload.get("origin_timestamp") != request_origin:
        raise ForecastStudioError("Forecast API response origin does not match the submitted request.")
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ForecastStudioError("Forecast API returned no prediction rows.")
    zones = [int(zone) for zone in requested_zone_ids]
    origin = pd.Timestamp(request_origin)
    expected_times = [origin + pd.Timedelta(step, unit="h") for step in range(1, 25)]
    expected = {(timestamp, zone) for timestamp in expected_times for zone in zones}
    parsed_rows = []
    observed = set()
    has_uncertainty = any(
        isinstance(item, Mapping) and ("predicted_lower" in item or "predicted_upper" in item)
        for item in predictions
    )
    for index, item in enumerate(predictions):
        if not isinstance(item, Mapping):
            raise ForecastStudioError(f"Forecast API response row {index + 1} is malformed.")
        try:
            timestamp = pd.Timestamp(item["forecast_timestamp"])
            zone = item["pickup_zone_id"]
            prediction = item["predicted_pickup_count"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ForecastStudioError(f"Forecast API response row {index + 1} is missing required fields.") from exc
        if timestamp.tzinfo is not None or timestamp not in expected_times:
            raise ForecastStudioError(f"Forecast API response row {index + 1} has an unexpected forecast timestamp.")
        if isinstance(zone, bool) or not isinstance(zone, int) or zone not in zones:
            raise ForecastStudioError(f"Forecast API response row {index + 1} has an unexpected taxi zone ID.")
        if isinstance(prediction, bool) or not isinstance(prediction, (int, float)):
            raise ForecastStudioError(f"Forecast API response row {index + 1} has an invalid pickup prediction.")
        try:
            prediction = float(prediction)
        except (TypeError, ValueError) as exc:
            raise ForecastStudioError(f"Forecast API response row {index + 1} has a nonnumeric pickup prediction.") from exc
        if not np.isfinite(prediction) or prediction < 0:
            raise ForecastStudioError(f"Forecast API response row {index + 1} has a non-finite or negative pickup prediction.")
        key = (timestamp, zone)
        if key in observed:
            raise ForecastStudioError("Forecast API response contains duplicate zone-hour rows.")
        observed.add(key)
        row_data: dict = {
            "forecast_timestamp": timestamp,
            "pickup_zone_id": zone,
            "predicted_pickup_count": prediction,
            "model_name": model_name,
            "model_version": model_version,
        }
        if has_uncertainty:
            try:
                low_val = float(item["predicted_lower"])
                high_val = float(item["predicted_upper"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ForecastStudioError(
                    f"Forecast API response row {index + 1} is missing calibrated uncertainty bounds."
                ) from exc
            if not (np.isfinite(low_val) and np.isfinite(high_val)) or low_val < 0 or high_val < 0:
                raise ForecastStudioError(
                    f"Forecast API response row {index + 1} has invalid uncertainty bounds."
                )
            if low_val > prediction + 1e-9 or high_val + 1e-9 < prediction:
                raise ForecastStudioError(
                    f"Forecast API response row {index + 1} has uncertainty bounds that do not bracket the expected forecast."
                )
            row_data["predicted_lower"] = low_val
            row_data["predicted_upper"] = high_val
            if item.get("confidence_level") is not None:
                row_data["confidence_level"] = float(item["confidence_level"])
        parsed_rows.append(row_data)
    if observed != expected:
        missing = len(expected.difference(observed))
        extra = len(observed.difference(expected))
        raise ForecastStudioError(
            f"Forecast API response is incomplete for the requested 24-hour zone grid ({missing} missing, {extra} unexpected rows)."
        )
    cols = list(FORECAST_COLUMNS)
    if has_uncertainty:
        cols.extend(["predicted_lower", "predicted_upper"])
        if any("confidence_level" in row for row in parsed_rows):
            cols.append("confidence_level")
    df = pd.DataFrame(parsed_rows, columns=cols).sort_values(
        ["forecast_timestamp", "pickup_zone_id"]
    ).reset_index(drop=True)
    if isinstance(payload.get("uncertainty"), Mapping):
        df.attrs["uncertainty_summary"] = dict(payload["uncertainty"])
    return df


def call_forecast_api(
    base_url: str,
    payload: dict,
    *,
    timeout: float = FORECAST_TIMEOUT_SECONDS,
    post=httpx.post,
) -> pd.DataFrame:
    """Call only the existing FastAPI endpoint and parse its real response."""
    url = f"{base_url.rstrip('/')}/forecast"
    try:
        response = post(url, json=payload, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise ForecastAPIError("Forecast request timed out. Check the API and try again.") from exc
    except (httpx.RequestError, TimeoutError, OSError) as exc:
        raise ForecastAPIError("Could not connect to the Forecast API. Start it or check CABCAST_API_URL.") from exc
    except Exception as exc:
        raise ForecastAPIError("The Forecast API request failed unexpectedly. Check the service status and try again.") from exc
    if response.status_code != 200:
        raise ForecastAPIError(_safe_api_detail(response), status_code=response.status_code)
    try:
        body = response.json()
    except (ValueError, TypeError) as exc:
        raise ForecastAPIError("Forecast API returned a successful status with malformed JSON.", status_code=200) from exc
    return parse_forecast_response(
        body, request_origin=payload["origin_timestamp"], requested_zone_ids=payload["zone_ids"]
    )


def submit_forecast(
    session_state,
    *,
    base_url: str,
    origin: date | datetime | str,
    zone_ids: Iterable[int],
    valid_zone_ids: Iterable[int],
    available_periods: Iterable[tuple[int, int]],
    include_uncertainty: bool = False,
    post=httpx.post,
    now: datetime | None = None,
) -> bool:
    """Submit only when called by the user action; failed requests retain success."""
    try:
        request = build_forecast_request(
            origin, zone_ids, valid_zone_ids=valid_zone_ids,
            available_periods=available_periods,
            include_uncertainty=include_uncertainty,
        )
        frame = call_forecast_api(base_url, request, post=post)
    except ForecastStudioError as exc:
        session_state["forecast_error"] = str(exc)
        return False
    except Exception:
        session_state["forecast_error"] = "Forecast could not be completed. Check the API service and selected historical origin."
        return False
    timestamp = now or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    session_state["forecast_result"] = frame
    session_state["forecast_request"] = request
    session_state["forecast_uncertainty"] = frame.attrs.get("uncertainty_summary")
    session_state["forecast_generated_at"] = timestamp.astimezone(timezone.utc).isoformat(timespec="seconds")
    session_state.pop("forecast_error", None)
    return True


def _enrich_forecast_frame(frame: pd.DataFrame, zone_records: Iterable[dict]) -> pd.DataFrame:
    if not set(FORECAST_COLUMNS).issubset(frame.columns) or frame.empty:
        raise ForecastStudioError("No valid forecast records are available.")
    zones = pd.DataFrame(list(zone_records))
    if zones.empty:
        zones = pd.DataFrame(columns=["LocationID", "Zone", "Borough"])
    zones = zones.rename(columns={"LocationID": "pickup_zone_id", "Zone": "zone_name", "Borough": "borough"})
    zones = zones.drop_duplicates("pickup_zone_id", keep="first")
    table = frame.copy()
    table["forecast_timestamp"] = pd.to_datetime(table["forecast_timestamp"], errors="raise")
    table = table.merge(zones[["pickup_zone_id", "zone_name", "borough"]], on="pickup_zone_id", how="left")
    table["zone_name"] = table["zone_name"].fillna(table["pickup_zone_id"].map(lambda value: f"Zone {int(value)}"))
    table["borough"] = table["borough"].fillna("Unavailable")
    return table


def summarize_forecast(
    frame: pd.DataFrame,
    *,
    origin_timestamp: str,
    zone_records: Iterable[dict],
) -> dict:
    """Calculate result summaries, peaks, and rankings from API prediction rows."""
    table = _enrich_forecast_frame(frame, zone_records)
    has_uncertainty = {"predicted_lower", "predicted_upper"}.issubset(table.columns)
    agg_spec: dict[str, tuple[str, str]] = {
        "total_predicted_pickups": ("predicted_pickup_count", "sum"),
        "average_hourly_pickups": ("predicted_pickup_count", "mean"),
        "peak_predicted_pickups": ("predicted_pickup_count", "max"),
    }
    if has_uncertainty:
        agg_spec["total_lower_pickups"] = ("predicted_lower", "sum")
        agg_spec["total_upper_pickups"] = ("predicted_upper", "sum")
    zone_stats = table.groupby(["pickup_zone_id", "zone_name", "borough"], as_index=False).agg(**agg_spec)
    if has_uncertainty:
        zone_stats["mean_interval_width"] = (
            zone_stats["total_upper_pickups"] - zone_stats["total_lower_pickups"]
        ) / 24.0
    peak_times = table.sort_values(
        ["predicted_pickup_count", "forecast_timestamp"], ascending=[False, True]
    ).drop_duplicates("pickup_zone_id")
    zone_stats = zone_stats.merge(
        peak_times[["pickup_zone_id", "forecast_timestamp"]].rename(columns={"forecast_timestamp": "peak_timestamp"}),
        on="pickup_zone_id", validate="one_to_one",
    )
    zone_stats = zone_stats.sort_values(
        ["total_predicted_pickups", "pickup_zone_id"], ascending=[False, True]
    ).reset_index(drop=True)
    zone_stats.insert(0, "rank", np.arange(1, len(zone_stats) + 1))
    hourly_spec: dict[str, tuple[str, str]] = {
        "combined_predicted_pickups": ("predicted_pickup_count", "sum"),
    }
    if has_uncertainty:
        hourly_spec["combined_lower"] = ("predicted_lower", "sum")
        hourly_spec["combined_upper"] = ("predicted_upper", "sum")
    hourly = table.groupby("forecast_timestamp", as_index=False).agg(**hourly_spec).sort_values(
        "forecast_timestamp"
    ).reset_index(drop=True)
    peak = hourly.sort_values(
        ["combined_predicted_pickups", "forecast_timestamp"], ascending=[False, True]
    ).iloc[0]
    peak_zone = zone_stats.iloc[0]
    zone_totals = zone_stats["total_predicted_pickups"]
    confidence_level = (
        float(table["confidence_level"].iloc[0])
        if has_uncertainty and "confidence_level" in table.columns
        else (0.80 if has_uncertainty else None)
    )
    return {
        "origin_timestamp": origin_timestamp,
        "horizon_hours": int(hourly["forecast_timestamp"].nunique()),
        "zone_count": int(zone_stats["pickup_zone_id"].nunique()),
        "total_predicted_pickups": float(table["predicted_pickup_count"].sum()),
        "total_lower_pickups": float(table["predicted_lower"].sum()) if has_uncertainty else None,
        "total_upper_pickups": float(table["predicted_upper"].sum()) if has_uncertainty else None,
        "mean_interval_width": float((table["predicted_upper"] - table["predicted_lower"]).mean()) if has_uncertainty else None,
        "has_uncertainty": has_uncertainty,
        "confidence_level": confidence_level,
        "average_hourly_predicted_pickups": float(hourly["combined_predicted_pickups"].mean()),
        "peak_timestamp": peak["forecast_timestamp"],
        "peak_combined_pickups": float(peak["combined_predicted_pickups"]),
        "highest_demand_zone": peak_zone.to_dict(),
        "zone_total_difference": float(zone_totals.max() - zone_totals.min()),
        "model_name": str(table["model_name"].iloc[0]),
        "model_version": str(table["model_version"].iloc[0]),
        "hourly": hourly,
        "zone_comparison": zone_stats,
        "records": table,
    }


def historical_comparison_dates(
    origin_timestamp: str | datetime,
    available_periods: Iterable[tuple[int, int]],
    *,
    weeks: int = HISTORICAL_WEEKS,
    minimum_dates: int = MIN_HISTORICAL_WEEKDAYS,
) -> tuple[list[date], str | None]:
    """Choose prior same-weekday Gold dates, ending before the forecast target."""
    origin = pd.Timestamp(origin_timestamp)
    target_date = origin.date() + timedelta(days=1)
    periods = set((int(year), int(month)) for year, month in available_periods)
    candidates = [target_date - timedelta(days=7 * offset) for offset in range(1, weeks + 1)]
    candidates = [day for day in candidates if (day.year, day.month) in periods and day <= origin.date()]
    if len(candidates) < minimum_dates:
        weekday = pd.Timestamp(target_date).day_name()
        return [], (
            f"Historical comparison is unavailable: fewer than {minimum_dates} prior {weekday} dates "
            "are present in Gold data for this origin."
        )
    dates = sorted(candidates)
    first, last = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
    missing_months = _months_for_window(first, last).difference(periods)
    if missing_months:
        return [], "Historical comparison is unavailable because a Gold month in the comparison window is missing."
    return dates, None


def build_historical_comparison(
    origin_timestamp: str | datetime,
    zone_ids: Iterable[int],
    *,
    available_periods: Iterable[tuple[int, int]],
    gold_dir: Path = GOLD_DIR,
    gold_query=query_gold_demand,
) -> dict:
    """Average actual Gold counts by hour over prior same-weekday dates."""
    empty_zone_frame = pd.DataFrame(columns=[
        "pickup_zone_id", "hour", "historical_average_pickups", "observed_comparison_dates",
    ])
    zone_ids = tuple(int(zone) for zone in zone_ids)
    dates, message = historical_comparison_dates(origin_timestamp, available_periods)
    if message:
        return {"available": False, "message": message, "frame": pd.DataFrame(),
                "zone_frame": empty_zone_frame, "dates": []}
    raw = gold_query(dates[0].isoformat(), dates[-1].isoformat(), (0, 23), tuple(zone_ids), gold_dir)
    if raw.empty:
        return {
            "available": False, "message": "No actual Gold records were found for comparable dates.",
            "frame": pd.DataFrame(), "zone_frame": empty_zone_frame, "dates": dates,
        }
    raw = raw.copy()
    raw["pickup_hour"] = pd.to_datetime(raw["pickup_hour"], errors="coerce")
    zone_values = pd.to_numeric(raw["pickup_zone_id"], errors="coerce")
    if zone_values.isna().any() or zone_values.mod(1).ne(0).any():
        return {
            "available": False,
            "message": "Historical Gold comparison contains invalid taxi zone IDs and was withheld.",
            "frame": pd.DataFrame(), "zone_frame": empty_zone_frame, "dates": dates,
        }
    raw["pickup_zone_id"] = zone_values.astype("int64")
    raw["date"] = raw["pickup_hour"].dt.date
    raw["hour"] = raw["pickup_hour"].dt.hour
    raw = raw.loc[raw["date"].isin(dates)]
    if raw["pickup_hour"].isna().any() or raw["pickup_hour"].ne(raw["pickup_hour"].dt.floor("h")).any():
        return {
            "available": False,
            "message": "Historical Gold comparison contains invalid or off-hour timestamps and was withheld.",
            "frame": pd.DataFrame(), "zone_frame": empty_zone_frame, "dates": dates,
        }
    expected_keys = {
        (day, hour, zone) for day in dates for hour in range(24) for zone in zone_ids
    }
    if raw.duplicated(["date", "hour", "pickup_zone_id"]).any():
        return {
            "available": False,
            "message": "Historical Gold comparison contains duplicate zone-hour records and was withheld.",
            "frame": pd.DataFrame(), "zone_frame": empty_zone_frame, "dates": dates,
        }
    actual_keys = set(zip(raw["date"], raw["hour"], raw["pickup_zone_id"].astype(int)))
    if actual_keys != expected_keys:
        return {
            "available": False,
            "message": "Historical Gold comparison is incomplete for the selected zone-hour grid and was withheld.",
            "frame": pd.DataFrame(), "zone_frame": empty_zone_frame, "dates": dates,
        }
    counts = pd.to_numeric(raw["pickup_count"], errors="coerce").to_numpy(dtype="float64")
    if not np.isfinite(counts).all() or (counts < 0).any():
        return {
            "available": False,
            "message": "Historical Gold comparison contains invalid pickup counts and was withheld.",
            "frame": pd.DataFrame(), "zone_frame": empty_zone_frame, "dates": dates,
        }
    per_day_hour = raw.groupby(["date", "hour"], as_index=False)["pickup_count"].sum()
    hourly = per_day_hour.groupby("hour", as_index=False).agg(
        historical_average_pickups=("pickup_count", "mean"),
        observed_comparison_dates=("date", "nunique"),
    )
    per_zone_day_hour = raw.groupby(
        ["date", "hour", "pickup_zone_id"], as_index=False,
    )["pickup_count"].sum()
    zone_hourly = per_zone_day_hour.groupby(
        ["pickup_zone_id", "hour"], as_index=False,
    ).agg(
        historical_average_pickups=("pickup_count", "mean"),
        observed_comparison_dates=("date", "nunique"),
    )
    return {
        "available": not hourly.empty,
        "message": None if not hourly.empty else "No actual Gold records were found for comparable dates.",
        "frame": hourly,
        "zone_frame": zone_hourly,
        "dates": dates,
        "weekday": pd.Timestamp(dates[-1]).day_name(),
        "zone_ids": [int(zone) for zone in zone_ids],
    }


def forecast_csv(frame: pd.DataFrame, zone_records: Iterable[dict]) -> str:
    """Export actual API prediction values with lookup labels for convenience."""
    has_uncertainty = {"predicted_lower", "predicted_upper"}.issubset(frame.columns)
    rename_map = {
        "forecast_timestamp": "Forecast timestamp",
        "pickup_zone_id": "Zone ID",
        "zone_name": "Zone name",
        "borough": "Borough",
        "predicted_pickup_count": "Predicted pickups",
        "model_name": "Model name",
        "model_version": "Model version",
    }
    columns = [
        "Forecast timestamp", "Zone ID", "Zone name", "Borough",
        "Predicted pickups",
    ]
    if has_uncertainty:
        rename_map["predicted_lower"] = "Lower bound"
        rename_map["predicted_upper"] = "Upper bound"
        columns.extend(["Lower bound", "Upper bound"])
        if "confidence_level" in frame.columns:
            rename_map["confidence_level"] = "Confidence level"
            columns.append("Confidence level")
    columns.extend(["Model name", "Model version"])
    output = _enrich_forecast_frame(frame, zone_records).rename(columns=rename_map)
    return output[columns].to_csv(index=False)


def _style_figure(figure: go.Figure, *, height: int = 440) -> go.Figure:
    figure.update_layout(
        template="plotly_white", height=height, margin=dict(l=18, r=24, t=42, b=24),
        paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF",
        font=dict(family="Aptos, Segoe UI, sans-serif", color=SLATE, size=12),
        title_font=dict(color=NAVY, size=16),
        legend=dict(font=dict(color=SLATE), bgcolor="rgba(255,255,255,0.86)"),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=NAVY),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    figure.update_yaxes(showgrid=True, gridcolor=GRID, zerolinecolor=GRID,
                        tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    return figure


def _zone_label_map(zone_records: Iterable[dict]) -> tuple[dict[int, str], dict[int, dict]]:
    labels, records = {}, {}
    for row in zone_records:
        zone_id = int(row["LocationID"])
        zone_value, borough_value = row.get("Zone"), row.get("Borough")
        zone_name = f"Zone {zone_id}" if pd.isna(zone_value) else str(zone_value)
        borough = "Unassigned" if pd.isna(borough_value) else str(borough_value)
        labels[zone_id] = f"{zone_name} · {borough} · {zone_id}"
        records[zone_id] = {**row, "Borough": borough, "Zone": zone_name}
    return labels, records


def render_forecast_studio(
    st,
    *,
    api_url: str,
    api_health: dict,
    zone_records: list[dict],
    feature_dir: Path = FEATURE_DIR,
    gold_dir: Path = GOLD_DIR,
    gold_availability: dict | None = None,
    cached_history=None,
) -> None:
    """Render the forecast workspace; submit only on explicit button click."""
    section_heading(
        st, "FORECAST / REGISTERED LIGHTGBM", "Forecast Studio",
        "Request a 24-hour zone forecast from CabCast's registered model through the FastAPI service.",
    )
    st.markdown(
        '<div class="cc-note"><strong>Historical operating window</strong><br>'
        'Feature records end on 31 December 2022. Forecast origins are historical demonstrations; '
        'the page does not represent current real-world taxi demand.</div>', unsafe_allow_html=True,
    )
    status_panel(
        st, "Forecast API · GET /health", "Reachable" if api_health.get("reachable") else "Unavailable",
        f'{api_health.get("url", api_url)} · '
        + (api_health.get("service") or api_health.get("detail") or "Health endpoint did not confirm service readiness."),
        tone=None if api_health.get("reachable") else "warning",
    )
    st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)
    if not zone_records:
        st.error("The TLC taxi-zone lookup is unavailable. Forecast requests cannot be configured safely.")
        return

    periods = feature_partition_periods(feature_dir)
    bounds = forecast_origin_date_bounds(periods)
    if not bounds:
        st.error("No usable feature partitions were found. The API cannot build a forecast without historical features.")
        return
    labels, zone_lookup = _zone_label_map(zone_records)
    valid_zone_ids = tuple(sorted(labels))
    min_date, max_date = bounds
    subsection(st, "Forecast configuration", "Choose zones from the TLC lookup and a stored origin date. The model origin time is fixed at 23:00.")
    boroughs = sorted({zone_lookup[zone].get("Borough", "Unassigned") for zone in valid_zone_ids})
    with st.expander("Filter selectable zones by borough / group", expanded=False):
        selected_boroughs = st.multiselect(
            "Filter zones by borough / group", options=boroughs, default=boroughs,
            key="forecast_borough_filter",
        )
    selectable_zones = [
        zone_id for zone_id in valid_zone_ids
        if zone_lookup[zone_id].get("Borough", "Unassigned") in selected_boroughs
    ]
    origin_date = st.date_input(
        "Forecast origin date", value=max_date, min_value=min_date, max_value=max_date,
        format="YYYY-MM-DD", key="forecast_origin_date",
    )
    st.caption("Forecast origin time: **23:00**, timezone-naive to match stored feature timestamps.")
    zone_options = [labels[zone] for zone in selectable_zones]
    label_to_id = {labels[zone]: zone for zone in selectable_zones}
    default_zones = [labels[zone] for zone in selectable_zones if zone == 132]
    selected_labels = st.multiselect(
        "Search and select taxi zones", options=zone_options, default=default_zones,
        key="forecast_zone_selection",
        help="Search by zone name or LocationID. Only zones from the bundled TLC lookup are selectable.",
    )
    selected_ids = [label_to_id[label] for label in selected_labels if label in label_to_id]
    selected_zone_table = pd.DataFrame([
        {"Zone ID": zone, "Zone name": zone_lookup[zone].get("Zone", f"Zone {zone}"),
         "Borough": zone_lookup[zone].get("Borough", "Unassigned")}
        for zone in selected_ids
    ])
    if selected_ids:
        st.caption(f"Selected zones for this request: {len(selected_ids)}")
        st.dataframe(selected_zone_table, hide_index=True, use_container_width=True)
    else:
        st.info("Choose at least one taxi zone to configure the forecast.")

    origin_text, origin_error = validate_forecast_origin(origin_date, periods)
    selected_valid, zone_error = validate_zone_selection(selected_ids, valid_zone_ids)
    if origin_error:
        st.warning(origin_error)
    if zone_error and selected_ids:
        st.warning(zone_error)
    st.caption(
        f"Available feature partitions: {periods[0][0]:04d}-{periods[0][1]:02d} through "
        f"{periods[-1][0]:04d}-{periods[-1][1]:02d}. The API independently verifies the complete 169-hour, all-zone history grid."
    )
    can_submit = origin_text is not None and selected_valid is not None
    include_uncertainty = st.toggle(
        "Include calibrated 80% prediction intervals (CQR lower / expected / upper)",
        value=True,
        key="forecast_include_uncertainty",
        help="Adds Mondrian Conformalized Quantile Regression bounds calibrated on 2021 validation data.",
    )
    if st.button("Generate Forecast", type="primary", disabled=not can_submit, key="generate_forecast"):
        with st.spinner("Requesting the registered model forecast from FastAPI…"):
            submit_forecast(
                st.session_state, base_url=api_url, origin=origin_date,
                zone_ids=selected_valid, valid_zone_ids=valid_zone_ids,
                available_periods=periods,
                include_uncertainty=include_uncertainty,
            )
    if st.session_state.get("forecast_error"):
        st.error(st.session_state["forecast_error"])
    if "forecast_result" not in st.session_state:
        st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
        st.info("Forecast results will appear here after you select zones and explicitly choose **Generate Forecast**.")
        if api_health.get("reachable"):
            st.link_button("Open FastAPI documentation", f'{api_url.rstrip("/")}/docs')
        return

    result = st.session_state["forecast_result"]
    request = st.session_state["forecast_request"]
    result_zones = [int(zone) for zone in request["zone_ids"]]
    summary = summarize_forecast(
        result, origin_timestamp=request["origin_timestamp"], zone_records=zone_records,
    )
    generated_at = st.session_state.get("forecast_generated_at", "")
    if origin_text != request["origin_timestamp"] or selected_ids != result_zones:
        st.info("The successful result below belongs to the previous submitted origin and zone selection. Generate again to update it.")
    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Forecast results", f"Last successful response received at {generated_at} UTC · all values below came from FastAPI.")
    st.markdown(
        f'<div class="cc-teal-rule"><strong>{escape(summary["model_name"])} · version {escape(summary["model_version"])}</strong><br>'
        f'Origin {summary["origin_timestamp"]} → 24 hourly targets on '
        f'{(pd.Timestamp(summary["origin_timestamp"]) + pd.Timedelta(1, unit="D")).date()} · '
        f'{summary["zone_count"]} selected zone(s). Predicted pickup counts sum across the returned zone-hour rows.</div>',
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(4, gap="medium")
    metric_cols[0].metric("Total predicted pickups", f'{summary["total_predicted_pickups"]:,.1f}')
    metric_cols[1].metric("Average per forecast hour", f'{summary["average_hourly_predicted_pickups"]:,.1f}')
    metric_cols[2].metric("Peak combined hour", summary["peak_timestamp"].strftime("%d %b · %H:%M"))
    metric_cols[3].metric(
        "Highest-demand zone",
        labels.get(int(summary["highest_demand_zone"]["pickup_zone_id"]), "Zone"),
    )
    st.caption(
        f'Peak combined demand: {summary["peak_combined_pickups"]:,.1f} pickups at '
        f'{summary["peak_timestamp"]:%Y-%m-%d %H:%M}. Average is the mean of the 24 combined hourly totals.'
    )
    uncertainty_meta = st.session_state.get("forecast_uncertainty") or {}
    if summary.get("has_uncertainty"):
        conf_pct = int(round((summary.get("confidence_level") or 0.80) * 100))
        cov_val = uncertainty_meta.get("evaluated_coverage")
        cov_text = f" · 2021 Q4 empirical coverage {cov_val:.1%}" if isinstance(cov_val, (int, float)) else ""
        band_note = (
            f"Exact zone-level {conf_pct}% CQR interval"
            if summary["zone_count"] == 1
            else f"Combined envelope sums each zone's {conf_pct}% lower/upper bounds"
        )
        st.markdown(
            f'<div class="cc-note" style="border-left-color:#087B66;background:#F4F9F7;border-color:#B9DCD4;color:#1C2935">'
            f'<strong>Confidence-aware {conf_pct}% prediction interval ({band_note}{cov_text})</strong><br>'
            f'24h demand range: <strong>{summary["total_lower_pickups"]:,.1f}</strong> (lower) · '
            f'<strong>{summary["total_predicted_pickups"]:,.1f}</strong> (expected) · '
            f'<strong>{summary["total_upper_pickups"]:,.1f}</strong> (upper) pickups · '
            f'mean zone-hour band width <strong>{summary["mean_interval_width"]:,.2f}</strong>.<br>'
            f'<span style="font-size:.86rem;color:#4D5E69">'
            f'Intervals are generated by LightGBM Quantile Regression (P10/P90) with scale-normalized Mondrian CQR '
            f'calibrated on 2021 Q3 and evaluated on 2021 Q4; the 2022 holdout was never used for calibration.</span></div>',
            unsafe_allow_html=True,
        )

    historical = None
    show_history = st.toggle("Show comparable historical weekday context", value=True, key="forecast_show_history")
    gold_periods = tuple((gold_availability or {}).get("periods", ()))
    if show_history:
        with st.spinner("Loading comparable historical Gold records…"):
            try:
                if cached_history:
                    historical = cached_history(
                        request["origin_timestamp"], tuple(result_zones), str(gold_dir), gold_periods,
                    )
                else:
                    historical = build_historical_comparison(
                        request["origin_timestamp"], result_zones,
                        available_periods=gold_periods, gold_dir=gold_dir,
                    )
            except Exception:
                historical = {
                    "available": False,
                    "message": "Historical comparison could not be loaded from Gold data.",
                    "frame": pd.DataFrame(), "dates": [],
                }
        if historical and not historical.get("available"):
            st.info(historical.get("message", "A comparable historical period is unavailable."))

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "24-hour demand profile", "Combined predicted demand stays visible; select zone lines to inspect individual series.")
    display_zone_options = [labels.get(zone, f"Zone {zone}") for zone in result_zones]
    initial_zone_lines = display_zone_options if len(display_zone_options) <= 12 else display_zone_options[:8]
    shown_labels = st.multiselect(
        "Individual zone series", options=display_zone_options, default=initial_zone_lines,
        key="forecast_visible_zone_series",
    )
    shown_ids = [zone for zone in result_zones if labels.get(zone, f"Zone {zone}") in shown_labels]
    records = summary["records"]
    hourly = summary["hourly"]
    has_uncertainty = bool(summary.get("has_uncertainty"))
    show_band = False
    show_zone_bands = False
    if has_uncertainty:
        band_cols = st.columns([1, 1])
        show_band = band_cols[0].toggle(
            "Show combined uncertainty band", value=True, key="forecast_show_combined_band",
        )
        if len(shown_ids) <= 3:
            show_zone_bands = band_cols[1].toggle(
                "Show individual zone uncertainty bands",
                value=len(shown_ids) == 1 and len(result_zones) == 1,
                key="forecast_show_zone_bands",
            )
    figure = go.Figure()
    if has_uncertainty and show_band and {"combined_lower", "combined_upper"}.issubset(hourly.columns):
        conf_pct = int(round((summary.get("confidence_level") or 0.80) * 100))
        band_label = (
            f"Calibrated {conf_pct}% interval"
            if len(result_zones) == 1
            else f"Combined {conf_pct}% envelope (sum of zone bounds)"
        )
        figure.add_trace(go.Scatter(
            x=hourly["forecast_timestamp"], y=hourly["combined_upper"],
            mode="lines", line=dict(width=0), showlegend=False,
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Upper bound %{y:,.1f}<extra></extra>",
        ))
        figure.add_trace(go.Scatter(
            x=hourly["forecast_timestamp"], y=hourly["combined_lower"],
            mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(242, 184, 75, 0.22)",
            name=band_label,
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Lower bound %{y:,.1f}<extra></extra>",
        ))
    for index, zone in enumerate(shown_ids):
        part = records.loc[records["pickup_zone_id"].eq(zone)]
        label = labels.get(zone, f"Zone {zone}")
        color = ZONE_COLORS[index % len(ZONE_COLORS)]
        if has_uncertainty and show_zone_bands and {"predicted_lower", "predicted_upper"}.issubset(part.columns):
            figure.add_trace(go.Scatter(
                x=part["forecast_timestamp"], y=part["predicted_upper"],
                mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            figure.add_trace(go.Scatter(
                x=part["forecast_timestamp"], y=part["predicted_lower"],
                mode="lines", line=dict(width=0), fill="tonexty",
                fillcolor="rgba(8, 123, 102, 0.14)",
                name=f"{label} · 80% interval",
                hoverinfo="skip",
            ))
        if has_uncertainty and {"predicted_lower", "predicted_upper"}.issubset(part.columns):
            custom = np.column_stack([
                part["forecast_timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                part["pickup_zone_id"].astype(str),
                part["predicted_lower"],
                part["predicted_upper"],
            ])
            hovertemplate = (
                "%{customdata[0]}<br>%{text}<br>Zone %{customdata[1]}<br>"
                "Expected %{y:,.1f}<br>80% range [%{customdata[2]:,.1f}, %{customdata[3]:,.1f}]<extra></extra>"
            )
        else:
            custom = np.column_stack([
                part["forecast_timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                part["pickup_zone_id"].astype(str),
            ])
            hovertemplate = "%{customdata[0]}<br>%{text}<br>Zone %{customdata[1]}<br>Predicted pickups %{y:,.1f}<extra></extra>"
        figure.add_trace(go.Scatter(
            x=part["forecast_timestamp"], y=part["predicted_pickup_count"], mode="lines+markers",
            name=label, line=dict(color=color, width=1.8),
            customdata=custom,
            hovertemplate=hovertemplate,
            text=[label] * len(part),
        ))
    figure.add_trace(go.Scatter(
        x=hourly["forecast_timestamp"], y=hourly["combined_predicted_pickups"],
        mode="lines+markers", name="Combined selected zones",
        line=dict(color=AMBER, width=4), marker=dict(size=7, color=AMBER),
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Combined expected pickups %{y:,.1f}<extra></extra>",
    ))
    if historical and historical.get("available"):
        hist = historical["frame"].set_index("hour")
        mapped = hourly.copy()
        mapped["hour"] = mapped["forecast_timestamp"].dt.hour
        historic_values = mapped["hour"].map(hist["historical_average_pickups"])
        figure.add_trace(go.Scatter(
            x=mapped["forecast_timestamp"], y=historic_values, mode="lines",
            name=f'Historical actual mean · {len(historical["dates"])} prior {historical["weekday"]}s',
            line=dict(color=SLATE, width=2, dash="dash"),
            customdata=np.column_stack([mapped["hour"], historic_values]),
            hovertemplate="Forecast-hour alignment %{customdata[0]:02.0f}:00<br>Historical actual mean %{customdata[1]:,.1f}<extra></extra>",
        ))
    figure.update_layout(
        title="Forecast pickups by target hour", xaxis_title="Forecast timestamp",
        yaxis_title="Pickup count", hovermode="x unified",
    )
    st.plotly_chart(_style_figure(figure), use_container_width=True, config={"displayModeBar": False})
    if len(display_zone_options) > 12:
        st.caption("For readability, the individual-zone selector defaults to the first eight selected zones; the combined line always includes every selected zone.")
    if historical and historical.get("available"):
        dates_text = ", ".join(day.isoformat() for day in historical["dates"])
        st.caption(
            f'Historical actual comparison: average hourly pickups across the same selected zones on '
            f'{historical["weekday"]} dates {dates_text}. It is a historical weekday reference, not live demand.'
        )

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Selected-zone comparison", "Zones rank by total predicted pickups over the 24 returned hours; peak-hour ties use the earliest timestamp.")
    ranking = summary["zone_comparison"].copy()
    ranking_rename = {
        "rank": "Rank", "pickup_zone_id": "Zone ID", "zone_name": "Zone name", "borough": "Borough",
        "total_predicted_pickups": "Total expected pickups", "average_hourly_pickups": "Average per hour",
        "peak_timestamp": "Peak timestamp", "peak_predicted_pickups": "Peak predicted pickups",
    }
    if has_uncertainty:
        ranking_rename["total_lower_pickups"] = "24h lower (P10)"
        ranking_rename["total_upper_pickups"] = "24h upper (P90)"
        ranking_rename["mean_interval_width"] = "Mean hourly width"
    ranking_display = ranking.rename(columns=ranking_rename)
    st.dataframe(ranking_display, hide_index=True, use_container_width=True)
    zone_select_options = [int(zone) for zone in ranking["pickup_zone_id"]]
    inspect_zone = st.selectbox(
        "Inspect a selected zone", options=zone_select_options,
        format_func=lambda zone: labels.get(int(zone), f"Zone {zone}"), key="forecast_inspect_zone",
    )
    inspected = ranking.loc[ranking["pickup_zone_id"].eq(inspect_zone)].iloc[0]
    highest = ranking.iloc[0]
    lowest = ranking.iloc[-1]
    comparison_text = (
        f'{labels.get(int(highest["pickup_zone_id"]), "Highest zone")} ranks first by 24-hour total; '
        f'the difference from {labels.get(int(lowest["pickup_zone_id"]), "lowest zone")} is '
        f'**{summary["zone_total_difference"]:,.1f}** predicted pickups.'
        if len(ranking) > 1
        else "Only one zone was selected, so no between-zone difference is available."
    )
    st.markdown(
        f'**{labels.get(inspect_zone, f"Zone {inspect_zone}")}** ranks **{int(inspected["rank"])} of {len(ranking)}** '
        f'with **{inspected["total_predicted_pickups"]:,.1f}** predicted pickups and a peak of '
        f'**{inspected["peak_predicted_pickups"]:,.1f}** at **{inspected["peak_timestamp"]:%H:%M}**. '
        f'{comparison_text}'
    )
    top_hours = hourly.loc[hourly["combined_predicted_pickups"].ge(
        hourly["combined_predicted_pickups"].quantile(.75)
    )].sort_values("combined_predicted_pickups", ascending=False)
    st.caption(
        "Relatively elevated hours (at or above the combined hourly 75th percentile): "
        + ", ".join(
            f"{row.forecast_timestamp:%H:%M} ({row.combined_predicted_pickups:,.1f})"
            for row in top_hours.itertuples(index=False)
        )
    )

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Hourly prediction records", "Sortable API result rows with TLC labels. Export contains these same returned prediction values.")
    table_columns = ["forecast_timestamp", "pickup_zone_id", "zone_name", "borough", "predicted_pickup_count"]
    table_rename = {
        "forecast_timestamp": "Forecast timestamp", "pickup_zone_id": "Zone ID",
        "zone_name": "Zone name", "borough": "Borough", "predicted_pickup_count": "Expected pickups",
    }
    if has_uncertainty:
        table_columns.extend(["predicted_lower", "predicted_upper"])
        table_rename["predicted_lower"] = "Lower (P10)"
        table_rename["predicted_upper"] = "Upper (P90)"
    table = records[table_columns].rename(columns=table_rename)
    st.dataframe(table, hide_index=True, use_container_width=True, height=420)
    st.download_button(
        "Download forecast CSV", data=forecast_csv(result, zone_records),
        file_name="cabcast_forecast.csv", mime="text/csv", key="download_forecast_csv",
    )
    st.caption("Predictions are model outputs, not observed pickups. Historical feature coverage ends in December 2022; no current-date forecasts are available from these data.")

    eval_gold_periods = (
        tuple(gold_availability.get("periods", ()))
        if gold_availability is not None
        else tuple(gold_data_availability(gold_dir).get("periods", ()))
    )
    _render_forecast_evaluation_section(
        st,
        result=result,
        request=request,
        zone_select_options=zone_select_options,
        labels=labels,
        gold_dir=gold_dir,
        gold_periods=eval_gold_periods,
        confidence_level=summary.get("confidence_level") or 0.80,
    )
    _render_historical_backtest_section(
        st,
        api_url=api_url,
        zone_ids=selected_valid or result_zones,
        valid_zone_ids=valid_zone_ids,
        available_periods=periods,
        gold_periods=eval_gold_periods,
        gold_dir=gold_dir,
        min_date=min_date,
        max_date=max_date,
        include_uncertainty=include_uncertainty,
        labels=labels,
    )


def build_actual_vs_predicted_figure(
    eval_frame: pd.DataFrame,
    *,
    zone_label: str,
    confidence_level: float = 0.80,
) -> go.Figure:
    """Plot actual Gold pickups against predicted pickups (and CQR bounds if present)."""
    figure = go.Figure()
    has_uncertainty = {"predicted_lower", "predicted_upper"}.issubset(eval_frame.columns)
    if has_uncertainty:
        conf_pct = int(round(float(confidence_level) * 100))
        figure.add_trace(go.Scatter(
            x=eval_frame["forecast_timestamp"],
            y=eval_frame["predicted_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Upper bound (P90) %{y:,.1f}<extra></extra>",
        ))
        figure.add_trace(go.Scatter(
            x=eval_frame["forecast_timestamp"],
            y=eval_frame["predicted_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(242, 184, 75, 0.22)",
            name=f"Calibrated {conf_pct}% CQR prediction interval",
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Lower bound (P10) %{y:,.1f}<extra></extra>",
        ))

    figure.add_trace(go.Scatter(
        x=eval_frame["forecast_timestamp"],
        y=eval_frame["predicted_pickup_count"],
        mode="lines+markers",
        name="Predicted pickups",
        line=dict(color=TEAL, width=2.8),
        marker=dict(symbol="circle", size=7, color=TEAL),
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Predicted pickups %{y:,.1f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=eval_frame["forecast_timestamp"],
        y=eval_frame["actual_pickup_count"],
        mode="lines+markers",
        name="Actual pickups (Gold)",
        line=dict(color=NAVY, width=2.8, dash="dash"),
        marker=dict(symbol="diamond", size=7, color=NAVY),
        connectgaps=False,
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Actual pickups %{y:,.1f}<extra></extra>",
    ))
    figure.update_layout(
        title=f"Actual vs Predicted hourly pickups — {zone_label}",
        xaxis_title="Target timestamp",
        yaxis_title="Pickup count",
        hovermode="x unified",
    )
    return _style_figure(figure, height=400)


def format_comparison_table(eval_frame: pd.DataFrame) -> pd.DataFrame:
    """Format hourly Actual vs Predicted evaluation rows without fabricating missing actuals."""
    table = pd.DataFrame({
        "Timestamp": pd.to_datetime(eval_frame["forecast_timestamp"]),
        "Actual pickups": eval_frame["actual_pickup_count"],
        "Predicted pickups": eval_frame["predicted_pickup_count"],
        "Prediction error (Predicted - Actual)": eval_frame["prediction_error"],
    })
    if {"predicted_lower", "predicted_upper"}.issubset(eval_frame.columns):
        table["Lower bound (P10)"] = eval_frame["predicted_lower"]
        table["Upper bound (P90)"] = eval_frame["predicted_upper"]
    table["Observation status"] = np.where(
        eval_frame["is_actual_missing"], "Missing actual", "Matched"
    )
    return table


def _format_metric_value(value: float | None, *, suffix: str = "") -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:,.2f}{suffix}"


def _render_forecast_evaluation_section(
    st,
    *,
    result: pd.DataFrame,
    request: Mapping,
    zone_select_options: list[int],
    labels: Mapping[int, str],
    gold_dir: Path,
    gold_periods: tuple[tuple[int, int], ...],
    confidence_level: float,
) -> None:
    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(
        st,
        "Forecast Evaluation — Actual vs Predicted",
        "Compare the submitted 24-hour forecast for one selected taxi zone against actual Gold outcomes retrieved separately for evaluation.",
    )
    eval_zone = st.selectbox(
        "Taxi zone for Actual vs Predicted evaluation",
        options=zone_select_options,
        format_func=lambda zone: labels.get(int(zone), f"Zone {zone}"),
        key="forecast_eval_zone",
    )
    zone_label = labels.get(int(eval_zone), f"Zone {eval_zone}")
    try:
        eval_result = evaluate_forecast_against_gold(
            result,
            origin_timestamp=request["origin_timestamp"],
            zone_id=int(eval_zone),
            available_periods=gold_periods,
            gold_dir=gold_dir,
        )
    except Exception:
        st.warning("Actual Gold outcomes could not be retrieved for this selection.")
        return

    status = eval_result["actuals_status"]
    if status in {"unavailable", "invalid"}:
        st.info(eval_result["status_message"])
    elif status == "incomplete":
        st.warning(eval_result["status_message"])

    metrics = eval_result["metrics"]
    target_date_str = eval_result["target_date"].isoformat()
    st.markdown(
        f'<div class="cc-note"><strong>Evaluation of this selected historical forecast only</strong> '
        f'({escape(zone_label)} · target date <strong>{target_date_str}</strong> · '
        f'{metrics["matched_count"]} of {metrics["total_count"]} matched hourly observations).<br>'
        f'<span style="font-size:.88rem;color:#4D5E69">'
        f'These metrics evaluate only this selected historical forecast and do not represent overall model performance. '
        f'Missing actual hours are never substituted with zero.</span></div>',
        unsafe_allow_html=True,
    )

    m_cols = st.columns(3, gap="medium")
    m_cols[0].metric("MAE (Mean Absolute Error)", _format_metric_value(metrics["mae"]))
    m_cols[1].metric("RMSE (Root Mean Squared Error)", _format_metric_value(metrics["rmse"]))
    wape_display = (
        "N/A (zero actuals)"
        if metrics["matched_count"] > 0 and metrics["wape_percent"] is None
        else _format_metric_value(metrics["wape_percent"], suffix="%")
    )
    m_cols[2].metric("WAPE (Weighted Absolute % Error)", wape_display)
    if metrics.get("wape_note"):
        st.caption(metrics["wape_note"])

    if eval_result["has_uncertainty"] and eval_result["interval_coverage"] is not None:
        cov = eval_result["interval_coverage"]
        conf_pct = int(round(cov["confidence_level"] * 100))
        st.caption(
            f'Observed empirical interval coverage (calibrated {conf_pct}% CQR prediction interval): '
            f'{cov["covered_count"]} of {cov["matched_count"]} matched hours ({cov["coverage_rate"]:.1%}) '
            f'fell within [Lower P10, Upper P90].'
        )

    eval_frame = eval_result["frame"]
    figure = build_actual_vs_predicted_figure(
        eval_frame, zone_label=zone_label, confidence_level=confidence_level,
    )
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})

    comparison_df = format_comparison_table(eval_frame)
    st.dataframe(comparison_df, hide_index=True, use_container_width=True, height=380)


def _render_historical_backtest_section(
    st,
    *,
    api_url: str,
    zone_ids: list[int],
    valid_zone_ids: tuple[int, ...],
    available_periods: tuple[tuple[int, int], ...],
    gold_periods: tuple[tuple[int, int], ...],
    gold_dir: Path,
    min_date: date,
    max_date: date,
    include_uncertainty: bool,
    labels: Mapping[int, str],
) -> None:
    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    with st.expander("Historical Backtesting — Multi-Origin Evaluation", expanded=False):
        st.caption(
            f"Run independent historical 24-hour forecasts across multiple 23:00 origin dates (up to {MAX_BACKTEST_ORIGINS} origins per run) "
            "and score them against separately retrieved Gold actuals. Target-day actuals are never passed to the forecast API."
        )
        default_end = max(min_date, max_date - timedelta(days=1))
        default_start = max(min_date, default_end - timedelta(days=2))
        b_cols = st.columns(3, gap="medium")
        bt_start = b_cols[0].date_input(
            "Start origin date",
            value=default_start,
            min_value=min_date,
            max_value=max_date,
            format="YYYY-MM-DD",
            key="backtest_start_date",
        )
        bt_end = b_cols[1].date_input(
            "End origin date",
            value=default_end,
            min_value=min_date,
            max_value=max_date,
            format="YYYY-MM-DD",
            key="backtest_end_date",
        )
        cadence_label = b_cols[2].selectbox(
            "Origin cadence",
            options=["Daily (every 1 day)", "Weekly (every 7 days)"],
            key="backtest_cadence",
        )
        step_days = 7 if cadence_label.startswith("Weekly") else 1
        candidate_dates, bt_error = select_backtest_origin_dates(
            bt_start, bt_end, step_days=step_days, available_periods=available_periods,
        )
        if bt_error:
            st.warning(bt_error)
        elif candidate_dates:
            zone_preview = ", ".join(labels.get(z, f"Zone {z}") for z in zone_ids[:4])
            if len(zone_ids) > 4:
                zone_preview += f" (+{len(zone_ids) - 4} more)"
            st.caption(
                f"Selected {len(candidate_dates)} origin date(s): "
                f"{', '.join(day.isoformat() for day in candidate_dates)} · Zones: {zone_preview}"
            )
        run_bt = st.button(
            "Run Historical Backtest",
            disabled=bool(bt_error) or not zone_ids,
            key="run_historical_backtest",
        )
        if run_bt:
            with st.spinner(f"Running {len(candidate_dates)} independent forecast(s) via FastAPI…"):
                try:
                    bt_result = run_historical_backtest(
                        candidate_dates,
                        zone_ids,
                        base_url=api_url,
                        valid_zone_ids=valid_zone_ids,
                        available_periods=available_periods,
                        gold_periods=gold_periods,
                        gold_dir=gold_dir,
                        include_uncertainty=include_uncertainty,
                    )
                    st.session_state["backtest_result"] = bt_result
                    st.session_state.pop("backtest_error", None)
                except Exception as exc:
                    st.session_state["backtest_error"] = str(exc)

        if st.session_state.get("backtest_error"):
            st.error(st.session_state["backtest_error"])
        if "backtest_result" in st.session_state:
            bt_result = st.session_state["backtest_result"]
            agg = bt_result["aggregate_metrics"]
            st.caption(
                f'Aggregate metrics across {agg["origins_requested"]} historical origin(s) '
                f'({agg["matched_observations"]} of {agg["expected_observations"]} zone-hour observations matched). '
                "These metrics evaluate only the backtested historical window and zones, not overall model performance."
            )
            agg_cols = st.columns(3, gap="medium")
            agg_cols[0].metric("Aggregate MAE", _format_metric_value(agg["mae"]))
            agg_cols[1].metric("Aggregate RMSE", _format_metric_value(agg["rmse"]))
            agg_wape = (
                "N/A (zero actuals)"
                if agg["matched_observations"] > 0 and agg["wape_percent"] is None
                else _format_metric_value(agg["wape_percent"], suffix="%")
            )
            agg_cols[2].metric("Aggregate WAPE", agg_wape)
            if agg.get("wape_note"):
                st.caption(agg["wape_note"])
            for warning_text in bt_result.get("warnings", []):
                st.warning(warning_text)
            per_origin = bt_result["per_origin"].rename(columns={
                "origin_date": "Origin date",
                "target_date": "Target date",
                "matched_observations": "Matched obs",
                "expected_observations": "Expected obs",
                "missing_observations": "Missing obs",
                "mae": "MAE",
                "rmse": "RMSE",
                "wape_percent": "WAPE (%)",
                "actual_sum": "Total actual",
                "predicted_sum": "Total predicted",
                "actuals_status": "Actuals status",
            })
            display_cols = [
                "Origin date", "Target date", "Matched obs", "Expected obs",
                "MAE", "RMSE", "WAPE (%)", "Total actual", "Total predicted", "Actuals status",
            ]
            st.dataframe(per_origin[display_cols], hide_index=True, use_container_width=True)
