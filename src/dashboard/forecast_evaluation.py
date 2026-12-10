"""Actual vs Predicted forecast evaluation and multi-origin historical backtesting.

This module strictly separates historical Gold outcome retrieval from model
forecast generation. Forecasts are generated through the existing FastAPI
service (which reads only features at or before the 23:00 origin), while Gold
pickup counts for the target 24-hour window are queried afterward strictly for
evaluation. Missing Gold observations remain NaN and are never substituted with
zero.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import httpx
import numpy as np
import pandas as pd

from src.dashboard.data import GOLD_DIR, gold_data_availability, query_gold_demand

MAX_BACKTEST_ORIGINS = 14
_GOLD_REQUIRED_COLUMNS = {"pickup_hour", "pickup_zone_id", "pickup_count"}
_PREDICTION_REQUIRED_COLUMNS = {"forecast_timestamp", "pickup_zone_id", "predicted_pickup_count"}


def _empty_actuals_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["pickup_hour", "pickup_zone_id", "pickup_count"])


def _normalize_origin_timestamp(origin_timestamp: str | datetime | pd.Timestamp) -> pd.Timestamp:
    try:
        origin = pd.Timestamp(origin_timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid forecast origin timestamp: {origin_timestamp!r}") from exc
    if pd.isna(origin):
        raise ValueError("Forecast origin timestamp cannot be null.")
    if origin.tz is not None:
        raise ValueError("Forecast origin timestamp must be timezone-naive.")
    if origin.minute or origin.second or origin.microsecond or origin.nanosecond or origin.hour != 23:
        raise ValueError("Forecast origin timestamp must be aligned to 23:00.")
    return origin


def _normalize_zone_ids(zone_ids: Iterable[int]) -> list[int]:
    if isinstance(zone_ids, (str, bytes)):
        raise TypeError("zone_ids must be an iterable of integer taxi zone IDs.")
    normalized: list[int] = []
    for value in zone_ids:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"Taxi zone IDs must be integers; received {value!r}.")
        zone_int = int(value)
        if zone_int <= 0:
            raise ValueError(f"Taxi zone IDs must be positive integers; received {zone_int}.")
        normalized.append(zone_int)
    if not normalized:
        raise ValueError("At least one taxi zone ID is required.")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Requested taxi zone IDs must be unique.")
    return normalized


def _resolve_gold_periods(
    available_periods: Iterable[tuple[int, int]] | None,
    gold_dir: Path,
) -> set[tuple[int, int]]:
    if available_periods is None:
        return set(gold_data_availability(gold_dir).get("periods", ()))
    return {(int(year), int(month)) for year, month in available_periods}


def retrieve_target_actuals(
    origin_timestamp: str | datetime | pd.Timestamp,
    zone_ids: Iterable[int],
    *,
    available_periods: Iterable[tuple[int, int]] | None = None,
    gold_dir: Path = GOLD_DIR,
    gold_query=query_gold_demand,
) -> dict[str, Any]:
    """Retrieve actual Gold pickup counts for the 24-hour target window after origin."""
    origin = _normalize_origin_timestamp(origin_timestamp)
    zones = _normalize_zone_ids(zone_ids)
    target_timestamps = [origin + pd.Timedelta(step, unit="h") for step in range(1, 25)]
    target_start_date = target_timestamps[0].date()
    target_end_date = target_timestamps[-1].date()

    periods = _resolve_gold_periods(available_periods, gold_dir)
    required_months = {(ts.year, ts.month) for ts in target_timestamps}
    missing_months = sorted(required_months.difference(periods))
    if not periods or missing_months:
        month_labels = ", ".join(f"{year:04d}-{month:02d}" for year, month in missing_months)
        detail = (
            f"Actual Gold pickup records are unavailable for target date {target_start_date.isoformat()} "
            f"(missing Gold partition(s): {month_labels})."
            if missing_months
            else f"No Gold partitions are available at {gold_dir}."
        )
        return {
            "available": False,
            "status": "unavailable",
            "message": detail,
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }

    raw = gold_query(
        target_start_date.isoformat(),
        target_end_date.isoformat(),
        (0, 23),
        tuple(zones),
        gold_dir,
    )
    if raw is None or raw.empty:
        return {
            "available": False,
            "status": "unavailable",
            "message": (
                f"No actual Gold pickup records were found for target date {target_start_date.isoformat()} "
                "and the selected taxi zone(s)."
            ),
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }

    if not _GOLD_REQUIRED_COLUMNS.issubset(raw.columns):
        missing_cols = sorted(_GOLD_REQUIRED_COLUMNS.difference(raw.columns))
        return {
            "available": False,
            "status": "invalid",
            "message": f"Actual Gold data is missing required column(s): {', '.join(missing_cols)}.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }

    cleaned = raw.loc[:, ["pickup_hour", "pickup_zone_id", "pickup_count"]].copy()
    cleaned["pickup_hour"] = pd.to_datetime(cleaned["pickup_hour"], errors="coerce")
    if cleaned["pickup_hour"].isna().any():
        return {
            "available": False,
            "status": "invalid",
            "message": "Actual Gold records contain invalid timestamps and were withheld.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }
    if getattr(cleaned["pickup_hour"].dt, "tz", None) is not None:
        return {
            "available": False,
            "status": "invalid",
            "message": "Actual Gold timestamps must be timezone-naive and were withheld.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }
    if cleaned["pickup_hour"].ne(cleaned["pickup_hour"].dt.floor("h")).any():
        return {
            "available": False,
            "status": "invalid",
            "message": "Actual Gold records contain non-hourly timestamps and were withheld.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }

    zone_vals = pd.to_numeric(cleaned["pickup_zone_id"], errors="coerce")
    if zone_vals.isna().any() or zone_vals.mod(1).ne(0).any():
        return {
            "available": False,
            "status": "invalid",
            "message": "Actual Gold records contain invalid taxi zone IDs and were withheld.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }
    cleaned["pickup_zone_id"] = zone_vals.astype("int64")

    cleaned = cleaned.loc[
        cleaned["pickup_hour"].isin(target_timestamps) & cleaned["pickup_zone_id"].isin(zones)
    ].copy()
    if cleaned.empty:
        return {
            "available": False,
            "status": "unavailable",
            "message": (
                f"No actual Gold pickup records matched target date {target_start_date.isoformat()} "
                "and the selected taxi zone(s)."
            ),
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }

    if cleaned.duplicated(["pickup_hour", "pickup_zone_id"]).any():
        return {
            "available": False,
            "status": "invalid",
            "message": "Actual Gold records contain duplicate zone-hour rows and were withheld.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }

    counts = pd.to_numeric(cleaned["pickup_count"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    finite_mask = np.isfinite(counts)
    if np.isinf(pd.to_numeric(cleaned["pickup_count"], errors="coerce").to_numpy(dtype="float64", na_value=0.0)).any():
        return {
            "available": False,
            "status": "invalid",
            "message": "Actual Gold records contain non-finite pickup counts and were withheld.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }
    if (counts[finite_mask] < 0).any():
        return {
            "available": False,
            "status": "invalid",
            "message": "Actual Gold records contain negative pickup counts and were withheld.",
            "target_date": target_start_date,
            "target_timestamps": target_timestamps,
            "frame": _empty_actuals_frame(),
        }
    cleaned["pickup_count"] = counts
    cleaned = cleaned.sort_values(["pickup_hour", "pickup_zone_id"]).reset_index(drop=True)
    return {
        "available": True,
        "status": "ok",
        "message": None,
        "target_date": target_start_date,
        "target_timestamps": target_timestamps,
        "frame": cleaned,
    }


def compute_evaluation_metrics(
    actual: Iterable[float] | pd.Series | np.ndarray,
    predicted: Iterable[float] | pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Compute MAE, RMSE, and WAPE over matched finite observations only."""
    actual_arr = np.asarray(actual, dtype="float64")
    pred_arr = np.asarray(predicted, dtype="float64")
    if actual_arr.shape != pred_arr.shape:
        raise ValueError("Actual and predicted arrays must share the same shape.")

    valid = np.isfinite(actual_arr) & np.isfinite(pred_arr)
    total_count = int(actual_arr.size)
    matched_count = int(valid.sum())
    missing_count = total_count - matched_count
    if matched_count == 0:
        return {
            "matched_count": 0,
            "total_count": total_count,
            "missing_count": missing_count,
            "mae": None,
            "rmse": None,
            "wape_percent": None,
            "actual_sum": None,
            "abs_error_sum": 0.0,
            "sq_error_sum": 0.0,
            "actual_abs_sum": 0.0,
            "wape_note": "No matched actual observations are available.",
        }

    actual_valid = actual_arr[valid]
    pred_valid = pred_arr[valid]
    errors = pred_valid - actual_valid
    abs_error_sum = float(np.abs(errors).sum())
    sq_error_sum = float(np.square(errors).sum())
    actual_abs_sum = float(np.abs(actual_valid).sum())
    actual_sum = float(actual_valid.sum())
    mae = abs_error_sum / matched_count
    rmse = math.sqrt(sq_error_sum / matched_count)
    if actual_abs_sum > 0.0:
        wape_percent: float | None = 100.0 * abs_error_sum / actual_abs_sum
        wape_note = None
    else:
        wape_percent = None
        wape_note = "WAPE is undefined because total matched actual pickups equal zero."

    return {
        "matched_count": matched_count,
        "total_count": total_count,
        "missing_count": missing_count,
        "mae": mae,
        "rmse": rmse,
        "wape_percent": wape_percent,
        "actual_sum": actual_sum,
        "abs_error_sum": abs_error_sum,
        "sq_error_sum": sq_error_sum,
        "actual_abs_sum": actual_abs_sum,
        "wape_note": wape_note,
    }


def align_forecast_with_actuals(
    predictions: pd.DataFrame,
    actuals: pd.DataFrame | None,
    *,
    zone_id: int | None = None,
) -> dict[str, Any]:
    """Match forecast predictions with Gold actuals strictly by timestamp and zone ID."""
    if not _PREDICTION_REQUIRED_COLUMNS.issubset(predictions.columns):
        missing = sorted(_PREDICTION_REQUIRED_COLUMNS.difference(predictions.columns))
        raise ValueError(f"Forecast predictions are missing required column(s): {', '.join(missing)}.")
    if predictions.empty:
        raise ValueError("Forecast predictions cannot be empty.")

    pred = predictions.copy()
    pred["forecast_timestamp"] = pd.to_datetime(pred["forecast_timestamp"], errors="raise")
    if getattr(pred["forecast_timestamp"].dt, "tz", None) is not None:
        raise ValueError("Forecast timestamps must be timezone-naive.")
    pred["pickup_zone_id"] = pd.to_numeric(pred["pickup_zone_id"], errors="raise").astype("int64")
    pred["predicted_pickup_count"] = pd.to_numeric(pred["predicted_pickup_count"], errors="raise").astype("float64")

    if zone_id is not None:
        target_zone = int(zone_id)
        pred = pred.loc[pred["pickup_zone_id"].eq(target_zone)].copy()
        if pred.empty:
            raise ValueError(f"Zone {target_zone} is not present in the forecast results.")

    if pred.duplicated(["forecast_timestamp", "pickup_zone_id"]).any():
        raise ValueError("Forecast predictions contain duplicate (forecast_timestamp, pickup_zone_id) keys.")

    if actuals is None or actuals.empty:
        merged = pred.copy()
        merged["actual_pickup_count"] = np.nan
    else:
        if not _GOLD_REQUIRED_COLUMNS.issubset(actuals.columns):
            missing = sorted(_GOLD_REQUIRED_COLUMNS.difference(actuals.columns))
            raise ValueError(f"Actual Gold records are missing required column(s): {', '.join(missing)}.")
        act = actuals.loc[:, ["pickup_hour", "pickup_zone_id", "pickup_count"]].copy()
        act["pickup_hour"] = pd.to_datetime(act["pickup_hour"], errors="raise")
        if getattr(act["pickup_hour"].dt, "tz", None) is not None:
            raise ValueError("Actual Gold timestamps must be timezone-naive.")
        act["pickup_zone_id"] = pd.to_numeric(act["pickup_zone_id"], errors="raise").astype("int64")
        act["pickup_count"] = pd.to_numeric(act["pickup_count"], errors="coerce").astype("float64")
        if act.duplicated(["pickup_hour", "pickup_zone_id"]).any():
            raise ValueError("Actual Gold records contain duplicate (pickup_hour, pickup_zone_id) keys.")
        act = act.rename(
            columns={"pickup_hour": "forecast_timestamp", "pickup_count": "actual_pickup_count"}
        )
        merged = pred.merge(
            act,
            on=["forecast_timestamp", "pickup_zone_id"],
            how="left",
            validate="one_to_one",
        )

    merged = merged.sort_values(["forecast_timestamp", "pickup_zone_id"]).reset_index(drop=True)
    actual_vals = merged["actual_pickup_count"].to_numpy(dtype="float64", na_value=np.nan)
    pred_vals = merged["predicted_pickup_count"].to_numpy(dtype="float64", na_value=np.nan)
    matched = np.isfinite(actual_vals) & np.isfinite(pred_vals)

    merged["prediction_error"] = np.where(matched, pred_vals - actual_vals, np.nan)
    merged["absolute_error"] = np.where(matched, np.abs(pred_vals - actual_vals), np.nan)
    merged["is_actual_missing"] = ~np.isfinite(actual_vals)

    has_uncertainty = {"predicted_lower", "predicted_upper"}.issubset(merged.columns)
    interval_coverage = None
    if has_uncertainty:
        low_vals = pd.to_numeric(merged["predicted_lower"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        high_vals = pd.to_numeric(merged["predicted_upper"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        valid_interval = matched & np.isfinite(low_vals) & np.isfinite(high_vals)
        inside = (actual_vals >= low_vals) & (actual_vals <= high_vals)
        merged["within_interval"] = pd.Series(
            np.where(valid_interval, inside, np.nan),
            index=merged.index,
            dtype="float64",
        )
        if valid_interval.any():
            conf_level = (
                float(merged["confidence_level"].iloc[0])
                if "confidence_level" in merged.columns and pd.notna(merged["confidence_level"].iloc[0])
                else 0.80
            )
            covered_count = int(inside[valid_interval].sum())
            valid_count = int(valid_interval.sum())
            interval_coverage = {
                "covered_count": covered_count,
                "matched_count": valid_count,
                "coverage_rate": covered_count / valid_count,
                "confidence_level": conf_level,
            }

    metrics = compute_evaluation_metrics(actual_vals, pred_vals)
    return {
        "frame": merged,
        "metrics": metrics,
        "has_uncertainty": has_uncertainty,
        "interval_coverage": interval_coverage,
    }


def evaluate_forecast_against_gold(
    forecast_df: pd.DataFrame,
    *,
    origin_timestamp: str | datetime | pd.Timestamp,
    zone_id: int,
    available_periods: Iterable[tuple[int, int]] | None = None,
    gold_dir: Path = GOLD_DIR,
    gold_query=query_gold_demand,
) -> dict[str, Any]:
    """Evaluate a single forecast's predictions for one selected taxi zone against Gold."""
    target_zone = int(zone_id)
    actual_result = retrieve_target_actuals(
        origin_timestamp,
        [target_zone],
        available_periods=available_periods,
        gold_dir=gold_dir,
        gold_query=gold_query,
    )
    aligned = align_forecast_with_actuals(
        forecast_df,
        actual_result["frame"] if actual_result["available"] else None,
        zone_id=target_zone,
    )
    metrics = aligned["metrics"]
    if not actual_result["available"]:
        status = actual_result["status"]
        message = actual_result["message"]
    elif metrics["matched_count"] == 0:
        status = "unavailable"
        message = (
            f"No matched actual Gold records were found for target date "
            f"{actual_result['target_date'].isoformat()} and zone {target_zone}."
        )
    elif metrics["missing_count"] > 0:
        status = "incomplete"
        message = (
            f"Incomplete actual Gold coverage for target date {actual_result['target_date'].isoformat()} "
            f"and zone {target_zone}: {metrics['matched_count']} of {metrics['total_count']} hours matched. "
            f"Missing {metrics['missing_count']} hour(s) are left blank and excluded from metrics (never substituted with zero)."
        )
    else:
        status = "complete"
        message = None

    return {
        "origin_timestamp": str(origin_timestamp),
        "target_date": actual_result["target_date"],
        "zone_id": target_zone,
        "actuals_status": status,
        "status_message": message,
        "frame": aligned["frame"],
        "metrics": metrics,
        "has_uncertainty": aligned["has_uncertainty"],
        "interval_coverage": aligned["interval_coverage"],
    }


def select_backtest_origin_dates(
    start_date: date,
    end_date: date,
    *,
    step_days: int = 1,
    available_periods: Iterable[tuple[int, int]],
    max_origins: int = MAX_BACKTEST_ORIGINS,
) -> tuple[list[date], str | None]:
    """Build and validate a bounded list of historical 23:00 forecast origin dates."""
    from src.dashboard.forecast_studio import validate_forecast_origin

    if end_date < start_date:
        return [], "Backtest end origin date must be on or after the start origin date."
    if int(step_days) < 1:
        return [], "Backtest step days must be at least 1."

    candidates: list[date] = []
    cursor = start_date
    step = timedelta(days=int(step_days))
    while cursor <= end_date:
        candidates.append(cursor)
        if len(candidates) > max_origins:
            return [], (
                f"Select at most {max_origins} historical origin dates per backtest run "
                "to keep API requests responsive."
            )
        cursor += step

    for candidate in candidates:
        _, error = validate_forecast_origin(candidate, available_periods)
        if error:
            return [], f"Invalid origin date {candidate.isoformat()}: {error}"
    return candidates, None


def run_historical_backtest(
    origin_dates: Iterable[date | datetime | str],
    zone_ids: Iterable[int],
    *,
    base_url: str,
    valid_zone_ids: Iterable[int],
    available_periods: Iterable[tuple[int, int]],
    gold_periods: Iterable[tuple[int, int]] | None = None,
    gold_dir: Path = GOLD_DIR,
    include_uncertainty: bool = False,
    post=httpx.post,
    gold_query=query_gold_demand,
    forecast_caller=None,
    max_origins: int = MAX_BACKTEST_ORIGINS,
) -> dict[str, Any]:
    """Run independent historical forecasts across multiple origins and score against Gold.

    Each origin date is requested independently through the Forecast API using
    only feature data up to that origin's 23:00 bucket; Gold target actuals are
    retrieved separately for evaluation.
    """
    from src.dashboard.forecast_studio import build_forecast_request, call_forecast_api

    caller = forecast_caller or call_forecast_api
    raw_dates = list(origin_dates)
    if not raw_dates:
        raise ValueError("Select at least one historical forecast origin date.")
    if len(raw_dates) > max_origins:
        raise ValueError(f"Backtesting supports at most {max_origins} origin dates per run.")

    requests: list[tuple[date, dict]] = []
    seen_origins: set[str] = set()
    for item in raw_dates:
        req = build_forecast_request(
            item,
            zone_ids,
            valid_zone_ids=valid_zone_ids,
            available_periods=available_periods,
            include_uncertainty=include_uncertainty,
        )
        origin_ts = req["origin_timestamp"]
        if origin_ts in seen_origins:
            raise ValueError(f"Duplicate backtest origin date: {origin_ts}")
        seen_origins.add(origin_ts)
        requests.append((pd.Timestamp(origin_ts).date(), req))

    requests.sort(key=lambda pair: pair[0])
    selected_zones = list(requests[0][1]["zone_ids"])

    per_origin_rows: list[dict[str, Any]] = []
    aligned_frames: list[pd.DataFrame] = []
    warnings: list[str] = []

    total_matched = 0
    total_expected = 0
    total_abs_error = 0.0
    total_sq_error = 0.0
    total_actual_abs = 0.0

    for origin_day, request in requests:
        origin_ts = request["origin_timestamp"]
        forecast_frame = caller(base_url, request, post=post)
        actual_result = retrieve_target_actuals(
            origin_ts,
            selected_zones,
            available_periods=gold_periods,
            gold_dir=gold_dir,
            gold_query=gold_query,
        )
        aligned = align_forecast_with_actuals(
            forecast_frame,
            actual_result["frame"] if actual_result["available"] else None,
        )
        metrics = aligned["metrics"]
        frame_with_origin = aligned["frame"].copy()
        frame_with_origin.insert(0, "origin_timestamp", origin_ts)
        aligned_frames.append(frame_with_origin)

        if not actual_result["available"]:
            status = actual_result["status"]
            note = actual_result["message"]
        elif metrics["matched_count"] == 0:
            status = "unavailable"
            note = f"No matched Gold actuals for target date {actual_result['target_date'].isoformat()}."
        elif metrics["missing_count"] > 0:
            status = "incomplete"
            note = (
                f"Incomplete Gold actuals for {actual_result['target_date'].isoformat()}: "
                f"{metrics['matched_count']}/{metrics['total_count']} zone-hours matched."
            )
        else:
            status = "complete"
            note = None

        if note:
            warnings.append(f"{origin_day.isoformat()} → {actual_result['target_date'].isoformat()}: {note}")

        total_matched += metrics["matched_count"]
        total_expected += metrics["total_count"]
        total_abs_error += metrics["abs_error_sum"]
        total_sq_error += metrics["sq_error_sum"]
        total_actual_abs += metrics["actual_abs_sum"]

        per_origin_rows.append({
            "origin_date": origin_day,
            "origin_timestamp": origin_ts,
            "target_date": actual_result["target_date"],
            "matched_observations": metrics["matched_count"],
            "expected_observations": metrics["total_count"],
            "missing_observations": metrics["missing_count"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "wape_percent": metrics["wape_percent"],
            "actual_sum": metrics["actual_sum"],
            "predicted_sum": float(frame_with_origin["predicted_pickup_count"].sum()),
            "actuals_status": status,
        })

    aggregate = {
        "origins_requested": len(requests),
        "origins_with_complete_actuals": sum(1 for row in per_origin_rows if row["actuals_status"] == "complete"),
        "matched_observations": total_matched,
        "expected_observations": total_expected,
        "missing_observations": total_expected - total_matched,
        "mae": (total_abs_error / total_matched) if total_matched > 0 else None,
        "rmse": math.sqrt(total_sq_error / total_matched) if total_matched > 0 else None,
        "wape_percent": (100.0 * total_abs_error / total_actual_abs) if total_actual_abs > 0.0 else None,
        "wape_note": (
            None
            if total_actual_abs > 0.0
            else (
                "No matched actual observations are available."
                if total_matched == 0
                else "WAPE is undefined because total matched actual pickups equal zero."
            )
        ),
    }

    return {
        "origin_dates": [origin_day for origin_day, _ in requests],
        "zone_ids": selected_zones,
        "aggregate_metrics": aggregate,
        "per_origin": pd.DataFrame(per_origin_rows),
        "matched_rows": pd.concat(aligned_frames, ignore_index=True) if aligned_frames else pd.DataFrame(),
        "warnings": warnings,
    }
