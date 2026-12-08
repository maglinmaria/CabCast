"""Read-only dashboard status helpers. No forecasting logic lives here."""
from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from src.models.model_loader import (
    REGISTERED_MODEL_NAME,
    REGISTERED_MODEL_VERSION,
    resolve_champion_version,
)

BASE_DIR = Path(os.environ.get("CABCAST_BASE_DIR", Path(__file__).resolve().parents[2]))
def normalize_api_base_url(value: str) -> str:
    """Accept a service base or endpoint URL and normalize to the API base."""
    url = str(value).strip().rstrip("/")
    for suffix in ("/health", "/forecast"):
        if url.lower().endswith(suffix):
            return url[:-len(suffix)]
    return url


def resolve_api_url() -> str:
    """Resolve the backend Forecast API URL from env, Streamlit secrets, or local default."""
    configured = os.environ.get("CABCAST_API_URL", "").strip()
    if not configured:
        try:
            import streamlit as st

            if hasattr(st, "runtime") and st.runtime.exists():
                secret_val = st.secrets.get("CABCAST_API_URL")
                if isinstance(secret_val, str):
                    configured = secret_val.strip()
        except Exception:
            configured = ""
    return normalize_api_base_url(configured or "http://127.0.0.1:8000")


DEFAULT_API_URL = resolve_api_url()
FEATURE_DIR = BASE_DIR / "data" / "features"
GOLD_DIR = BASE_DIR / "data" / "gold"
ZONE_LOOKUP_PATH = BASE_DIR / "data" / "bronze" / "reference" / "taxi_zone_lookup.csv"
ZONE_BOUNDARY_PATH = BASE_DIR / "data" / "bronze" / "reference" / "taxi_zones.zip"
FINAL_EVALUATION_PATH = BASE_DIR / "output" / "model_evaluation" / "lightgbm_final_test_2022.json"
GOLD_COLUMNS = ("pickup_hour", "pickup_zone_id", "pickup_count")


def gold_data_availability(gold_dir: Path = GOLD_DIR) -> dict:
    """Inspect Gold partition names to establish actual monthly coverage."""
    periods = set()
    for path in Path(gold_dir).glob("year=*/month=*/part-00000.parquet"):
        try:
            year_part = next(part for part in path.parts if part.startswith("year="))
            month_part = next(part for part in path.parts if part.startswith("month="))
            year, month = int(year_part[5:]), int(month_part[6:])
            if 1 <= month <= 12 and path.is_file() and path.stat().st_size > 0:
                periods.add((year, month))
        except (StopIteration, ValueError):
            continue
    ordered = sorted(periods)
    if not ordered:
        return {"available": False, "periods": (), "first_date": None, "last_date": None,
                "missing_months": (), "gold_dir": str(gold_dir)}
    all_periods = []
    year, month = ordered[0]
    while (year, month) <= ordered[-1]:
        all_periods.append((year, month))
        month += 1
        if month > 12:
            month, year = 1, year + 1
    missing = tuple(period for period in all_periods if period not in periods)
    last_year, last_month = ordered[-1]
    last_date = (pd.Timestamp(last_year, last_month, 1) + pd.offsets.MonthEnd(1)).date()
    return {"available": not missing, "periods": tuple(ordered),
            "first_date": pd.Timestamp(ordered[0][0], ordered[0][1], 1).date(),
            "last_date": last_date, "missing_months": missing, "gold_dir": str(gold_dir)}


def historical_pickup_total(gold_dir: Path = GOLD_DIR) -> int | None:
    """Return the actual summed Gold pickup count, or None when unavailable."""
    try:
        import pyarrow.dataset as ds
        dataset = ds.dataset(str(gold_dir), format="parquet", partitioning="hive")
        table = dataset.to_table(columns=["pickup_count"])
        return int(table.column("pickup_count").to_numpy().sum())
    except (OSError, ValueError, KeyError, FileNotFoundError):
        return None


def validate_demand_selection(start_date, end_date, hour_range, zone_ids,
                              available_periods, valid_zone_ids,
                              max_days: int | None = None) -> tuple[bool, str | None]:
    """Validate requested date/hour/zone filters against actual source coverage."""
    try:
        start, end = pd.Timestamp(start_date).date(), pd.Timestamp(end_date).date()
    except (TypeError, ValueError):
        return False, "Choose valid start and end dates from the available Gold data."
    if end < start:
        return False, "The end date must be on or after the start date."
    if max_days is not None and (end - start).days + 1 > max_days:
        return False, f"Choose a period of {max_days} days or less to keep the query responsive."
    available = set(available_periods)
    period = pd.Timestamp(start.year, start.month, 1)
    final = pd.Timestamp(end.year, end.month, 1)
    while period <= final:
        if (period.year, period.month) not in available:
            return False, f"Gold data is unavailable for {period:%Y-%m}. Choose a period with complete source partitions."
        period += pd.offsets.MonthBegin(1)
    if not isinstance(hour_range, (tuple, list)) or len(hour_range) != 2:
        return False, "Choose an hourly range with a start and end hour."
    try:
        first_hour, last_hour = map(int, hour_range)
    except (TypeError, ValueError):
        return False, "Hours must be whole numbers from 0 through 23."
    if not (0 <= first_hour <= last_hour <= 23):
        return False, "Choose an hour range between 00:00 and 23:00."
    try:
        selected_zones = {int(zone) for zone in zone_ids}
    except (TypeError, ValueError):
        return False, "Taxi zone selections must be integer TLC LocationIDs."
    if not selected_zones:
        return False, "Select at least one taxi zone."
    invalid_zones = selected_zones.difference(int(zone) for zone in valid_zone_ids)
    if invalid_zones:
        return False, f"Unknown taxi zone ID(s): {sorted(invalid_zones)}. Refresh the TLC lookup selection."
    return True, None


def query_gold_demand(start_date, end_date, hour_range, zone_ids,
                      gold_dir: Path = GOLD_DIR) -> pd.DataFrame:
    """Read only selected Gold months, columns, dates, and zone IDs via PyArrow."""
    import pyarrow.dataset as ds

    start = pd.Timestamp(start_date).normalize()
    end_day = pd.Timestamp(end_date).date()
    end_exclusive = pd.Timestamp(end_day + timedelta(days=1))
    first_period = (start.year, start.month)
    last_period = (end_day.year, end_day.month)
    partitions = []
    year, month = first_period
    while (year, month) <= last_period:
        partitions.append((year, month))
        month += 1
        if month > 12:
            month, year = 1, year + 1
    dataset = ds.dataset(str(gold_dir), format="parquet", partitioning="hive")
    partition_filter = None
    for year, month in partitions:
        expression = (ds.field("year") == year) & (ds.field("month") == month)
        partition_filter = expression if partition_filter is None else partition_filter | expression
    filter_expression = (
        partition_filter
        & (ds.field("pickup_hour") >= start.to_pydatetime())
        & (ds.field("pickup_hour") < end_exclusive.to_pydatetime())
        & ds.field("pickup_zone_id").isin([int(zone) for zone in zone_ids])
    )
    table = dataset.to_table(columns=list(GOLD_COLUMNS), filter=filter_expression)
    frame = table.to_pandas()
    first_hour, last_hour = map(int, hour_range)
    if not frame.empty:
        frame = frame.loc[frame["pickup_hour"].dt.hour.between(first_hour, last_hour)].copy()
    return frame.reset_index(drop=True)


def query_gold_demand_aggregates(start_date, end_date, hour_range, zone_ids,
                                 gold_dir: Path = GOLD_DIR, weekdays=None) -> dict:
    """Stream selected Gold rows and retain only chart-grain aggregates.

    Long date ranges do not materialize all hourly-zone rows. PyArrow reads
    bounded batches and accumulates daily, hourly, weekday-hour, zone, and
    selected-zone-hour summaries for the rendered page.
    """
    import pyarrow.dataset as ds

    start = pd.Timestamp(start_date).normalize()
    end_day = pd.Timestamp(end_date).date()
    end_exclusive = pd.Timestamp(end_day + timedelta(days=1))
    first_period, last_period = (start.year, start.month), (end_day.year, end_day.month)
    partitions = []
    year, month = first_period
    while (year, month) <= last_period:
        partitions.append((year, month))
        month += 1
        if month > 12:
            month, year = 1, year + 1
    dataset = ds.dataset(str(gold_dir), format="parquet", partitioning="hive")
    partition_filter = None
    for year, month in partitions:
        expression = (ds.field("year") == year) & (ds.field("month") == month)
        partition_filter = expression if partition_filter is None else partition_filter | expression
    zone_ids = tuple(sorted({int(zone) for zone in zone_ids}))
    first_hour, last_hour = map(int, hour_range)
    selected_weekdays = None if weekdays is None else tuple(sorted({int(day) for day in weekdays}))
    if selected_weekdays is not None and any(day < 0 or day > 6 for day in selected_weekdays):
        raise ValueError("Weekdays must be integers from 0 (Monday) through 6 (Sunday).")
    filter_expression = (
        partition_filter
        & (ds.field("pickup_hour") >= start.to_pydatetime())
        & (ds.field("pickup_hour") < end_exclusive.to_pydatetime())
        & ds.field("pickup_zone_id").isin(list(zone_ids))
    )

    daily_parts, hourly_parts, day_hour_parts, zone_parts, zone_hour_parts, zone_daily_parts = [], [], [], [], [], []
    source_rows = 0
    scanner = dataset.scanner(columns=list(GOLD_COLUMNS), filter=filter_expression, batch_size=65_536)
    for batch in scanner.to_batches():
        part = batch.to_pandas()
        part = part.loc[part["pickup_hour"].dt.hour.between(first_hour, last_hour)].copy()
        if selected_weekdays is not None:
            part = part.loc[part["pickup_hour"].dt.dayofweek.isin(selected_weekdays)].copy()
        if part.empty:
            continue
        source_rows += len(part)
        part["date"] = part["pickup_hour"].dt.normalize()
        part["hour"] = part["pickup_hour"].dt.hour.astype("int8")
        daily_parts.append(part.groupby("date", as_index=False)["pickup_count"].sum())
        hourly_parts.append(part.groupby("hour", as_index=False)["pickup_count"].sum())
        day_hour_parts.append(part.groupby(["date", "hour"], as_index=False)["pickup_count"].sum())
        zone_parts.append(part.groupby("pickup_zone_id", as_index=False)["pickup_count"].sum())
        zone_hour_parts.append(part.groupby(["pickup_zone_id", "hour"], as_index=False)["pickup_count"].sum())
        zone_daily_parts.append(part.groupby(["pickup_zone_id", "date"], as_index=False)["pickup_count"].sum())

    def combine(parts: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame(columns=[*keys, "pickup_count"])
        return pd.concat(parts, ignore_index=True).groupby(keys, as_index=False)["pickup_count"].sum()

    daily = combine(daily_parts, ["date"])
    hourly = combine(hourly_parts, ["hour"])
    day_hour = combine(day_hour_parts, ["date", "hour"])
    zone_totals = combine(zone_parts, ["pickup_zone_id"])
    zone_hourly = combine(zone_hour_parts, ["pickup_zone_id", "hour"])
    zone_daily = combine(zone_daily_parts, ["pickup_zone_id", "date"])
    return {"daily": daily, "hourly": hourly, "day_hour": day_hour,
            "zone_totals": zone_totals, "zone_hourly": zone_hourly,
            "zone_daily": zone_daily,
            "source_rows": int(source_rows), "zone_ids": zone_ids}


def finalize_demand_aggregates(tables: dict, zone_lookup: pd.DataFrame,
                               selected_zone_id: int | None = None) -> dict:
    """Attach TLC labels and the selected-zone profile to cached aggregate tables."""
    daily, hourly, day_hour = tables["daily"], tables["hourly"], tables["day_hour"]
    zone_totals, zone_hourly = tables["zone_totals"], tables["zone_hourly"]
    zone_ids, source_rows = tables["zone_ids"], tables["source_rows"]
    if not source_rows or daily.empty or zone_totals.empty:
        return {"empty": True, "total_pickups": 0, "daily": pd.DataFrame(),
                "hourly": pd.DataFrame(), "weekly": pd.DataFrame(),
                "heatmap": pd.DataFrame(), "ranking": pd.DataFrame(),
                "profile_hourly": pd.DataFrame(), "selected_zone_daily": pd.DataFrame(), "selected_zone": None,
                "unmapped_zone_ids": [], "source_rows": int(source_rows),
                "observed_dates": 0, "zone_count": len(zone_ids)}
    daily = daily.rename(columns={"pickup_count": "pickups"}).copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["day_of_week"] = daily["date"].dt.dayofweek
    observed_days = int(daily["date"].nunique())
    number_zones = max(1, len(zone_ids))
    hourly = hourly.rename(columns={"pickup_count": "pickups"}).sort_values("hour").reset_index(drop=True)
    weekly = daily.groupby("day_of_week", as_index=False).agg(
        average_pickups=("pickups", "mean"), observed_dates=("date", "nunique"))
    day_hour = day_hour.copy()
    if not day_hour.empty:
        day_hour["date"] = pd.to_datetime(day_hour["date"])
        day_hour["day_of_week"] = day_hour["date"].dt.dayofweek
        heatmap = day_hour.groupby(["day_of_week", "hour"], as_index=False).agg(
            average_pickups_per_date=("pickup_count", "mean"), observed_dates=("date", "nunique"))
    else:
        heatmap = pd.DataFrame(columns=["day_of_week", "hour", "average_pickups_per_date", "observed_dates"])

    dimension = zone_lookup.loc[:, ["LocationID", "Borough", "Zone"]].copy()
    dimension["LocationID"] = pd.to_numeric(dimension["LocationID"], errors="coerce")
    dimension = dimension.dropna(subset=["LocationID"])
    dimension["LocationID"] = dimension["LocationID"].astype("int64")
    known_ids = set(dimension["LocationID"])
    zone_totals = zone_totals.copy()
    zone_totals["pickup_zone_id"] = pd.to_numeric(zone_totals["pickup_zone_id"], errors="coerce")
    zone_totals = zone_totals.dropna(subset=["pickup_zone_id"])
    unmapped = sorted(set(zone_totals["pickup_zone_id"].astype(int)).difference(known_ids))
    zone_totals = zone_totals.loc[zone_totals["pickup_zone_id"].isin(known_ids)]
    ranking = zone_totals.merge(dimension, left_on="pickup_zone_id", right_on="LocationID",
                                how="left", validate="many_to_one")
    ranking = ranking.rename(columns={"pickup_zone_id": "zone_id", "Zone": "zone_name",
                                      "Borough": "borough", "pickup_count": "pickups"})
    ranking = ranking.drop(columns=["LocationID"])
    if ranking.empty:
        return {"empty": True, "total_pickups": 0, "daily": daily,
                "hourly": hourly, "weekly": weekly, "heatmap": heatmap,
                "ranking": ranking, "profile_hourly": pd.DataFrame(), "selected_zone_daily": pd.DataFrame(),
                "selected_zone": None, "unmapped_zone_ids": unmapped,
                "source_rows": int(source_rows), "observed_dates": observed_days,
                "zone_count": number_zones}
    ranking["rank"] = ranking["pickups"].rank(method="min", ascending=False).astype(int)
    ranking = ranking.sort_values(["pickups", "zone_id"], ascending=[False, True]).reset_index(drop=True)

    selected_profile = None
    profile = pd.DataFrame()
    profile_daily = pd.DataFrame()
    if selected_zone_id is not None and int(selected_zone_id) in set(ranking["zone_id"]):
        selected_profile = ranking.loc[ranking["zone_id"].eq(int(selected_zone_id))].iloc[0].to_dict()
        selected_profile_hourly = zone_hourly.loc[
            zone_hourly["pickup_zone_id"].eq(int(selected_zone_id))
        ]
        profile = pd.DataFrame({"hour": hourly["hour"].astype(int)})
        profile["zone_average_pickups"] = profile["hour"].map(
            selected_profile_hourly.set_index("hour")["pickup_count"] / max(1, observed_days)
        ).fillna(0.0)
        profile["area_average_per_zone"] = profile["hour"].map(
            hourly.set_index("hour")["pickups"] / (max(1, observed_days) * number_zones)
        ).fillna(0.0)
        zone_daily = tables.get("zone_daily", pd.DataFrame())
        if not zone_daily.empty:
            profile_daily = zone_daily.loc[zone_daily["pickup_zone_id"].eq(int(selected_zone_id)), ["date", "pickup_count"]].copy()
            profile_daily = profile_daily.rename(columns={"pickup_count": "pickups"})
            profile_daily["date"] = pd.to_datetime(profile_daily["date"])
    return {"empty": False, "total_pickups": int(daily["pickups"].sum()),
            "daily": daily, "hourly": hourly, "weekly": weekly,
            "heatmap": heatmap, "ranking": ranking, "profile_hourly": profile,
            "selected_zone_daily": profile_daily,
            "selected_zone": selected_profile, "unmapped_zone_ids": unmapped,
            "source_rows": int(source_rows), "observed_dates": observed_days,
            "zone_count": number_zones}


def filter_demand_rows(frame: pd.DataFrame, *, boroughs, zone_ids,
                       zone_lookup: pd.DataFrame) -> pd.DataFrame:
    """Apply geography filters using the TLC LocationID-to-zone lookup join."""
    if not set(GOLD_COLUMNS).issubset(frame.columns):
        raise ValueError(f"Demand data must contain columns: {', '.join(GOLD_COLUMNS)}")
    required = {"LocationID", "Borough", "Zone"}
    if not required.issubset(zone_lookup.columns):
        raise ValueError("Taxi zone lookup must include LocationID, Borough, and Zone columns.")
    dimension = zone_lookup.loc[:, ["LocationID", "Borough", "Zone"]].copy()
    dimension["LocationID"] = pd.to_numeric(dimension["LocationID"], errors="coerce")
    dimension = dimension.loc[dimension["LocationID"].notna()].copy()
    dimension["LocationID"] = dimension["LocationID"].astype("int64")
    allowed = set(dimension["LocationID"])
    if zone_ids is not None:
        selected = {int(zone) for zone in zone_ids}
        if selected.difference(allowed):
            raise ValueError("Selected taxi zone IDs are not present in the TLC reference lookup.")
        dimension = dimension.loc[dimension["LocationID"].isin(selected)]
    if boroughs is not None:
        borough_set = set(boroughs)
        dimension = dimension.loc[dimension["Borough"].isin(borough_set)]
    return frame.loc[frame["pickup_zone_id"].isin(dimension["LocationID"])].copy()


def demand_trend_series(daily: pd.DataFrame, start_date, end_date,
                       monthly_after_days: int = 62) -> tuple[pd.DataFrame, str]:
    """Return a daily or monthly trend with observed versus expected coverage."""
    required = {"date", "pickups"}
    if not required.issubset(daily.columns):
        raise ValueError("Daily trend data must contain date and pickups columns.")
    if daily.empty:
        return pd.DataFrame(columns=["period", "pickups", "observed_dates", "expected_dates"]), "daily"
    start, end = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
    frame = daily.loc[:, ["date", "pickups"]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if (end - start).days + 1 <= monthly_after_days:
        frame = frame.rename(columns={"date": "period"})
        frame["observed_dates"] = 1
        frame["expected_dates"] = 1
        return frame.sort_values("period").reset_index(drop=True), "daily"

    frame["period"] = frame["date"].dt.to_period("M").dt.start_time
    grouped = frame.groupby("period", as_index=False).agg(
        pickups=("pickups", "sum"), observed_dates=("date", "nunique"))
    expected_counts = []
    for period in grouped["period"]:
        period_start = max(start, period)
        period_end = min(end, period + pd.offsets.MonthEnd(1))
        expected_counts.append((period_end - period_start).days + 1)
    grouped["expected_dates"] = expected_counts
    return grouped.sort_values("period").reset_index(drop=True), "monthly"


def aggregate_demand_analytics(frame: pd.DataFrame, zone_lookup: pd.DataFrame,
                               selected_zone_id: int | None = None) -> dict:
    """Build real period totals and chart-ready hourly, weekly, trend, and zone data."""
    required = set(GOLD_COLUMNS)
    if not required.issubset(frame.columns):
        raise ValueError(f"Demand data must contain columns: {', '.join(GOLD_COLUMNS)}")
    if frame.empty:
        return {"empty": True, "total_pickups": 0, "daily": pd.DataFrame(),
                "hourly": pd.DataFrame(), "weekly": pd.DataFrame(),
                "heatmap": pd.DataFrame(), "ranking": pd.DataFrame(),
                "profile_hourly": pd.DataFrame(), "selected_zone": None,
                "unmapped_zone_ids": []}
    required_lookup = {"LocationID", "Borough", "Zone"}
    if not required_lookup.issubset(zone_lookup.columns):
        raise ValueError("Taxi zone lookup must include LocationID, Borough, and Zone columns.")

    demand = frame.loc[:, list(GOLD_COLUMNS)].copy()
    demand["pickup_hour"] = pd.to_datetime(demand["pickup_hour"], errors="coerce")
    demand["pickup_zone_id"] = pd.to_numeric(demand["pickup_zone_id"], errors="coerce")
    demand["pickup_count"] = pd.to_numeric(demand["pickup_count"], errors="coerce")
    demand = demand.dropna(subset=list(GOLD_COLUMNS))
    demand = demand.loc[demand["pickup_count"].ge(0)].copy()
    demand["pickup_zone_id"] = demand["pickup_zone_id"].astype("int64")
    demand["date"] = demand["pickup_hour"].dt.date
    demand["hour"] = demand["pickup_hour"].dt.hour.astype(int)
    demand["day_of_week"] = demand["pickup_hour"].dt.dayofweek.astype(int)

    dimension = zone_lookup.loc[:, ["LocationID", "Borough", "Zone"]].copy()
    dimension["LocationID"] = pd.to_numeric(dimension["LocationID"], errors="coerce")
    dimension = dimension.dropna(subset=["LocationID"])
    dimension["LocationID"] = dimension["LocationID"].astype("int64")
    known_ids = set(dimension["LocationID"])
    unmapped = sorted(set(demand["pickup_zone_id"]).difference(known_ids))
    demand = demand.loc[demand["pickup_zone_id"].isin(known_ids)].copy()
    if demand.empty:
        return {"empty": True, "total_pickups": 0, "daily": pd.DataFrame(),
                "hourly": pd.DataFrame(), "weekly": pd.DataFrame(),
                "heatmap": pd.DataFrame(), "ranking": pd.DataFrame(),
                "profile_hourly": pd.DataFrame(), "selected_zone": None,
                "unmapped_zone_ids": unmapped}

    observed_days = max(1, demand["date"].nunique())
    number_zones = max(1, demand["pickup_zone_id"].nunique())
    daily = demand.groupby("date", as_index=False)["pickup_count"].sum().rename(columns={"pickup_count": "pickups"})
    daily["date"] = pd.to_datetime(daily["date"])
    daily["day_of_week"] = daily["date"].dt.dayofweek
    hourly = demand.groupby("hour", as_index=False)["pickup_count"].sum().rename(columns={"pickup_count": "pickups"})
    weekday = daily.groupby("day_of_week", as_index=False).agg(
        average_pickups=("pickups", "mean"), observed_dates=("date", "nunique"))
    daily_hourly = demand.groupby(["date", "day_of_week", "hour"], as_index=False)["pickup_count"].sum()
    heatmap = daily_hourly.groupby(["day_of_week", "hour"], as_index=False).agg(
        average_pickups_per_date=("pickup_count", "mean"), observed_dates=("date", "nunique"))

    ranking = demand.groupby("pickup_zone_id", as_index=False)["pickup_count"].sum()
    ranking = ranking.merge(dimension, left_on="pickup_zone_id", right_on="LocationID", how="left", validate="many_to_one")
    ranking = ranking.rename(columns={"pickup_zone_id": "zone_id", "Zone": "zone_name", "Borough": "borough",
                                      "pickup_count": "pickups"})
    ranking = ranking.drop(columns=["LocationID"])
    ranking["rank"] = ranking["pickups"].rank(method="min", ascending=False).astype(int)
    ranking = ranking.sort_values(["pickups", "zone_id"], ascending=[False, True]).reset_index(drop=True)

    selected_profile = None
    profile_hourly = pd.DataFrame()
    if selected_zone_id is not None and int(selected_zone_id) in set(ranking["zone_id"]):
        selected_profile = ranking.loc[ranking["zone_id"].eq(int(selected_zone_id))].iloc[0].to_dict()
        zone_hourly = demand.loc[demand["pickup_zone_id"].eq(int(selected_zone_id))].groupby("hour")["pickup_count"].sum()
        area_hourly = demand.groupby("hour")["pickup_count"].sum() / (observed_days * number_zones)
        profile_hourly = pd.DataFrame({
            "hour": sorted(demand["hour"].unique()),
        })
        profile_hourly["zone_average_pickups"] = profile_hourly["hour"].map(zone_hourly / observed_days).fillna(0.0)
        profile_hourly["area_average_per_zone"] = profile_hourly["hour"].map(area_hourly).fillna(0.0)

    return {"empty": False, "total_pickups": int(demand["pickup_count"].sum()),
            "daily": daily, "hourly": hourly, "weekly": weekday,
            "heatmap": heatmap, "ranking": ranking, "profile_hourly": profile_hourly,
            "selected_zone": selected_profile, "unmapped_zone_ids": unmapped,
            "observed_dates": observed_days, "zone_count": number_zones}


def check_api_health(base_url: str = DEFAULT_API_URL, *, timeout: float = 2.0,
                     opener=urlopen) -> dict:
    """Query the real backend /health endpoint and return safe status details."""
    url = f"{normalize_api_base_url(base_url)}/health"
    try:
        request = Request(url, headers={"Accept": "application/json"})
        with opener(request, timeout=timeout) as response:
            status_code = response.status
            try:
                payload = json.loads(response.read().decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                payload = None
    except HTTPError as exc:
        # An HTTP response proves the backend is reachable even when health fails.
        return {"reachable": True, "status": "unhealthy", "service": None,
                "url": url, "detail": f"Health endpoint returned HTTP {exc.code}."}
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        # Keep implementation paths and traceback details out of the UI.
        return {"reachable": False, "status": "offline", "service": None,
                "url": url, "detail": type(exc).__name__}
    healthy = status_code == 200 and isinstance(payload, dict) and payload.get("status") == "ok"
    return {
        "reachable": True,
        "status": "online" if healthy else "unhealthy",
        "service": payload.get("service") if healthy else None,
        "url": url,
        "detail": None if healthy else f"Health endpoint returned HTTP {status_code} or an invalid response.",
    }


def feature_data_availability(feature_dir: Path = FEATURE_DIR) -> dict:
    """Summarize monthly partition names without reading or altering datasets."""
    periods: list[tuple[int, int]] = []
    for path in Path(feature_dir).glob("year=*/month=*/part-00000.parquet"):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        try:
            year_part = next(part for part in path.parts if part.startswith("year="))
            month_part = next(part for part in path.parts if part.startswith("month="))
            year, month = int(year_part[5:]), int(month_part[6:])
            if 1 <= month <= 12:
                periods.append((year, month))
        except (StopIteration, ValueError):
            continue
    periods = sorted(set(periods))
    if not periods:
        return {"available": False, "partition_count": 0, "first_month": None,
                "latest_month": None, "feature_dir": str(feature_dir)}
    return {"available": True, "partition_count": len(periods),
            "first_month": f"{periods[0][0]:04d}-{periods[0][1]:02d}",
            "latest_month": f"{periods[-1][0]:04d}-{periods[-1][1]:02d}",
            "feature_dir": str(feature_dir)}


def taxi_zone_summary(lookup_path: Path = ZONE_LOOKUP_PATH) -> dict:
    """Summarize actual TLC location reference rows for the geography index."""
    path = Path(lookup_path)
    if not path.is_file():
        return {"available": False, "zone_count": 0, "borough_counts": {}, "zones": []}
    frame = pd.read_csv(path)
    required = {"LocationID", "Borough", "Zone"}
    if not required.issubset(frame.columns):
        return {"available": False, "zone_count": 0, "borough_counts": {}, "zones": []}
    frame = frame.loc[:, ["LocationID", "Borough", "Zone"]].dropna(subset=["LocationID"])
    frame["LocationID"] = pd.to_numeric(frame["LocationID"], errors="coerce")
    frame = frame.loc[frame["LocationID"].notna() & frame["LocationID"].mod(1).eq(0)
                      & frame["LocationID"].gt(0)].copy()
    frame["LocationID"] = frame["LocationID"].astype(int)
    return {"available": True, "zone_count": int(frame["LocationID"].nunique()),
            "borough_counts": {str(key): int(value) for key, value in
                               frame.groupby("Borough", dropna=False)["LocationID"].nunique().items()},
            "zones": frame.sort_values("LocationID").to_dict("records")}


def registered_model_summary(*, tracking_uri: str | None = None) -> dict:
    """Read the local MLflow Registry metadata; never load model artifacts."""
    if tracking_uri is None:
        tracking_uri = os.environ.get(
            "MLFLOW_TRACKING_URI", f"sqlite:///{(BASE_DIR / 'output' / 'mlflow.db').as_posix()}"
        )
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        if not versions:
            return {"available": False, "name": REGISTERED_MODEL_NAME,
                    "version": None, "status": "not_registered", "run_id": None,
                    "source_training_run_id": None, "tracking_uri": tracking_uri}
        champion_version = resolve_champion_version(client, REGISTERED_MODEL_NAME)
        version = next(
            (item for item in versions if str(item.version) == str(champion_version)),
            max(versions, key=lambda item: int(item.version)),
        )
        tags = dict(version.tags or {})
        run = client.get_run(version.run_id)
        return {"available": True, "name": REGISTERED_MODEL_NAME,
                "version": str(version.version), "champion_version": str(champion_version),
                "version_count": len(versions),
                "status": version.status,
                "run_id": version.run_id,
                "source_training_run_id": tags.get("source_run_id") or tags.get("cabcast.source_run_id"),
                "model_source_uri": version.source,
                "run_artifact_uri": run.info.artifact_uri,
                "registered_model_uri": f"models:/{REGISTERED_MODEL_NAME}/{version.version}",
                "tracking_uri": tracking_uri,
                "is_configured_serving_version": str(version.version) == str(champion_version)}
    except Exception as exc:
        return {"available": False, "name": REGISTERED_MODEL_NAME,
                "version": None, "status": "unavailable", "run_id": None,
                "source_training_run_id": None, "tracking_uri": tracking_uri,
                "detail": type(exc).__name__}


def final_evaluation_summary(path: Path = FINAL_EVALUATION_PATH) -> dict:
    """Return only the archived untouched 2022 test metrics, when available."""
    path = Path(path)
    if not path.is_file():
        return {"available": False, "period": None, "rows": None, "metrics": None}
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        metrics = result["overall"]["lightgbm"]
        return {"available": True, "period": result.get("period"),
                "rows": int(result.get("rows_scored", metrics.get("n", 0))),
                "untouched_holdout": result.get("model_retrained_or_tuned_on_test") is False,
                "metrics": {key: float(metrics[key]) for key in ("mae", "rmse", "wape_percent")}}
    except (OSError, ValueError, KeyError, TypeError):
        return {"available": False, "period": None, "rows": None, "metrics": None}
