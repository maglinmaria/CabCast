"""Aggregate monthly Silver trips into hourly pickup demand by taxi zone."""

import logging
from pathlib import Path

import pandas as pd

BASE_DIR = Path("/opt/airflow/data")
SILVER_DIR = BASE_DIR / "silver"
GOLD_DIR = BASE_DIR / "gold"
ZONE_LOOKUP_FILE = BASE_DIR / "bronze" / "reference" / "taxi_zone_lookup.csv"

GOLD_COLUMNS = ["pickup_hour", "pickup_zone_id", "pickup_count"]
SILVER_COLUMNS = {"pickup_datetime", "pickup_zone_id"}


def load_valid_zone_ids(path: Path = ZONE_LOOKUP_FILE):
    """Read and validate the distinct taxi zone IDs in the TLC lookup."""
    lookup = pd.read_csv(path)
    if "LocationID" not in lookup.columns:
        raise ValueError(f"Taxi zone lookup is missing LocationID: {path}")
    zone_ids = pd.to_numeric(lookup["LocationID"], errors="coerce")
    zone_ids = zone_ids[zone_ids.notna() & zone_ids.mod(1).eq(0) & zone_ids.gt(0)]
    valid_ids = sorted(zone_ids.astype("int64").unique().tolist())
    if not valid_ids:
        raise ValueError(f"Taxi zone lookup contains no valid LocationID values: {path}")
    logging.info("Loaded %d valid taxi zone IDs from %s", len(valid_ids), path)
    return valid_ids


def aggregate_month(frame: pd.DataFrame, year: int, month: int, zone_ids):
    """Return a complete hourly × zone grid for one calendar month."""
    missing = SILVER_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Silver input is missing required columns: {', '.join(sorted(missing))}")
    zone_ids = sorted({int(zone_id) for zone_id in zone_ids})
    if not zone_ids:
        raise ValueError("At least one valid taxi zone ID is required")

    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    hours = pd.date_range(start=start, end=end, freq="h", inclusive="left")

    pickups = frame[["pickup_datetime", "pickup_zone_id"]].copy()
    pickups["pickup_hour"] = pd.to_datetime(pickups["pickup_datetime"], errors="coerce").dt.floor("h")
    pickups["pickup_zone_id"] = pd.to_numeric(pickups["pickup_zone_id"], errors="coerce")
    in_month = pickups["pickup_hour"].ge(start) & pickups["pickup_hour"].lt(end)
    known_zone = pickups["pickup_zone_id"].isin(zone_ids)
    counts = (
        pickups.loc[in_month & known_zone]
        .groupby(["pickup_hour", "pickup_zone_id"], as_index=False)
        .size()
        .rename(columns={"size": "pickup_count"})
    )

    complete_grid = pd.MultiIndex.from_product(
        [hours, zone_ids], names=["pickup_hour", "pickup_zone_id"]
    ).to_frame(index=False)
    result = complete_grid.merge(counts, how="left", on=["pickup_hour", "pickup_zone_id"])
    result["pickup_zone_id"] = result["pickup_zone_id"].astype("int16")
    result["pickup_count"] = result["pickup_count"].fillna(0).astype("int64")
    return result[GOLD_COLUMNS]


def _monthly_output_path(year: int, month: int):
    return GOLD_DIR / f"year={year}" / f"month={month:02d}" / "part-00000.parquet"


def _is_valid_gold_file(path: Path, year: int, month: int, zone_ids):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        existing = pd.read_parquet(path)
        if list(existing.columns) != GOLD_COLUMNS:
            return False
        start = pd.Timestamp(year=year, month=month, day=1)
        hours = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="h", inclusive="left")
        expected_rows = len(hours) * len(zone_ids)
        if len(existing) != expected_rows:
            return False
        if existing.duplicated(["pickup_hour", "pickup_zone_id"]).any():
            return False
        if not pd.to_datetime(existing["pickup_hour"], errors="coerce").isin(hours).all():
            return False
        if not existing["pickup_zone_id"].isin(zone_ids).all():
            return False
        counts = pd.to_numeric(existing["pickup_count"], errors="coerce")
        return counts.notna().all() and counts.ge(0).all() and counts.mod(1).eq(0).all()
    except Exception:
        logging.warning("Existing Gold output is invalid and will be rebuilt: %s", path)
        return False


def aggregate_month_file(source: Path, year: int, month: int, zone_ids):
    """Aggregate one Silver Parquet file and atomically save its partition."""
    destination = _monthly_output_path(year, month)
    month_label = f"{year}-{month:02d}"
    if _is_valid_gold_file(destination, year, month, zone_ids):
        logging.info("Gold month %s already exists and is valid; skipping", month_label)
        return {"month": month_label, "status": "skipped", "pickup_rows": None, "output_rows": None}

    logging.info("Reading Silver month %s: %s", month_label, source)
    silver = pd.read_parquet(source)
    result = aggregate_month(silver, year, month, zone_ids)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    try:
        result.to_parquet(temporary_path, index=False)
        temporary_path.replace(destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    pickup_rows = int(result["pickup_count"].sum())
    logging.info(
        "Gold month %s complete: pickup_rows=%d hourly_zone_rows=%d",
        month_label, pickup_rows, len(result),
    )
    return {
        "month": month_label,
        "status": "processed",
        "pickup_rows": pickup_rows,
        "output_rows": len(result),
    }


def run_gold_pipeline():
    """Aggregate the 48 expected Silver files one month at a time."""
    zone_ids = load_valid_zone_ids()
    summaries = []
    for year in range(2019, 2023):
        for month in range(1, 13):
            month_label = f"{year}-{month:02d}"
            source = SILVER_DIR / f"yellow_tripdata_{month_label}.parquet"
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"Silver Parquet file is missing or empty for {month_label}: {source}")
            summaries.append(aggregate_month_file(source, year, month, zone_ids))

    processed = [item for item in summaries if item["status"] == "processed"]
    logging.info(
        "Gold pipeline complete: months=%d processed=%d skipped=%d pickups=%d output_rows=%d",
        len(summaries), len(processed), len(summaries) - len(processed),
        sum(item["pickup_rows"] for item in processed),
        sum(item["output_rows"] for item in processed),
    )
    return summaries
