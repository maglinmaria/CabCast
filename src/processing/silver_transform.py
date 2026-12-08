"""Clean monthly TLC Yellow Taxi files into the Silver layer.

Rules: timestamps must parse; trips must last more than zero and no more than
24 hours; TLC LocationID values must be integers from 1 through 265; passenger
counts must be whole numbers from 1 through 6; distance, fare, and total must
be finite and nonnegative. Source files are read and written one month at a
time, and are never modified.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path("/opt/airflow/data")
BRONZE_DIR = BASE_DIR / "bronze"
SILVER_DIR = BASE_DIR / "silver"
MAX_TRIP_DURATION = pd.Timedelta(hours=24)
VALID_ZONE_MIN = 1
VALID_ZONE_MAX = 265
MIN_PASSENGERS = 1
MAX_PASSENGERS = 6

STANDARD_COLUMNS = [
    "pickup_datetime",
    "dropoff_datetime",
    "pickup_zone_id",
    "dropoff_zone_id",
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "total_amount",
]

# TLC's requested fields retained these names across 2019–2022. Aliases also
# handle canonical names and casing differences seen in normalized extracts.
COLUMN_ALIASES = {
    "pickup_datetime": ("tpep_pickup_datetime", "pickup_datetime"),
    "dropoff_datetime": ("tpep_dropoff_datetime", "dropoff_datetime"),
    "pickup_zone_id": ("PULocationID", "pu_location_id", "pickup_zone_id"),
    "dropoff_zone_id": ("DOLocationID", "do_location_id", "dropoff_zone_id"),
    "passenger_count": ("passenger_count",),
    "trip_distance": ("trip_distance",),
    "fare_amount": ("fare_amount",),
    "total_amount": ("total_amount",),
}


def _standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    by_lower_name = {str(name).lower(): name for name in frame.columns}
    selected = {}
    missing = []
    for standard_name, aliases in COLUMN_ALIASES.items():
        source_name = next(
            (by_lower_name.get(alias.lower()) for alias in aliases if alias.lower() in by_lower_name),
            None,
        )
        if source_name is None:
            missing.append(standard_name)
        else:
            selected[standard_name] = frame[source_name]
    if missing:
        raise ValueError(f"Input schema is missing required TLC columns: {', '.join(missing)}")
    return pd.DataFrame(selected, index=frame.index)


def clean_month(frame: pd.DataFrame):
    """Return a standardized clean frame and the rejected input row count."""
    clean = _standardize_columns(frame)
    input_rows = len(clean)

    clean["pickup_datetime"] = pd.to_datetime(clean["pickup_datetime"], errors="coerce")
    clean["dropoff_datetime"] = pd.to_datetime(clean["dropoff_datetime"], errors="coerce")
    numeric_columns = [
        "pickup_zone_id", "dropoff_zone_id", "passenger_count", "trip_distance",
        "fare_amount", "total_amount",
    ]
    for column in numeric_columns:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    duration = clean["dropoff_datetime"] - clean["pickup_datetime"]
    valid = clean["pickup_datetime"].notna() & clean["dropoff_datetime"].notna()
    valid &= duration.gt(pd.Timedelta(0)) & duration.le(MAX_TRIP_DURATION)

    for column in ("pickup_zone_id", "dropoff_zone_id"):
        values = clean[column]
        valid &= values.notna() & values.mod(1).eq(0)
        valid &= values.between(VALID_ZONE_MIN, VALID_ZONE_MAX)

    passengers = clean["passenger_count"]
    valid &= passengers.notna() & passengers.mod(1).eq(0)
    valid &= passengers.between(MIN_PASSENGERS, MAX_PASSENGERS)

    for column in ("trip_distance", "fare_amount", "total_amount"):
        values = clean[column]
        valid &= values.notna() & values.ge(0) & np.isfinite(values)

    clean = clean.loc[valid, STANDARD_COLUMNS].copy()
    clean["pickup_zone_id"] = clean["pickup_zone_id"].astype("int16")
    clean["dropoff_zone_id"] = clean["dropoff_zone_id"].astype("int16")
    clean["passenger_count"] = clean["passenger_count"].astype("int8")
    return clean, input_rows - len(clean)


def _is_valid_silver_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        existing = pd.read_parquet(path)
        if list(existing.columns) != STANDARD_COLUMNS:
            return False
        cleaned, rejected_rows = clean_month(existing)
        return rejected_rows == 0 and len(cleaned) == len(existing)
    except Exception:
        logging.warning("Existing Silver file is invalid and will be rebuilt: %s", path)
        return False


def transform_month(
    source: Path,
    destination: Path,
    *,
    quarantine_dir: Path | None = None,
    valid_zone_ids=None,
    expected_period: tuple[int, int] | None = None,
):
    """Transform one Bronze month, skipping a readable Silver output.

    When ``quarantine_dir`` is provided, invalid schemas/files and rejected or
    duplicate records are preserved with metadata under ``quarantine_dir``.
    """
    month = source.stem.removeprefix("yellow_tripdata_")
    if _is_valid_silver_file(destination):
        logging.info("Silver %s already exists and is valid; skipping", month)
        return {"month": month, "status": "skipped", "input_rows": None, "output_rows": None, "rejected_rows": None}

    logging.info("Reading Bronze month %s: %s", month, source)
    quarantine_audit = None
    if quarantine_dir is not None:
        from src.monitoring.quarantine import guard_data_file

        if expected_period is None and "-" in month:
            parts = month.split("-", maxsplit=1)
            if parts[0].isdigit() and parts[1].isdigit():
                expected_period = (int(parts[0]), int(parts[1]))
        cleaned, quarantine_audit = guard_data_file(
            source,
            dataset_layer="bronze_trip",
            quarantine_dir=quarantine_dir,
            valid_zone_ids=valid_zone_ids,
            expected_period=expected_period,
        )
        if quarantine_audit["validation_status"] == "QUARANTINED_FILE":
            raise ValueError(
                f"Bronze month {month} failed schema/file validation and was quarantined: "
                f"{quarantine_audit.get('quarantined_file_path')}"
            )
        input_rows = quarantine_audit["total_records"]
        rejected_rows = quarantine_audit["rejected_records"]
    else:
        source_frame = pd.read_parquet(source)
        cleaned, rejected_rows = clean_month(source_frame)
        input_rows = len(source_frame)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    try:
        cleaned.to_parquet(temporary_path, index=False)
        temporary_path.replace(destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    summary = {
        "month": month,
        "status": "processed",
        "input_rows": input_rows,
        "output_rows": len(cleaned),
        "rejected_rows": rejected_rows,
        "quarantine_run_id": quarantine_audit["run_id"] if quarantine_audit else None,
        "quarantine_status": quarantine_audit["validation_status"] if quarantine_audit else None,
    }
    logging.info(
        "Silver month %s complete: input_rows=%d output_rows=%d rejected_rows=%d",
        month, input_rows, len(cleaned), rejected_rows,
    )
    return summary


def run_silver_pipeline():
    """Process all expected 2019–2022 monthly Bronze files one at a time."""
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for year in range(2019, 2023):
        for month_number in range(1, 13):
            month = f"{year}-{month_number:02d}"
            source = BRONZE_DIR / f"yellow_tripdata_{month}.parquet"
            destination = SILVER_DIR / f"yellow_tripdata_{month}.parquet"
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"Bronze Parquet file is missing or empty for {month}: {source}")
            summaries.append(transform_month(source, destination))

    processed = [summary for summary in summaries if summary["status"] == "processed"]
    logging.info(
        "Silver pipeline complete: months=%d processed=%d skipped=%d input_rows=%d output_rows=%d rejected_rows=%d",
        len(summaries), len(processed), len(summaries) - len(processed),
        sum(item["input_rows"] for item in processed),
        sum(item["output_rows"] for item in processed),
        sum(item["rejected_rows"] for item in processed),
    )
    return summaries
