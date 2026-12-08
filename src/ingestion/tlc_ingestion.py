
from pathlib import Path
from urllib.request import urlretrieve
import csv
import logging

BASE_DIR = Path("/opt/airflow/data")

BRONZE_DIR = BASE_DIR / "bronze"
LOOKUP_DIR = BRONZE_DIR / "reference"

TAXI_URL_TEMPLATE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_{year}-{month:02d}.parquet"
)

ZONE_URL = (
    "https://d37ci6vzurychx.cloudfront.net/misc/"
    "taxi_zone_lookup.csv"
)


def download_file(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        logging.info("Already downloaded: %s", destination.name)
        return

    logging.info("Downloading: %s", destination.name)

    temporary_file = destination.with_suffix(
        destination.suffix + ".part"
    )

    try:
        urlretrieve(url, temporary_file)

        if temporary_file.stat().st_size == 0:
            raise ValueError("Downloaded file is empty")

        temporary_file.replace(destination)

        logging.info("Download completed: %s", destination)

    finally:
        if temporary_file.exists():
            temporary_file.unlink()


def validate_parquet_file(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError("Parquet file is missing or empty")

    with open(path, "rb") as file:
        if file.read(4) != b"PAR1":
            raise ValueError("Invalid Parquet file")

    logging.info("Parquet validation passed")


def validate_and_guard_parquet(
    path: Path,
    *,
    quarantine_dir: Path | None = None,
    expected_period: tuple[int, int] | None = None,
):
    """Run Data Quality Guard & Quarantine on a Bronze Parquet file without altering source."""
    from src.monitoring.quarantine import guard_data_file

    _, audit = guard_data_file(
        Path(path),
        dataset_layer="bronze_trip",
        quarantine_dir=quarantine_dir,
        expected_period=expected_period,
    )
    if audit["validation_status"] == "QUARANTINED_FILE":
        raise ValueError(
            f"Ingested Parquet file failed validation and was quarantined: {audit.get('quarantined_file_path')}"
        )
    return audit


def validate_zone_lookup(path: Path):
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required = {"LocationID", "Borough", "Zone"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Taxi zone lookup has an invalid schema")

        if not next(reader, None):
            raise ValueError("Taxi zone lookup is empty")

    logging.info("Taxi zone lookup validation passed")


def ingest_month(year: int, month: int, zone_file: Path):
    filename = f"yellow_tripdata_{year}-{month:02d}.parquet"
    taxi_file = BRONZE_DIR / filename
    taxi_url = TAXI_URL_TEMPLATE.format(year=year, month=month)

    logging.info("Starting TLC ingestion for %04d-%02d", year, month)
    download_file(taxi_url, taxi_file)
    validate_parquet_file(taxi_file)
    logging.info("Completed TLC ingestion for %04d-%02d (%d bytes)", year, month, taxi_file.stat().st_size)
    return {
        "taxi_file": str(taxi_file),
        "taxi_size_bytes": taxi_file.stat().st_size,
    }


def ingest_yellow_taxi_2019_2022():
    zone_file = LOOKUP_DIR / "taxi_zone_lookup.csv"

    logging.info("Preparing TLC Yellow Taxi ingestion for January 2019 through December 2022")
    download_file(ZONE_URL, zone_file)
    validate_zone_lookup(zone_file)

    months = []
    for year in range(2019, 2023):
        for month in range(1, 13):
            months.append(ingest_month(year, month, zone_file))

    logging.info("TLC ingestion complete: validated %d monthly files", len(months))
    return {
        "zone_file": str(zone_file),
        "zone_size_bytes": zone_file.stat().st_size,
        "months_ingested": len(months),
        "monthly_files": months,
    }


# Retain the original callable for compatibility with existing references.
def ingest_january_2019():
    zone_file = LOOKUP_DIR / "taxi_zone_lookup.csv"
    download_file(ZONE_URL, zone_file)
    validate_zone_lookup(zone_file)
    result = ingest_month(2019, 1, zone_file)
    return {
        **result,
        "zone_file": str(zone_file),
        "zone_size_bytes": zone_file.stat().st_size,
    }
