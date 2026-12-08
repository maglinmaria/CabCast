"""Data Quality Guard & Quarantine for CabCast ingestion and processing.

Detects invalid schemas, missing required columns, invalid records, duplicates,
and unexpected period/zone data. Quarantines rejected files or records alongside
original metadata, rejection reasons, timestamps, and source provenance.

Original source files are strictly read-only and are never modified or deleted.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.models.model_loader import ZONE_LOOKUP_PATH, load_valid_zone_ids
from src.models.train import BASE_DIR
from src.processing.feature_engineering import FEATURE_COLUMNS
from src.processing.silver_transform import (
    COLUMN_ALIASES,
    MAX_PASSENGERS,
    MAX_TRIP_DURATION,
    MIN_PASSENGERS,
    STANDARD_COLUMNS,
    VALID_ZONE_MAX,
    VALID_ZONE_MIN,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_QUARANTINE_DIR = BASE_DIR / "data" / "quarantine"
HISTORY_NULLABLE_COLUMNS = (
    "lag_1h", "lag_24h", "lag_168h", "rolling_24h_mean", "rolling_168h_mean",
)


def _utc_now(stamp: datetime | pd.Timestamp | None = None) -> datetime:
    if stamp is None:
        return datetime.now(timezone.utc)
    ts = pd.Timestamp(stamp)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC").to_pydatetime()
    return ts.tz_convert("UTC").to_pydatetime()


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_trip_columns(columns: Iterable[Any]) -> tuple[dict[str, str], list[str], list[str]]:
    by_lower = {str(col).lower(): str(col) for col in columns}
    mapping: dict[str, str] = {}
    missing: list[str] = []
    used_sources: set[str] = set()
    for standard_name, aliases in COLUMN_ALIASES.items():
        source_name = next(
            (by_lower.get(alias.lower()) for alias in aliases if alias.lower() in by_lower),
            None,
        )
        if source_name is None:
            missing.append(standard_name)
        else:
            mapping[standard_name] = source_name
            used_sources.add(source_name)
    unexpected = [str(col) for col in columns if str(col) not in used_sources]
    return mapping, missing, unexpected


def _reason_series(index: pd.Index, reason_masks: dict[str, pd.Series | np.ndarray]) -> pd.Series:
    reasons_per_row: list[list[str]] = [[] for _ in range(len(index))]
    for reason, mask in reason_masks.items():
        arr = np.asarray(mask, dtype=bool)
        if not arr.any():
            continue
        for pos in np.flatnonzero(arr):
            reasons_per_row[int(pos)].append(reason)
    return pd.Series(
        ["|".join(sorted(items)) for items in reasons_per_row],
        index=index,
        dtype="string",
    )


def _json_safe_records(frame: pd.DataFrame, limit: int = 25) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    sample = frame.head(limit).copy()
    records: list[dict[str, Any]] = []
    for row in sample.to_dict(orient="records"):
        clean_row: dict[str, Any] = {}
        for key, value in row.items():
            if value is None or (isinstance(value, float) and not np.isfinite(value)) or pd.isna(value):
                clean_row[str(key)] = None
            elif isinstance(value, (pd.Timestamp, datetime)):
                clean_row[str(key)] = value.isoformat()
            elif isinstance(value, (np.integer,)):
                clean_row[str(key)] = int(value)
            elif isinstance(value, (np.floating,)):
                clean_row[str(key)] = float(value)
            elif isinstance(value, (np.bool_, bool)):
                clean_row[str(key)] = bool(value)
            else:
                clean_row[str(key)] = str(value) if not isinstance(value, (int, float, str)) else value
        records.append(clean_row)
    return records


def _quarantine_dir_paths(quarantine_dir: Path | None) -> tuple[Path, Path, Path, Path]:
    root = Path(quarantine_dir) if quarantine_dir is not None else DEFAULT_QUARANTINE_DIR
    return root, root / "files", root / "records", root / "history"


def _write_audit(audit: dict[str, Any], history_dir: Path) -> Path:
    history_dir.mkdir(parents=True, exist_ok=True)
    path = history_dir / f"guard_{audit['run_id']}.json"
    audit["audit_path"] = str(path)
    path.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    return path


def _persist_rejected_records(
    rejected_df: pd.DataFrame,
    *,
    records_dir: Path,
    run_id: str,
    max_quarantine_rows: int | None,
) -> tuple[str | None, int]:
    if rejected_df.empty:
        return None, 0
    records_dir.mkdir(parents=True, exist_ok=True)
    to_save = rejected_df if max_quarantine_rows is None else rejected_df.head(int(max_quarantine_rows))
    out_path = records_dir / f"quarantine_{run_id}.parquet"
    tmp_path = out_path.with_suffix(".parquet.part")
    try:
        # Coerce object columns to string when mixed types appear in corrupted inputs.
        safe_df = to_save.copy()
        for col in safe_df.columns:
            if safe_df[col].dtype == object:
                safe_df[col] = safe_df[col].astype("string")
        safe_df.to_parquet(tmp_path, index=False)
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return str(out_path), int(len(to_save))


def validate_and_quarantine_trip_frame(
    frame: pd.DataFrame,
    *,
    source_name: str = "in_memory_trip_batch",
    source_path: str | None = None,
    source_sha256: str | None = None,
    source_size_bytes: int | None = None,
    quarantine_dir: Path | None = None,
    valid_zone_ids: Iterable[int] | None = None,
    expected_period: tuple[int, int] | None = None,
    deduplicate: bool = True,
    max_quarantine_rows: int | None = 50_000,
    run_timestamp: datetime | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate TLC trip rows, quarantine invalid/duplicate records, preserve source."""
    now = _utc_now(run_timestamp)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ")
    _, _, records_dir, history_dir = _quarantine_dir_paths(quarantine_dir)

    mapping, missing_cols, unexpected_cols = _resolve_trip_columns(frame.columns)
    if missing_cols:
        rejected = frame.copy()
        rejected["quarantine_run_id"] = run_id
        rejected["source_file"] = source_name
        rejected["source_row_index"] = np.arange(len(rejected), dtype="int64")
        rejected["quarantined_at"] = now.isoformat()
        rejected["rejection_reasons"] = "missing_required_columns"
        rec_path, persisted_n = _persist_rejected_records(
            rejected, records_dir=records_dir, run_id=run_id, max_quarantine_rows=max_quarantine_rows
        )
        audit = {
            "run_id": run_id,
            "validated_at": now.isoformat(),
            "dataset_layer": "bronze_trip",
            "source_path": source_path or source_name,
            "source_filename": Path(source_name).name,
            "source_sha256": source_sha256,
            "source_size_bytes": source_size_bytes,
            "source_preserved": True,
            "validation_status": "QUARANTINED_FILE",
            "schema_valid": False,
            "missing_columns": missing_cols,
            "unexpected_columns": unexpected_cols,
            "total_records": int(len(frame)),
            "accepted_records": 0,
            "rejected_records": int(len(frame)),
            "rejection_rate": 1.0 if len(frame) else 0.0,
            "rejection_reason_counts": {"missing_required_columns": int(max(1, len(frame)))},
            "quarantined_file_path": None,
            "quarantined_records_path": rec_path,
            "quarantined_record_count_persisted": persisted_n,
            "sample_rejected_records": _json_safe_records(rejected),
        }
        _write_audit(audit, history_dir)
        return pd.DataFrame(columns=STANDARD_COLUMNS), audit

    work = pd.DataFrame({std: frame[src] for std, src in mapping.items()}, index=frame.index)
    pickup_dt = pd.to_datetime(work["pickup_datetime"], errors="coerce")
    dropoff_dt = pd.to_datetime(work["dropoff_datetime"], errors="coerce")
    work["pickup_datetime"] = pickup_dt
    work["dropoff_datetime"] = dropoff_dt

    num_cols = ("pickup_zone_id", "dropoff_zone_id", "passenger_count", "trip_distance", "fare_amount", "total_amount")
    for col in num_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    duration = dropoff_dt - pickup_dt
    invalid_ts = pickup_dt.isna() | dropoff_dt.isna()
    invalid_duration = (~invalid_ts) & (duration.le(pd.Timedelta(0)) | duration.gt(MAX_TRIP_DURATION))

    unexpected_period = pd.Series(False, index=work.index)
    if expected_period is not None:
        exp_year, exp_month = int(expected_period[0]), int(expected_period[1])
        start = pd.Timestamp(year=exp_year, month=exp_month, day=1)
        end = start + pd.offsets.MonthBegin(1)
        unexpected_period = pickup_dt.notna() & (pickup_dt.lt(start) | pickup_dt.ge(end))

    allowed_zones = frozenset(int(z) for z in valid_zone_ids) if valid_zone_ids is not None else None
    invalid_zone = pd.Series(False, index=work.index)
    for zcol in ("pickup_zone_id", "dropoff_zone_id"):
        vals = work[zcol]
        bad_z = vals.isna() | vals.mod(1).ne(0) | (~vals.between(VALID_ZONE_MIN, VALID_ZONE_MAX))
        if allowed_zones is not None:
            int_vals = vals.where(~bad_z).astype("Int64")
            bad_z = bad_z | (~int_vals.isin(allowed_zones)).fillna(True)
        invalid_zone = invalid_zone | bad_z

    pax = work["passenger_count"]
    invalid_pax = pax.isna() | pax.mod(1).ne(0) | (~pax.between(MIN_PASSENGERS, MAX_PASSENGERS))

    dist = work["trip_distance"]
    invalid_dist = dist.isna() | (~np.isfinite(dist)) | dist.lt(0)
    fare = work["fare_amount"]
    invalid_fare = fare.isna() | (~np.isfinite(fare)) | fare.lt(0)
    total = work["total_amount"]
    invalid_total = total.isna() | (~np.isfinite(total)) | total.lt(0)

    duplicate_mask = pd.Series(False, index=work.index)
    if deduplicate:
        duplicate_mask = work.duplicated(subset=STANDARD_COLUMNS, keep="first")

    reason_masks = {
        "invalid_timestamp": invalid_ts,
        "invalid_trip_duration": invalid_duration,
        "unexpected_period_timestamp": unexpected_period,
        "invalid_zone_id": invalid_zone,
        "invalid_passenger_count": invalid_pax,
        "invalid_trip_distance": invalid_dist,
        "invalid_fare_amount": invalid_fare,
        "invalid_total_amount": invalid_total,
        "duplicate_record": duplicate_mask,
    }
    reasons = _reason_series(work.index, reason_masks)
    rejected_mask = reasons.ne("")
    accepted_mask = ~rejected_mask

    accepted = work.loc[accepted_mask, STANDARD_COLUMNS].copy()
    if not accepted.empty:
        accepted["pickup_zone_id"] = accepted["pickup_zone_id"].astype("int16")
        accepted["dropoff_zone_id"] = accepted["dropoff_zone_id"].astype("int16")
        accepted["passenger_count"] = accepted["passenger_count"].astype("int8")

    reason_counts = {name: int(np.asarray(mask, dtype=bool).sum()) for name, mask in reason_masks.items() if np.asarray(mask, dtype=bool).any()}
    rejected_df = frame.loc[rejected_mask].copy()
    if not rejected_df.empty:
        rejected_df["quarantine_run_id"] = run_id
        rejected_df["source_file"] = source_name
        rejected_df["source_row_index"] = np.flatnonzero(rejected_mask.to_numpy()).astype("int64")
        rejected_df["quarantined_at"] = now.isoformat()
        rejected_df["rejection_reasons"] = reasons.loc[rejected_mask].values

    rec_path, persisted_n = _persist_rejected_records(
        rejected_df, records_dir=records_dir, run_id=run_id, max_quarantine_rows=max_quarantine_rows
    )
    status = "QUARANTINED_RECORDS" if len(rejected_df) > 0 else "PASS"
    audit = {
        "run_id": run_id,
        "validated_at": now.isoformat(),
        "dataset_layer": "bronze_trip",
        "source_path": source_path or source_name,
        "source_filename": Path(source_name).name,
        "source_sha256": source_sha256,
        "source_size_bytes": source_size_bytes,
        "source_preserved": True,
        "validation_status": status,
        "schema_valid": True,
        "missing_columns": [],
        "unexpected_columns": unexpected_cols,
        "total_records": int(len(frame)),
        "accepted_records": int(len(accepted)),
        "rejected_records": int(len(rejected_df)),
        "rejection_rate": float(len(rejected_df) / len(frame)) if len(frame) else 0.0,
        "rejection_reason_counts": reason_counts,
        "quarantined_file_path": None,
        "quarantined_records_path": rec_path,
        "quarantined_record_count_persisted": persisted_n,
        "sample_rejected_records": _json_safe_records(rejected_df),
    }
    _write_audit(audit, history_dir)
    return accepted.reset_index(drop=True), audit


def validate_and_quarantine_feature_frame(
    frame: pd.DataFrame,
    *,
    source_name: str = "in_memory_feature_batch",
    source_path: str | None = None,
    source_sha256: str | None = None,
    source_size_bytes: int | None = None,
    quarantine_dir: Path | None = None,
    valid_zone_ids: Iterable[int] | None = None,
    expected_period: tuple[int, int] | None = None,
    max_quarantine_rows: int | None = 50_000,
    run_timestamp: datetime | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate engineered feature rows and quarantine invalid/duplicate records."""
    now = _utc_now(run_timestamp)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ")
    _, _, records_dir, history_dir = _quarantine_dir_paths(quarantine_dir)

    missing_cols = sorted(set(FEATURE_COLUMNS).difference(frame.columns))
    unexpected_cols = [str(c) for c in frame.columns if c not in FEATURE_COLUMNS]
    if missing_cols:
        rejected = frame.copy()
        rejected["quarantine_run_id"] = run_id
        rejected["source_file"] = source_name
        rejected["source_row_index"] = np.arange(len(rejected), dtype="int64")
        rejected["quarantined_at"] = now.isoformat()
        rejected["rejection_reasons"] = "missing_required_columns"
        rec_path, persisted_n = _persist_rejected_records(
            rejected, records_dir=records_dir, run_id=run_id, max_quarantine_rows=max_quarantine_rows
        )
        audit = {
            "run_id": run_id,
            "validated_at": now.isoformat(),
            "dataset_layer": "feature_partition",
            "source_path": source_path or source_name,
            "source_filename": Path(source_name).name,
            "source_sha256": source_sha256,
            "source_size_bytes": source_size_bytes,
            "source_preserved": True,
            "validation_status": "QUARANTINED_FILE",
            "schema_valid": False,
            "missing_columns": missing_cols,
            "unexpected_columns": unexpected_cols,
            "total_records": int(len(frame)),
            "accepted_records": 0,
            "rejected_records": int(len(frame)),
            "rejection_rate": 1.0 if len(frame) else 0.0,
            "rejection_reason_counts": {"missing_required_columns": int(max(1, len(frame)))},
            "quarantined_file_path": None,
            "quarantined_records_path": rec_path,
            "quarantined_record_count_persisted": persisted_n,
            "sample_rejected_records": _json_safe_records(rejected),
        }
        _write_audit(audit, history_dir)
        return pd.DataFrame(columns=FEATURE_COLUMNS), audit

    ts = pd.to_datetime(frame["pickup_hour"], errors="coerce")
    invalid_ts = ts.isna() | (getattr(ts.dt, "tz", None) is not None)
    off_hour = (~invalid_ts) & ts.ne(ts.dt.floor("h"))
    unexpected_period = pd.Series(False, index=frame.index)
    if expected_period is not None:
        start = pd.Timestamp(year=int(expected_period[0]), month=int(expected_period[1]), day=1)
        end = start + pd.offsets.MonthBegin(1)
        unexpected_period = (~invalid_ts) & (ts.lt(start) | ts.ge(end))

    zones = pd.to_numeric(frame["pickup_zone_id"], errors="coerce")
    bad_zone = zones.isna() | zones.mod(1).ne(0)
    if valid_zone_ids is not None:
        allowed = frozenset(int(z) for z in valid_zone_ids)
        bad_zone = bad_zone | (~zones.where(~bad_zone).astype("Int64").isin(allowed)).fillna(True)

    counts = pd.to_numeric(frame["pickup_count"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    bad_count = (~np.isfinite(counts)) | (counts < 0)

    bad_history = np.zeros(len(frame), dtype=bool)
    for hcol in HISTORY_NULLABLE_COLUMNS:
        vals = pd.to_numeric(frame[hcol], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        bad_history |= np.isinf(vals) | (np.isfinite(vals) & (vals < 0))

    key_df = pd.DataFrame({"pickup_hour": ts, "pickup_zone_id": zones})
    dup_key = (~invalid_ts) & (~bad_zone) & key_df.duplicated(["pickup_hour", "pickup_zone_id"], keep="first")

    reason_masks = {
        "invalid_timestamp": invalid_ts,
        "off_hour_timestamp": off_hour,
        "unexpected_period_timestamp": unexpected_period,
        "invalid_zone_id": bad_zone,
        "invalid_pickup_count": bad_count,
        "invalid_history_feature": bad_history,
        "duplicate_zone_hour_key": dup_key,
    }
    reasons = _reason_series(frame.index, reason_masks)
    rejected_mask = reasons.ne("")
    accepted_mask = ~rejected_mask
    accepted = frame.loc[accepted_mask, FEATURE_COLUMNS].copy()
    reason_counts = {name: int(np.asarray(mask, dtype=bool).sum()) for name, mask in reason_masks.items() if np.asarray(mask, dtype=bool).any()}

    rejected_df = frame.loc[rejected_mask].copy()
    if not rejected_df.empty:
        rejected_df["quarantine_run_id"] = run_id
        rejected_df["source_file"] = source_name
        rejected_df["source_row_index"] = np.flatnonzero(rejected_mask.to_numpy()).astype("int64")
        rejected_df["quarantined_at"] = now.isoformat()
        rejected_df["rejection_reasons"] = reasons.loc[rejected_mask].values

    rec_path, persisted_n = _persist_rejected_records(
        rejected_df, records_dir=records_dir, run_id=run_id, max_quarantine_rows=max_quarantine_rows
    )
    status = "QUARANTINED_RECORDS" if len(rejected_df) > 0 else "PASS"
    audit = {
        "run_id": run_id,
        "validated_at": now.isoformat(),
        "dataset_layer": "feature_partition",
        "source_path": source_path or source_name,
        "source_filename": Path(source_name).name,
        "source_sha256": source_sha256,
        "source_size_bytes": source_size_bytes,
        "source_preserved": True,
        "validation_status": status,
        "schema_valid": True,
        "missing_columns": [],
        "unexpected_columns": unexpected_cols,
        "total_records": int(len(frame)),
        "accepted_records": int(len(accepted)),
        "rejected_records": int(len(rejected_df)),
        "rejection_rate": float(len(rejected_df) / len(frame)) if len(frame) else 0.0,
        "rejection_reason_counts": reason_counts,
        "quarantined_file_path": None,
        "quarantined_records_path": rec_path,
        "quarantined_record_count_persisted": persisted_n,
        "sample_rejected_records": _json_safe_records(rejected_df),
    }
    _write_audit(audit, history_dir)
    return accepted.reset_index(drop=True), audit


def _quarantine_file_copy(source: Path, files_dir: Path, run_id: str) -> str:
    files_dir.mkdir(parents=True, exist_ok=True)
    dest = files_dir / f"{run_id}__{source.name}"
    shutil.copy2(source, dest)
    return str(dest)


def guard_data_file(
    source_path: Path,
    *,
    dataset_layer: str = "auto",
    quarantine_dir: Path | None = None,
    valid_zone_ids: Iterable[int] | None = None,
    expected_period: tuple[int, int] | None = None,
    deduplicate: bool = True,
    max_quarantine_rows: int | None = 50_000,
    run_timestamp: datetime | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect a Parquet or CSV file, quarantine bad files/rows, never alter source."""
    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(f"Source file does not exist: {source}")

    now = _utc_now(run_timestamp)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ")
    _, files_dir, _, history_dir = _quarantine_dir_paths(quarantine_dir)
    sha = _sha256_file(source)
    size = int(source.stat().st_size)

    def _file_reject(reason: str, layer_label: str, error_detail: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
        copied_path = _quarantine_file_copy(source, files_dir, run_id)
        audit = {
            "run_id": run_id,
            "validated_at": now.isoformat(),
            "dataset_layer": layer_label,
            "source_path": str(source),
            "source_filename": source.name,
            "source_sha256": sha,
            "source_size_bytes": size,
            "source_preserved": True,
            "validation_status": "QUARANTINED_FILE",
            "schema_valid": False,
            "missing_columns": [],
            "unexpected_columns": [],
            "total_records": 0,
            "accepted_records": 0,
            "rejected_records": 0,
            "rejection_rate": 1.0,
            "rejection_reason_counts": {reason: 1},
            "error_detail": error_detail,
            "quarantined_file_path": copied_path,
            "quarantined_records_path": None,
            "quarantined_record_count_persisted": 0,
            "sample_rejected_records": [],
        }
        _write_audit(audit, history_dir)
        return pd.DataFrame(), audit

    if size == 0:
        return _file_reject("empty_file", dataset_layer, "File size is 0 bytes.")

    suffix = source.suffix.lower()
    if suffix == ".parquet":
        with source.open("rb") as handle:
            magic = handle.read(4)
        if magic != b"PAR1":
            return _file_reject("invalid_parquet_header", dataset_layer, "File does not begin with PAR1 magic bytes.")
        try:
            frame = pd.read_parquet(source)
        except Exception as exc:
            return _file_reject("corrupt_parquet_file", dataset_layer, f"Unreadable Parquet file: {type(exc).__name__}")
    elif suffix == ".csv":
        try:
            frame = pd.read_csv(source)
        except Exception as exc:
            return _file_reject("corrupt_csv_file", dataset_layer, f"Unreadable CSV file: {type(exc).__name__}")
    else:
        return _file_reject("unsupported_file_format", dataset_layer, f"Unsupported extension: {suffix}")

    if valid_zone_ids is None and ZONE_LOOKUP_PATH.is_file():
        try:
            valid_zone_ids = load_valid_zone_ids(ZONE_LOOKUP_PATH)
        except Exception:
            valid_zone_ids = None

    resolved_layer = dataset_layer
    if resolved_layer == "auto":
        lower_cols = {str(c).lower() for c in frame.columns}
        if {"pickup_hour", "pickup_zone_id", "pickup_count"}.issubset(lower_cols):
            resolved_layer = "feature_partition"
        else:
            resolved_layer = "bronze_trip"

    if resolved_layer == "feature_partition":
        accepted, audit = validate_and_quarantine_feature_frame(
            frame,
            source_name=source.name,
            source_path=str(source),
            source_sha256=sha,
            source_size_bytes=size,
            quarantine_dir=quarantine_dir,
            valid_zone_ids=valid_zone_ids,
            expected_period=expected_period,
            max_quarantine_rows=max_quarantine_rows,
            run_timestamp=now,
        )
    elif resolved_layer == "bronze_trip":
        accepted, audit = validate_and_quarantine_trip_frame(
            frame,
            source_name=source.name,
            source_path=str(source),
            source_sha256=sha,
            source_size_bytes=size,
            quarantine_dir=quarantine_dir,
            valid_zone_ids=valid_zone_ids,
            expected_period=expected_period,
            deduplicate=deduplicate,
            max_quarantine_rows=max_quarantine_rows,
            run_timestamp=now,
        )
    else:
        raise ValueError(f"Unsupported dataset_layer: {dataset_layer}")

    if not audit["schema_valid"]:
        copied = _quarantine_file_copy(source, files_dir, audit["run_id"])
        audit["quarantined_file_path"] = copied
        _write_audit(audit, history_dir)

    return accepted, audit


def load_quarantine_history(quarantine_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load persisted Data Quality Guard audit records, newest first."""
    _, _, _, history_dir = _quarantine_dir_paths(quarantine_dir)
    if not history_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(history_dir.glob("guard_*.json"), reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and "run_id" in payload:
            entries.append(payload)
    entries.sort(key=lambda item: str(item.get("validated_at", "")), reverse=True)
    return entries


def load_quarantined_records(records_path: str | Path, *, limit: int = 200) -> pd.DataFrame:
    """Read preserved rejected rows from a quarantine Parquet file for inspection."""
    path = Path(records_path)
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if limit is not None and len(frame) > int(limit):
        return frame.head(int(limit)).copy()
    return frame
