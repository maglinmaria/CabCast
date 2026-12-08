"""Load and serve the registered CabCast demand forecaster reproducibly.

Inputs to ``predict_pickups`` must already be engineered for the next-day,
24-horizon forecast. The temporal feature construction itself remains in
``src.models.train``; this module validates that contract before prediction.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

from src.models.train import MODEL_FEATURES

BASE_DIR = Path(os.environ.get("CABCAST_BASE_DIR", Path(__file__).resolve().parents[2]))
REGISTERED_MODEL_NAME = "CabCast_Demand_Forecaster"
REGISTERED_MODEL_VERSION = "1"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"
REGISTRY_URI = f"models:/{REGISTERED_MODEL_NAME}/{REGISTERED_MODEL_VERSION}"
ZONE_LOOKUP_PATH = BASE_DIR / "data" / "bronze" / "reference" / "taxi_zone_lookup.csv"
LOGGER = logging.getLogger(__name__)

# These types and missing-value rules follow the engineered features consumed
# by training: zone/horizon/calendar integer columns, bool calendar flags,
# numeric count/lag/rolling predictors. History-dependent values can be null at
# the beginning of available history and LightGBM treats NaN as missing.
INTEGER_FEATURES = ("pickup_zone_id", "horizon", "target_day_of_week", "target_month")
BOOLEAN_FEATURES = ("target_is_weekend", "target_is_holiday")
HISTORY_FEATURES = (
    "target_lag_168h", "origin_pickup_count", "origin_lag_1h",
    "origin_lag_24h", "origin_lag_168h", "origin_rolling_24h_mean",
    "origin_rolling_168h_mean",
)
CONTRACT_NOTES = (
    "Inputs must be pre-engineered as in src.models.train.build_direct_horizon_samples. "
    "The model artifact has no MLflow signature. The input envelope and consumer-specific "
    "serialization format are not established; this loader accepts a pandas DataFrame. "
    "No target timestamp is included, so target month/weekday and holiday flags cannot be "
    "independently checked against a date; upstream code must use the existing feature pipeline."
)


@dataclass(frozen=True)
class RegisteredDemandModel:
    booster: Any
    name: str
    version: str
    run_id: str
    uri: str
    metadata: dict[str, str]
    valid_zone_ids: frozenset[int]


def load_valid_zone_ids(path: Path = ZONE_LOOKUP_PATH) -> frozenset[int]:
    """Read the same positive integer LocationIDs used to build the Gold grid."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Taxi zone lookup required by the training pipeline is unavailable: {path}"
        )
    lookup = pd.read_csv(path)
    if "LocationID" not in lookup.columns:
        raise ValueError(f"Taxi zone lookup is missing LocationID: {path}")
    zone_ids = pd.to_numeric(lookup["LocationID"], errors="coerce")
    zone_ids = zone_ids[zone_ids.notna() & zone_ids.mod(1).eq(0) & zone_ids.gt(0)]
    valid = frozenset(zone_ids.astype("int64").unique().tolist())
    if not valid:
        raise ValueError(f"Taxi zone lookup contains no valid LocationID values: {path}")
    return valid


def validate_feature_data(
    frame: pd.DataFrame,
    valid_zone_ids: Iterable[int],
) -> pd.DataFrame:
    """Validate names/order, pipeline dtypes, value ranges, and null policy.

    The function returns the original frame (without silently sorting columns
    or coercing values) so caller mistakes remain visible.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame")
    missing = [name for name in MODEL_FEATURES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required model features: {', '.join(missing)}")
    extra = [name for name in frame.columns if name not in MODEL_FEATURES]
    if extra:
        raise ValueError(f"Unexpected model features: {', '.join(map(str, extra))}")
    if list(frame.columns) != MODEL_FEATURES:
        raise ValueError("Feature columns are out of order; expected: " + ", ".join(MODEL_FEATURES))
    if frame.empty:
        raise ValueError("At least one feature row is required")

    for column in INTEGER_FEATURES:
        if not is_integer_dtype(frame[column].dtype) or is_bool_dtype(frame[column].dtype):
            raise TypeError(f"{column} must have an integer dtype, as produced by the training pipeline")
        if frame[column].isna().any():
            raise ValueError(f"{column} cannot contain null values")

    for column in BOOLEAN_FEATURES:
        if not is_bool_dtype(frame[column].dtype):
            raise TypeError(f"{column} must have boolean dtype, as produced by feature engineering")
        if frame[column].isna().any():
            raise ValueError(f"{column} cannot contain null values")

    zone_values = frame["pickup_zone_id"].astype("int64")
    allowed = frozenset(int(value) for value in valid_zone_ids)
    unknown_zones = sorted(set(zone_values.unique()).difference(allowed))
    if unknown_zones:
        raise ValueError(f"Unknown pickup_zone_id value(s) outside the TLC zone lookup: {unknown_zones}")

    for column, low, high in (("horizon", 1, 24), ("target_day_of_week", 0, 6), ("target_month", 1, 12)):
        invalid = ~frame[column].between(low, high)
        if invalid.any():
            raise ValueError(f"{column} values must be in {low}..{high}")
    expected_weekend = frame["target_day_of_week"].isin([5, 6]).to_numpy()
    if not np.array_equal(frame["target_is_weekend"].to_numpy(dtype=bool), expected_weekend):
        raise ValueError("target_is_weekend must match target_day_of_week (Saturday/Sunday)")

    for column in HISTORY_FEATURES:
        if not is_numeric_dtype(frame[column].dtype) or is_bool_dtype(frame[column].dtype):
            raise TypeError(f"{column} must have a numeric dtype")
        values = frame[column].to_numpy(dtype="float64", na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"{column} cannot contain positive or negative infinity")
        finite = values[np.isfinite(values)]
        if (finite < 0).any():
            raise ValueError(f"{column} must be nonnegative when present")
    return frame


def resolve_champion_version(
    client: Any,
    model_name: str = REGISTERED_MODEL_NAME,
    *,
    default_version: str = REGISTERED_MODEL_VERSION,
) -> str:
    """Resolve the active Champion version from MLflow alias, falling back safely."""
    if hasattr(client, "get_model_version_by_alias"):
        try:
            aliased = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
            if getattr(aliased, "version", None) is not None:
                return str(aliased.version)
        except Exception:
            pass
    return str(default_version)


def _extract_relocated_mlruns_dir(uri_or_path: Any, base_dir: Path) -> Path | None:
    """Map an MLflow artifact URI from another host onto ``<base_dir>/mlruns``."""
    if not isinstance(uri_or_path, str) or not uri_or_path.strip():
        return None
    normalized = uri_or_path.strip().replace("\\", "/")
    marker = "/mlruns/"
    idx = normalized.find(marker)
    if idx == -1:
        return None
    relative = normalized[idx + len(marker) :].lstrip("/")
    if not relative:
        return None
    rel_path = Path(relative)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        return None
    candidate = base_dir / "mlruns" / rel_path
    if (candidate / "MLmodel").is_file() or (candidate / "model.lgb").is_file():
        return candidate
    return None


def _resolve_relocated_model_dir(
    client: Any,
    registered: Any,
    *,
    base_dir: Path = BASE_DIR,
) -> Path | None:
    """Resolve a relocated local MLflow model artifact directory when absolute DB paths differ."""
    candidates: list[Any] = [
        getattr(registered, "storage_location", None),
        getattr(registered, "source", None),
    ]
    source = getattr(registered, "source", None)
    if isinstance(source, str) and source.startswith("models:/") and hasattr(client, "get_logged_model"):
        model_id = source.removeprefix("models:/").split("/", 1)[0]
        if model_id:
            try:
                logged = client.get_logged_model(model_id)
                candidates.append(getattr(logged, "artifact_location", None))
            except Exception:
                pass
    for item in candidates:
        resolved = _extract_relocated_mlruns_dir(item, base_dir)
        if resolved is not None:
            return resolved
    return None


def load_registered_model(
    *,
    tracking_uri: str | None = None,
    zone_lookup_path: Path = ZONE_LOOKUP_PATH,
    version: str | None = None,
) -> RegisteredDemandModel:
    """Load the active Champion (or explicit version) through its ``models:/`` URI."""
    import mlflow
    from mlflow import MlflowClient
    import mlflow.lightgbm

    if tracking_uri is None:
        tracking_uri = os.environ.get(
            "MLFLOW_TRACKING_URI",
            f"sqlite:///{(BASE_DIR / 'output' / 'mlflow.db').as_posix()}",
        )
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    target_version = (
        str(version)
        if version is not None
        else resolve_champion_version(client, REGISTERED_MODEL_NAME)
    )
    registered = client.get_model_version(REGISTERED_MODEL_NAME, target_version)
    if registered.status != "READY":
        raise RuntimeError(
            f"Registered model {REGISTERED_MODEL_NAME} version {target_version} "
            f"is not READY (status={registered.status})"
        )
    uri = f"models:/{REGISTERED_MODEL_NAME}/{target_version}"
    try:
        booster = mlflow.lightgbm.load_model(uri)
    except Exception:
        relocated_dir = _resolve_relocated_model_dir(client, registered, base_dir=BASE_DIR)
        if relocated_dir is None:
            raise
        LOGGER.info("Resolved relocated MLflow model artifact directory: %s", relocated_dir)
        booster = mlflow.lightgbm.load_model(str(relocated_dir))
    actual_features = list(booster.feature_name())
    if actual_features != MODEL_FEATURES:
        raise ValueError(
            f"Registry model feature order {actual_features!r} does not match training features {MODEL_FEATURES!r}"
        )
    metadata = dict(registered.tags or {})
    metadata["model_uri"] = uri
    metadata["contract_notes"] = CONTRACT_NOTES
    valid_zones = load_valid_zone_ids(zone_lookup_path)
    LOGGER.info(
        "Loaded registered CabCast model",
        extra={"model_name": REGISTERED_MODEL_NAME, "model_version": str(registered.version),
               "model_run_id": registered.run_id, "model_uri": uri,
               "model_source_run_id": metadata.get("source_run_id"),
               "model_evaluation_period": metadata.get("evaluation_period")},
    )
    return RegisteredDemandModel(
        booster=booster,
        name=REGISTERED_MODEL_NAME,
        version=str(registered.version),
        run_id=registered.run_id,
        uri=uri,
        metadata=metadata,
        valid_zone_ids=valid_zones,
    )


def predict_pickups(
    model: RegisteredDemandModel,
    features: pd.DataFrame,
) -> np.ndarray:
    """Validate model features and return finite, nonnegative pickup estimates."""
    validated = validate_feature_data(features, model.valid_zone_ids)
    raw = np.asarray(model.booster.predict(validated), dtype="float64")
    if raw.shape != (len(validated),):
        raise ValueError(f"Model returned {raw.shape!r}; expected one prediction per input row")
    predictions = np.maximum(raw, 0.0)
    if not np.isfinite(predictions).all():
        raise ValueError("Model returned non-finite pickup predictions")
    LOGGER.info(
        "Predicted CabCast pickup demand",
        extra={"model_name": model.name, "model_version": model.version,
               "model_run_id": model.run_id, "model_uri": model.uri,
               "model_source_run_id": model.metadata.get("source_run_id"),
               "model_evaluation_period": model.metadata.get("evaluation_period"),
               "prediction_rows": len(validated),
               "prediction_min": float(predictions.min()),
               "prediction_max": float(predictions.max())},
    )
    return predictions
