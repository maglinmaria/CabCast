"""Register the already evaluated CabCast LightGBM model in MLflow.

This module never fits or writes the source Booster. It packages that Booster
in a new MLflow run, records the final evaluation as provenance, and verifies
loading from the created Registry version.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(os.environ.get("CABCAST_BASE_DIR", Path(__file__).resolve().parents[2]))
EXPERIMENT_NAME = "CabCast_Demand_Forecasting"
REGISTERED_MODEL_NAME = "CabCast_Demand_Forecaster"
SOURCE_RUN_ID = "93ab2e0a522949c892af67ebf8315098"
MODEL_PATH = BASE_DIR / "output" / "models" / "lightgbm_demand_model.txt"
EVALUATION_JSON = BASE_DIR / "output" / "model_evaluation" / "lightgbm_final_test_2022.json"
EVALUATION_REPORT = BASE_DIR / "output" / "model_evaluation" / "lightgbm_final_test_report_2022.md"
FEATURE_COLUMNS = [
    "pickup_zone_id", "horizon", "target_day_of_week", "target_month",
    "target_is_weekend", "target_is_holiday", "target_lag_168h",
    "origin_pickup_count", "origin_lag_1h", "origin_lag_24h",
    "origin_lag_168h", "origin_rolling_24h_mean", "origin_rolling_168h_mean",
]
FINAL_EXPECTED = {"mae": 3.2388, "rmse": 11.4531, "wape_percent": 20.18, "rows": 2_321_400}


def build_contract(runtime: dict[str, str]) -> dict[str, Any]:
    """Describe known model inputs while calling out unestablished serving rules."""
    return {
        "model": "CabCast shared direct 24-hour LightGBM forecaster",
        "target": "pickup_count",
        "forecast_timing": "Issued after the prior day's 23:00 bucket closes; horizons 1..24 target the next day's 00:00..23:00 buckets.",
        "input_feature_order": FEATURE_COLUMNS,
        "feature_source": "src/models/train.py:MODEL_FEATURES",
        "prediction_postprocessing": "Clip raw model predictions at zero (max(0, prediction)).",
        "signature": None,
        "signature_status": "Not logged: exact serving dtypes, null handling, pickup zone encoding, and request-level input envelope are not established.",
        "runtime_dependencies": runtime,
    }


def build_provenance_metadata(model_sha256: str, report_name: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return persistent run tags and registered-model metadata."""
    tags = {
        "cabcast.source_run_id": SOURCE_RUN_ID,
        "cabcast.final_evaluation": report_name,
        "cabcast.registered_model_name": REGISTERED_MODEL_NAME,
        "cabcast.model_artifact_sha256": model_sha256,
    }
    model_metadata = {
        "source_run_id": SOURCE_RUN_ID,
        "evaluation_report": report_name,
        "feature_contract": "contract/feature_input_contract.json",
    }
    return tags, model_metadata


def _runtime_versions() -> dict[str, str]:
    import lightgbm
    import mlflow
    import numpy
    import pandas

    return {
        "mlflow": mlflow.__version__,
        "lightgbm": lightgbm.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
    }


def _validate_evaluation(evaluation: dict[str, Any]) -> dict[str, float]:
    if evaluation.get("rows_scored") != FINAL_EXPECTED["rows"]:
        raise ValueError(f"Unexpected final-evaluation row count: {evaluation.get('rows_scored')}")
    if evaluation.get("model_retrained_or_tuned_on_test") is not False:
        raise ValueError("Final evaluation must be explicitly marked as untouched by retraining/tuning")
    recorded = evaluation.get("overall", {}).get("lightgbm", {})
    values = {
        "final_2022_mae": float(recorded.get("mae")),
        "final_2022_rmse": float(recorded.get("rmse")),
        "final_2022_wape_percent": float(recorded.get("wape_percent")),
        "final_2022_rows": float(recorded.get("n")),
    }
    if int(values["final_2022_rows"]) != FINAL_EXPECTED["rows"]:
        raise ValueError("Final evaluation metric row count does not match the expected complete 2022 grid")
    for metric, key in (("final_2022_mae", "mae"), ("final_2022_rmse", "rmse"), ("final_2022_wape_percent", "wape_percent")):
        if round(values[metric], 4 if key != "wape_percent" else 2) != FINAL_EXPECTED[key]:
            raise ValueError(f"Final evaluation {key} does not match the verified expected value")
    return values


def load_and_verify_model(model_uri: str, sample: dict[str, list[float]]) -> dict[str, Any]:
    """Load one Registry URI and require finite, nonnegative predictions."""
    import numpy as np
    import pandas as pd
    import mlflow.lightgbm

    frame = pd.DataFrame(sample, columns=FEATURE_COLUMNS)
    if list(frame.columns) != FEATURE_COLUMNS:
        raise ValueError("Input feature order differs from the documented model contract")
    loaded = mlflow.lightgbm.load_model(model_uri)
    actual_features = list(loaded.feature_name())
    if actual_features != FEATURE_COLUMNS:
        raise ValueError(f"Registered model feature order {actual_features!r} differs from the contract")
    prediction = np.asarray(loaded.predict(frame), dtype=float)
    if prediction.shape != (len(frame),) or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError(f"Registered model returned invalid predictions: {prediction!r}")
    return {"model_uri": model_uri, "sample_rows": len(frame), "predictions": prediction.tolist(), "all_nonnegative_finite": True}


def register_existing_final_model(
    model_path: Path = MODEL_PATH,
    evaluation_json: Path = EVALUATION_JSON,
    evaluation_report: Path = EVALUATION_REPORT,
) -> dict[str, Any]:
    """Log, register, and load the existing final model without retraining."""
    import lightgbm as lgb
    import mlflow
    from mlflow import MlflowClient
    from mlflow.lightgbm import log_model

    model_path, evaluation_json, evaluation_report = map(Path, (model_path, evaluation_json, evaluation_report))
    for path in (model_path, evaluation_json, evaluation_report):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required registration input is missing or empty: {path}")

    tracking_uri = f"sqlite:///{(BASE_DIR / 'output' / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    source_run = client.get_run(SOURCE_RUN_ID)
    experiment = client.get_experiment(source_run.info.experiment_id)
    if experiment.name != EXPERIMENT_NAME:
        raise ValueError(f"Source run belongs to unexpected experiment {experiment.name!r}")

    evaluation = json.loads(evaluation_json.read_text(encoding="utf-8"))
    metrics = _validate_evaluation(evaluation)
    runtime = _runtime_versions()
    contract = build_contract(runtime)
    booster = lgb.Booster(model_file=str(model_path))
    if list(booster.feature_name()) != FEATURE_COLUMNS:
        raise ValueError("Saved model feature order differs from the contract in this project")

    # LightGBM's Booster is logged directly. No signature is fabricated because
    # the full serving input semantics (types/nulls/encoding/envelope) are unknown.
    pip_requirements = [f"mlflow=={runtime['mlflow']}", f"lightgbm=={runtime['lightgbm']}",
                        f"numpy=={runtime['numpy']}", f"pandas=={runtime['pandas']}"]
    model_sha256 = __import__("hashlib").sha256(model_path.read_bytes()).hexdigest()
    run_tags, model_metadata = build_provenance_metadata(model_sha256, evaluation_report.name)
    with mlflow.start_run(experiment_id=source_run.info.experiment_id,
                          run_name="register_final_2022_lightgbm") as run:
        mlflow.set_tags(run_tags)
        mlflow.log_params({"source_run_id": SOURCE_RUN_ID, "training_run_reused": "false",
                           "model_file": model_path.name, "feature_count": len(FEATURE_COLUMNS),
                           "final_test_period": "2022"})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(evaluation_json), artifact_path="provenance")
        mlflow.log_artifact(str(evaluation_report), artifact_path="provenance")
        mlflow.log_dict(contract, "contract/feature_input_contract.json")
        mlflow.log_dict({"pip_requirements": pip_requirements, "runtime_versions": runtime},
                        "runtime/runtime_dependencies.json")
        model_info = log_model(
            lgb_model=booster,
            name="lightgbm_demand_model",
            registered_model_name=REGISTERED_MODEL_NAME,
            pip_requirements=pip_requirements,
            metadata=model_metadata,
            tags={"source_run_id": SOURCE_RUN_ID, "evaluation_period": "2022"},
        )
        registration_run_id = run.info.run_id

    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    created = [version for version in versions if version.run_id == registration_run_id]
    if len(created) != 1:
        raise RuntimeError(f"Expected one registered version from run {registration_run_id}, found {len(created)}")
    version = created[0]
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{version.version}"
    sample = {
        "pickup_zone_id": [132.0, 161.0], "horizon": [1.0, 24.0],
        "target_day_of_week": [2.0, 5.0], "target_month": [6.0, 11.0],
        "target_is_weekend": [0.0, 1.0], "target_is_holiday": [0.0, 0.0],
        "target_lag_168h": [4.0, 3.0], "origin_pickup_count": [4.0, 3.0],
        "origin_lag_1h": [4.0, 2.0], "origin_lag_24h": [3.0, 4.0],
        "origin_lag_168h": [4.0, 3.0], "origin_rolling_24h_mean": [3.5, 3.1],
        "origin_rolling_168h_mean": [3.2, 3.4],
    }
    verification = load_and_verify_model(model_uri, sample)
    client.set_model_version_tag(REGISTERED_MODEL_NAME, version.version, "cabcast.verification", "models_uri_load_and_nonnegative_prediction_passed")
    return {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "version": version.version,
        "source_run_id": SOURCE_RUN_ID,
        "registration_run_id": registration_run_id,
        "registered_model_uri": model_uri,
        "model_source_uri": model_info.model_uri,
        "metrics": metrics,
        "verification": verification,
    }


if __name__ == "__main__":
    print(json.dumps(register_existing_final_model(), indent=2))
