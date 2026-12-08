"""Manually triggered, validation-gated LightGBM candidate retraining.

The existing training routine remains the source of model features and fit
logic. Candidates train only on 2019-2020 and validate only on 2021. Registry
version 1 is compared on the same 2021 rows. No production alias is changed.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.models import train as training
from src.models.model_loader import load_registered_model
from src.monitoring.monitoring import _run_id

LOGGER = logging.getLogger(__name__)
BASE_DIR = training.BASE_DIR
EXPERIMENT_NAME = training.EXPERIMENT_NAME
INCUMBENT_VALIDATION_URI = "models:/CabCast_Demand_Forecaster/1"
TRAINING_PERIOD = "2019-01 through 2020-12; every third day"
VALIDATION_PERIOD = "2021-01 through 2021-12; all hourly-zone rows"
FINAL_HOLDOUT_PERIOD = "2022-01 through 2022-12 (never read by this workflow)"
MAX_ALLOWED_RELATIVE_REGRESSION = 0.01
MIN_REQUIRED_RELATIVE_IMPROVEMENT = 0.005
METRIC_NAMES = ("mae", "rmse", "wape_percent")


def compare_validation_metrics(candidate: dict, incumbent: dict) -> dict:
    """Apply the documented non-inferiority and minimum-improvement gate."""
    reasons: list[str] = []
    if candidate.get("n", 0) <= 0 or incumbent.get("n", 0) <= 0:
        return {"accepted": False, "reasons": ["Both models need nonempty validation metrics."]}
    if candidate["n"] != incumbent["n"]:
        return {"accepted": False, "reasons": [
            f"Validation row counts differ (candidate={candidate['n']}, incumbent={incumbent['n']})."
        ]}

    relative_changes: dict[str, float | None] = {}
    improvements: dict[str, float | None] = {}
    for metric in METRIC_NAMES:
        candidate_value = candidate.get(metric)
        incumbent_value = incumbent.get(metric)
        if (candidate_value is None or incumbent_value is None
                or not np.isfinite(candidate_value) or not np.isfinite(incumbent_value)
                or candidate_value < 0 or incumbent_value < 0):
            reasons.append(f"{metric} is missing or invalid for one of the models.")
            relative_changes[metric] = None
            improvements[metric] = None
            continue
        if incumbent_value == 0:
            relative_change = 0.0 if candidate_value == 0 else None
            improvement = 0.0
            if candidate_value > 0:
                reasons.append(f"{metric} is worse than a zero-error incumbent metric.")
        else:
            relative_change = (candidate_value - incumbent_value) / incumbent_value
            improvement = (incumbent_value - candidate_value) / incumbent_value
        relative_changes[metric] = float(relative_change) if relative_change is not None else None
        improvements[metric] = float(improvement)
        if relative_change is not None and relative_change > MAX_ALLOWED_RELATIVE_REGRESSION:
            reasons.append(
                f"{metric} regressed by {relative_change:.2%}, exceeding the 1.00% limit."
            )
    eligible = [value for value in improvements.values() if value is not None]
    if eligible and max(eligible) < MIN_REQUIRED_RELATIVE_IMPROVEMENT:
        reasons.append("No metric improved by at least 0.50% over the incumbent.")
    accepted = not reasons
    if accepted:
        reasons.append("All metrics are within the 1.00% regression limit and at least one improved by 0.50% or more.")
    return {
        "accepted": accepted,
        "reasons": reasons,
        "relative_change": relative_changes,
        "relative_improvement": improvements,
        "criteria": {
            "maximum_relative_regression_each_metric": MAX_ALLOWED_RELATIVE_REGRESSION,
            "minimum_relative_improvement_one_or_more_metrics": MIN_REQUIRED_RELATIVE_IMPROVEMENT,
            "metrics": list(METRIC_NAMES),
            "same_validation_row_count_required": True,
        },
    }


def _load_candidate_model(model_path: Path):
    import lightgbm as lgb
    return lgb.Booster(model_file=str(model_path))


def _register_candidate(model_path: Path, *, tracking_uri: str, training_run_id: str,
                        comparison_run_id: str) -> dict:
    """Create a new registry version after the caller has passed both gates."""
    import lightgbm as lgb
    import mlflow
    from mlflow import MlflowClient

    booster = lgb.Booster(model_file=str(model_path))
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    with mlflow.start_run(experiment_id=experiment.experiment_id,
                          run_name="approved_candidate_registration") as run:
        mlflow.set_tags({
            "cabcast.candidate_training_run_id": training_run_id,
            "cabcast.candidate_comparison_run_id": comparison_run_id,
            "cabcast.approval": "explicit_cli_or_function_approval",
            "cabcast.evaluation_period": "2021",
        })
        mlflow.log_params({"candidate_model_file": model_path.name,
                           "training_run_id": training_run_id,
                           "comparison_run_id": comparison_run_id,
                           "promotion": "not_performed"})
        info = mlflow.lightgbm.log_model(
            lgb_model=booster,
            name="cabcast_candidate",
            registered_model_name="CabCast_Demand_Forecaster",
            metadata={"candidate_training_run_id": training_run_id,
                      "candidate_comparison_run_id": comparison_run_id,
                      "evaluation_period": "2021"},
        )
        registration_run_id = run.info.run_id
    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions("name='CabCast_Demand_Forecaster'")
    matching = [version for version in versions if version.run_id == registration_run_id]
    if len(matching) != 1:
        raise RuntimeError(f"Expected one registered candidate version; found {len(matching)}")
    version = matching[0]
    return {"model_name": "CabCast_Demand_Forecaster", "version": str(version.version),
            "model_uri": f"models:/CabCast_Demand_Forecaster/{version.version}",
            "registration_run_id": registration_run_id, "model_source_uri": info.model_uri,
            "production_promotion": "not_performed"}


def run_controlled_retraining(
    *,
    approved: bool = False,
    tracking_uri: str | None = None,
    candidate_root: Path | None = None,
    report_dir: Path | None = None,
    train_fn: Callable | None = None,
    sample_builder: Callable | None = None,
    incumbent_loader: Callable | None = None,
    candidate_loader: Callable | None = None,
    register_fn: Callable | None = None,
    mlflow_module=None,
) -> dict:
    """Train, compare and report a candidate; optionally register with approval.

    ``approved`` must be explicitly true to register, and the candidate must
    first pass validation. The default run writes a separate candidate artifact
    and never mutates the registered model.
    """
    import mlflow as default_mlflow

    mlflow = mlflow_module or default_mlflow
    tracking_uri = tracking_uri or os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(BASE_DIR / 'output' / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    now = datetime.now(timezone.utc)
    run_key = now.strftime("%Y%m%dT%H%M%S%fZ")
    candidate_root = Path(candidate_root or BASE_DIR / "output" / "candidate_models") / run_key
    report_dir = Path(report_dir or BASE_DIR / "output" / "model_evaluation" / "retraining")
    candidate_model_dir = candidate_root / "model"
    candidate_eval_dir = candidate_root / "evaluation"
    report_path = report_dir / f"retraining_{run_key}.json"
    train_fn = train_fn or training.run_training
    sample_builder = sample_builder or training._construct_year_samples
    incumbent_loader = incumbent_loader or load_registered_model
    candidate_loader = candidate_loader or _load_candidate_model
    register_fn = register_fn or _register_candidate

    report = {
        "monitoring_timestamp": now.isoformat(), "monitoring_run_timestamp": now.isoformat(),
        "monitoring_run_id": _run_id(now), "monitoring_type": "controlled_retraining",
        "scope": "historical_candidate_validation", "real_time_monitoring": False,
        "training_period": TRAINING_PERIOD,
        "validation_period": VALIDATION_PERIOD, "final_holdout_period": FINAL_HOLDOUT_PERIOD,
        "final_holdout_accessed": False, "incumbent_model_uri": INCUMBENT_VALIDATION_URI,
        "candidate_training_run_id": None, "comparison_run_id": None,
        "candidate_metrics": None, "incumbent_metrics": None, "comparison": None,
        "decision": "FAILED", "decision_reasons": [], "approval": bool(approved),
        "registration": None, "report_path": str(report_path),
        "model_provenance": {"incumbent": {
            "name": "CabCast_Demand_Forecaster", "version": "1",
            "model_uri": INCUMBENT_VALIDATION_URI,
        }, "candidate": None},
    }
    original_feature_dir = training.FEATURE_DIR
    try:
        training_result = train_fn(
            feature_dir=original_feature_dir,
            model_dir=candidate_model_dir,
            evaluation_dir=candidate_eval_dir,
        )
        report["candidate_training_run_id"] = training_result["run_id"]
        candidate_path = Path(training_result["model_path"])
        validation = sample_builder(training.VALIDATION_YEAR, 1)
        validation = validation.loc[np.isfinite(pd.to_numeric(validation.target, errors="coerce"))].copy()
        if validation.empty:
            raise ValueError("The 2021 chronological validation set has no usable target rows.")

        incumbent = incumbent_loader()
        report["model_provenance"]["incumbent"].update({
            "run_id": getattr(incumbent, "run_id", None),
            "source_training_run_id": getattr(incumbent, "metadata", {}).get("source_run_id"),
        })
        candidate_model = candidate_loader(candidate_path)
        candidate_predictions = training.predict_nonnegative(candidate_model, validation)
        incumbent_predictions = training.predict_nonnegative(incumbent.booster, validation)
        candidate_metrics = training.evaluate_predictions(validation, candidate_predictions)["overall"]["lightgbm"]
        incumbent_metrics = training.evaluate_predictions(validation, incumbent_predictions)["overall"]["lightgbm"]
        comparison = compare_validation_metrics(candidate_metrics, incumbent_metrics)
        report.update({
            "candidate_model_path": str(candidate_path),
            "candidate_metrics": candidate_metrics,
            "incumbent_metrics": incumbent_metrics,
            "comparison": comparison,
            "decision": "ACCEPTED" if comparison["accepted"] else "REJECTED",
            "decision_reasons": comparison["reasons"].copy(),
            "validation_rows": int(len(validation)),
            "model_provenance": {**report["model_provenance"], "candidate": {
                "name": "CabCast_Demand_Forecaster_candidate",
                "training_run_id": training_result["run_id"],
                "artifact_path": str(candidate_path),
            }},
        })
        report["status"] = report["decision"]
        if not comparison["accepted"]:
            report["decision_reasons"].append("Candidate was not registered because it failed evaluation.")
        elif not approved:
            report["decision_reasons"].append("Candidate passed evaluation but explicit registration approval was not supplied.")

        report_dir.mkdir(parents=True, exist_ok=True)
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        with mlflow.start_run(experiment_id=experiment.experiment_id,
                              run_name="controlled_candidate_comparison") as comparison_run:
            report["comparison_run_id"] = comparison_run.info.run_id
            mlflow.set_tags({"cabcast.candidate_training_run_id": training_result["run_id"],
                             "cabcast.incumbent_model_uri": INCUMBENT_VALIDATION_URI,
                             "cabcast.evaluation_period": "2021",
                             "cabcast.decision": report["decision"]})
            mlflow.log_params({"training_period": "2019-2020", "validation_period": "2021",
                               "final_holdout_accessed": "false",
                               "approved_for_registration": str(bool(approved)).lower(),
                               "candidate_training_run_id": training_result["run_id"]})
            metric_entries = {}
            for role, metrics in (("candidate", candidate_metrics), ("incumbent", incumbent_metrics)):
                for metric in METRIC_NAMES:
                    metric_entries[f"validation_2021_{role}_{metric}"] = float(metrics[metric])
            mlflow.log_metrics(metric_entries)
            mlflow.log_artifact(str(candidate_path), artifact_path="candidate_model")
            report["comparison_run_id"] = comparison_run.info.run_id
        if comparison["accepted"] and approved:
            report["registration"] = register_fn(
                candidate_path, tracking_uri=tracking_uri,
                training_run_id=training_result["run_id"],
                comparison_run_id=report["comparison_run_id"],
            )
            report["model_provenance"]["candidate"].update(report["registration"])
            report["decision_reasons"].append(
                "Candidate passed evaluation and was registered after explicit approval; production promotion was not performed."
            )
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        # Log the complete decision report after registration details are known.
        with mlflow.start_run(experiment_id=experiment.experiment_id,
                              run_name="controlled_candidate_final_report") as final_run:
            report["final_report_run_id"] = final_run.info.run_id
            mlflow.set_tags({"cabcast.candidate_training_run_id": training_result["run_id"],
                             "cabcast.comparison_run_id": report["comparison_run_id"],
                             "cabcast.decision": report["decision"]})
            if report["registration"]:
                mlflow.set_tags({"cabcast.registered_model_version": report["registration"]["version"]})
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")
        return report
    finally:
        training.FEATURE_DIR = original_feature_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a CabCast candidate model.")
    parser.add_argument("--approve", action="store_true",
                        help="explicitly approve Registry version creation if the candidate passes evaluation")
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()
    result = run_controlled_retraining(approved=args.approve, tracking_uri=args.tracking_uri)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
