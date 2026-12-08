"""Champion-Challenger model evaluation, governance, and explicit promotion.

Extends CabCast's MLflow registry and controlled retraining safeguards:
- Evaluates Champion and Challenger on the exact same 2021 validation dataset.
- Reports MAE, RMSE, WAPE, per-metric improve/regress status, and gate checks.
- Never automatically replaces the registered production Champion model.
- Requires explicit human approval, reviewer identity, and rationale to promote.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.models import train as training
from src.models.model_loader import (
    CHAMPION_ALIAS,
    CHALLENGER_ALIAS,
    REGISTERED_MODEL_NAME,
    REGISTERED_MODEL_VERSION,
    load_registered_model,
    resolve_champion_version,
)
from src.monitoring.retraining import (
    METRIC_NAMES,
    compare_validation_metrics,
)

LOGGER = logging.getLogger(__name__)
BASE_DIR = training.BASE_DIR
RETRAINING_REPORT_DIR = BASE_DIR / "output" / "model_evaluation" / "retraining"
GOVERNANCE_DIR = BASE_DIR / "output" / "model_evaluation" / "governance"
PROMOTION_LOG_NAME = "promotion_decisions.jsonl"


class ApprovalRequiredError(ValueError):
    """Raised when promotion is attempted without explicit human approval or passing gates."""


def _tracking_uri(value: str | None = None) -> str:
    if value:
        return value
    return os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{(BASE_DIR / 'output' / 'mlflow.db').as_posix()}",
    )


def _append_governance_record(record: dict[str, Any], governance_dir: Path | None = None) -> Path:
    target_dir = Path(governance_dir) if governance_dir else GOVERNANCE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / PROMOTION_LOG_NAME
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
    return log_path


def load_governance_history(governance_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return recorded evaluation and promotion/rejection audit entries, newest first."""
    target_dir = Path(governance_dir) if governance_dir else GOVERNANCE_DIR
    log_path = target_dir / PROMOTION_LOG_NAME
    if not log_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            entries.append(json.loads(text))
        except json.JSONDecodeError:
            continue
    return list(reversed(entries))


def list_comparison_reports(report_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load saved Champion-Challenger comparison reports, newest first."""
    target_dir = Path(report_dir) if report_dir else RETRAINING_REPORT_DIR
    if not target_dir.is_dir():
        return []
    reports: list[dict[str, Any]] = []
    for path in sorted(target_dir.glob("*.json"), reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or "candidate_metrics" not in payload:
            continue
        payload.setdefault("report_path", str(path))
        reports.append(payload)
    reports.sort(key=lambda item: str(item.get("monitoring_timestamp", "")), reverse=True)
    return reports


def summarize_metric_comparison(
    candidate_metrics: dict[str, Any],
    champion_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build structured MAE, RMSE, and WAPE improve/regress comparison rows."""
    labels = {"mae": "MAE", "rmse": "RMSE", "wape_percent": "WAPE (%)"}
    rows: list[dict[str, Any]] = []
    for key in METRIC_NAMES:
        cand = candidate_metrics.get(key)
        champ = champion_metrics.get(key)
        if cand is None or champ is None or not np.isfinite(cand) or not np.isfinite(champ):
            rows.append({
                "metric": labels[key],
                "metric_key": key,
                "champion": champ,
                "challenger": cand,
                "absolute_delta": None,
                "relative_change_pct": None,
                "status": "UNAVAILABLE",
            })
            continue
        cand_f, champ_f = float(cand), float(champ)
        delta = cand_f - champ_f
        rel = (delta / champ_f * 100.0) if champ_f > 0 else 0.0
        if abs(delta) < 1e-12:
            status = "UNCHANGED"
        elif delta < 0:
            status = "IMPROVED"
        else:
            status = "REGRESSED"
        rows.append({
            "metric": labels[key],
            "metric_key": key,
            "champion": champ_f,
            "challenger": cand_f,
            "absolute_delta": delta,
            "relative_change_pct": rel,
            "status": status,
        })
    return rows


def ensure_champion_alias(tracking_uri: str | None = None) -> str:
    """Set the 'champion' alias on version 1 if no champion alias exists yet."""
    from mlflow import MlflowClient

    uri = _tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=uri)
    if hasattr(client, "get_model_version_by_alias"):
        try:
            existing = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
            if getattr(existing, "version", None) is not None:
                return str(existing.version)
        except Exception:
            pass
    if hasattr(client, "set_registered_model_alias"):
        try:
            client.set_registered_model_alias(
                REGISTERED_MODEL_NAME, CHAMPION_ALIAS, REGISTERED_MODEL_VERSION
            )
            return REGISTERED_MODEL_VERSION
        except Exception:
            pass
    return REGISTERED_MODEL_VERSION


def get_champion_challenger_overview(
    *,
    tracking_uri: str | None = None,
    report_dir: Path | None = None,
    governance_dir: Path | None = None,
) -> dict[str, Any]:
    """Read MLflow Registry versions, active Champion, comparison reports, and decisions."""
    from mlflow import MlflowClient

    uri = _tracking_uri(tracking_uri)
    versions_data: list[dict[str, Any]] = []
    champion_version = REGISTERED_MODEL_VERSION
    registry_error = None
    try:
        client = MlflowClient(tracking_uri=uri)
        champion_version = resolve_champion_version(client, REGISTERED_MODEL_NAME)
        raw_versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        for mv in sorted(raw_versions, key=lambda item: int(item.version), reverse=True):
            tags = dict(mv.tags or {})
            aliases = list(getattr(mv, "aliases", None) or [])
            if str(mv.version) == champion_version and CHAMPION_ALIAS not in aliases:
                aliases = [CHAMPION_ALIAS, *aliases]
            run_metrics: dict[str, float] = {}
            source_run_id = tags.get("source_run_id") or tags.get("cabcast.source_run_id")
            for rid in (mv.run_id, source_run_id):
                if not rid:
                    continue
                try:
                    run = client.get_run(rid)
                    for k, v in run.data.metrics.items():
                        run_metrics.setdefault(k, float(v))
                except Exception:
                    continue
            versions_data.append({
                "name": REGISTERED_MODEL_NAME,
                "version": str(mv.version),
                "status": mv.status,
                "run_id": mv.run_id,
                "source_training_run_id": source_run_id,
                "aliases": aliases,
                "is_champion": str(mv.version) == str(champion_version),
                "tags": tags,
                "metrics": run_metrics,
                "creation_timestamp": mv.creation_timestamp,
            })
    except Exception as exc:
        registry_error = type(exc).__name__

    reports = list_comparison_reports(report_dir)
    history = load_governance_history(governance_dir)
    return {
        "model_name": REGISTERED_MODEL_NAME,
        "champion_version": str(champion_version),
        "versions": versions_data,
        "comparison_reports": reports,
        "governance_history": history,
        "registry_error": registry_error,
        "tracking_uri": uri,
    }


def evaluate_candidate_against_champion(
    challenger_model_path: Path | None = None,
    *,
    challenger_version: str | None = None,
    challenger_label: str = "Challenger candidate",
    challenger_params: dict[str, Any] | None = None,
    training_run_id: str | None = None,
    champion_version: str | None = None,
    tracking_uri: str | None = None,
    feature_dir: Path | None = None,
    report_dir: Path | None = None,
    governance_dir: Path | None = None,
    sample_builder: Callable | None = None,
    champion_loader: Callable | None = None,
    candidate_loader: Callable | None = None,
    mlflow_module=None,
) -> dict[str, Any]:
    """Evaluate a Challenger model against the registered Champion on 2021 validation.

    Both models are scored on the exact same 2021 chronological validation rows.
    The 2022 final holdout is never accessed. The Champion is never replaced here.
    """
    import lightgbm as lgb
    import mlflow as default_mlflow

    if challenger_model_path is None and challenger_version is None:
        raise ValueError("Provide either challenger_model_path or challenger_version")

    mlflow = mlflow_module or default_mlflow
    uri = _tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(training.EXPERIMENT_NAME)

    now = datetime.now(timezone.utc)
    run_key = now.strftime("%Y%m%dT%H%M%S%fZ")
    report_dir = Path(report_dir) if report_dir else RETRAINING_REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"comparison_{run_key}.json"

    original_feature_dir = training.FEATURE_DIR
    if feature_dir is not None:
        training.FEATURE_DIR = Path(feature_dir)
    try:
        builder = sample_builder or training._construct_year_samples
        validation = builder(training.VALIDATION_YEAR, 1)
        validation = validation.loc[np.isfinite(pd.to_numeric(validation["target"], errors="coerce"))].copy()
        if validation.empty:
            raise ValueError("The 2021 validation dataset has no usable target rows.")

        if champion_loader is not None:
            champion = champion_loader()
        else:
            champion = load_registered_model(tracking_uri=uri, version=champion_version)

        if challenger_version is not None:
            challenger_bundle = load_registered_model(tracking_uri=uri, version=str(challenger_version))
            challenger_booster = challenger_bundle.booster
            challenger_source = challenger_bundle.uri
        else:
            path = Path(challenger_model_path)
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Challenger model artifact is missing or empty: {path}")
            challenger_booster = candidate_loader(path) if candidate_loader else lgb.Booster(model_file=str(path))
            challenger_source = str(path)

        champ_pred = training.predict_nonnegative(champion.booster, validation)
        chal_pred = training.predict_nonnegative(challenger_booster, validation)

        champ_eval = training.evaluate_predictions(validation, champ_pred)
        chal_eval = training.evaluate_predictions(validation, chal_pred)
        champ_metrics = champ_eval["overall"]["lightgbm"]
        chal_metrics = chal_eval["overall"]["lightgbm"]

        comparison = compare_validation_metrics(chal_metrics, champ_metrics)
        metric_breakdown = summarize_metric_comparison(chal_metrics, champ_metrics)
        decision = "ACCEPTED" if comparison["accepted"] else "REJECTED"

        comparison_run_id = None
        experiment = mlflow.get_experiment_by_name(training.EXPERIMENT_NAME)
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name="champion_challenger_comparison",
        ) as run:
            comparison_run_id = run.info.run_id
            mlflow.set_tags({
                "cabcast.champion_version": str(champion.version),
                "cabcast.challenger_source": str(challenger_source),
                "cabcast.evaluation_period": "2021",
                "cabcast.decision": decision,
                "cabcast.promotion_status": "pending_human_approval",
            })
            mlflow.log_params({
                "validation_year": training.VALIDATION_YEAR,
                "final_holdout_accessed": "false",
                "champion_version": str(champion.version),
                "challenger_label": challenger_label,
                **(
                    {f"challenger_{k}": v for k, v in challenger_params.items()}
                    if challenger_params
                    else {}
                ),
            })
            logged = {}
            for role, vals in (("champion", champ_metrics), ("challenger", chal_metrics)):
                for metric in METRIC_NAMES:
                    logged[f"validation_2021_{role}_{metric}"] = float(vals[metric])
            mlflow.log_metrics(logged)

        report = {
            "monitoring_timestamp": now.isoformat(),
            "monitoring_run_timestamp": now.isoformat(),
            "monitoring_run_id": run_key,
            "monitoring_type": "champion_challenger_comparison",
            "scope": "historical_candidate_validation",
            "real_time_monitoring": False,
            "validation_period": "2021-01 through 2021-12; all hourly-zone rows",
            "final_holdout_period": "2022-01 through 2022-12 (never read)",
            "final_holdout_accessed": False,
            "validation_rows": int(len(validation)),
            "champion_version": str(champion.version),
            "incumbent_model_uri": champion.uri,
            "challenger_label": challenger_label,
            "challenger_version": str(challenger_version) if challenger_version is not None else None,
            "candidate_model_path": str(challenger_model_path) if challenger_model_path is not None else None,
            "candidate_training_run_id": training_run_id,
            "challenger_params": challenger_params or {},
            "comparison_run_id": comparison_run_id,
            "incumbent_metrics": champ_metrics,
            "candidate_metrics": chal_metrics,
            "metric_breakdown": metric_breakdown,
            "by_horizon_comparison": [
                {
                    "horizon": h_c["horizon"],
                    "champion_mae": h_i["lightgbm"]["mae"],
                    "challenger_mae": h_c["lightgbm"]["mae"],
                    "champion_rmse": h_i["lightgbm"]["rmse"],
                    "challenger_rmse": h_c["lightgbm"]["rmse"],
                    "champion_wape": h_i["lightgbm"]["wape_percent"],
                    "challenger_wape": h_c["lightgbm"]["wape_percent"],
                }
                for h_i, h_c in zip(champ_eval["by_horizon"], chal_eval["by_horizon"])
            ],
            "comparison": comparison,
            "decision": decision,
            "status": decision,
            "decision_reasons": comparison["reasons"],
            "approval": False,
            "promotion_status": "PENDING_APPROVAL" if decision == "ACCEPTED" else "BLOCKED_FAILED_GATE",
            "registration": None,
            "report_path": str(report_path),
            "model_provenance": {
                "incumbent": {
                    "name": champion.name,
                    "version": str(champion.version),
                    "model_uri": champion.uri,
                    "run_id": champion.run_id,
                },
                "candidate": {
                    "label": challenger_label,
                    "version": str(challenger_version) if challenger_version is not None else None,
                    "training_run_id": training_run_id,
                    "artifact_path": str(challenger_model_path) if challenger_model_path is not None else None,
                },
            },
        }
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        _append_governance_record(
            {
                "timestamp": now.isoformat(),
                "action": "EVALUATED",
                "champion_version": str(champion.version),
                "challenger_label": challenger_label,
                "challenger_version": str(challenger_version) if challenger_version is not None else None,
                "candidate_model_path": str(challenger_model_path) if challenger_model_path is not None else None,
                "comparison_run_id": comparison_run_id,
                "report_path": str(report_path),
                "gate_decision": decision,
                "champion_metrics": champ_metrics,
                "challenger_metrics": chal_metrics,
                "reviewer": None,
                "rationale": "Evaluated on 2021 validation dataset; Champion model remains unchanged.",
            },
            governance_dir=governance_dir,
        )
        return report
    finally:
        training.FEATURE_DIR = original_feature_dir


def train_and_evaluate_challenger(
    *,
    num_leaves: int = 47,
    learning_rate: float = 0.04,
    min_data_in_leaf: int = 80,
    feature_fraction: float = 0.9,
    challenger_label: str | None = None,
    feature_dir: Path | None = None,
    candidate_root: Path | None = None,
    report_dir: Path | None = None,
    governance_dir: Path | None = None,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Train a LightGBM Challenger on 2019-2020 and evaluate vs Champion on 2021.

    Never reads 2022 holdout data and never registers or replaces the Champion.
    """
    import lightgbm as lgb
    import mlflow

    if not 8 <= int(num_leaves) <= 128:
        raise ValueError("num_leaves must be between 8 and 128")
    if not 0.005 <= float(learning_rate) <= 0.25:
        raise ValueError("learning_rate must be between 0.005 and 0.25")
    if not 20 <= int(min_data_in_leaf) <= 1000:
        raise ValueError("min_data_in_leaf must be between 20 and 1000")
    if not 0.4 <= float(feature_fraction) <= 1.0:
        raise ValueError("feature_fraction must be between 0.4 and 1.0")

    uri = _tracking_uri(tracking_uri)
    now = datetime.now(timezone.utc)
    run_key = now.strftime("%Y%m%dT%H%M%S%fZ")
    candidate_dir = Path(candidate_root or BASE_DIR / "output" / "candidate_models") / run_key / "model"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    model_path = candidate_dir / "lightgbm_demand_model.txt"

    original_feature_dir = training.FEATURE_DIR
    if feature_dir is not None:
        training.FEATURE_DIR = Path(feature_dir)
    try:
        train_parts = [training._construct_year_samples(y, training.ORIGIN_STRIDE_DAYS) for y in training.TRAIN_YEARS]
        validation = training._construct_year_samples(training.VALIDATION_YEAR, 1)
        train_df = pd.concat(train_parts, ignore_index=True)
        del train_parts
        train_df = train_df.loc[np.isfinite(pd.to_numeric(train_df["target"], errors="coerce"))].copy()
        validation = validation.loc[np.isfinite(pd.to_numeric(validation["target"], errors="coerce"))].copy()

        train_set = lgb.Dataset(
            train_df[training.MODEL_FEATURES],
            label=train_df["target"].astype(float),
            categorical_feature=["pickup_zone_id"],
            free_raw_data=False,
        )
        valid_set = lgb.Dataset(
            validation[training.MODEL_FEATURES],
            label=validation["target"].astype(float),
            categorical_feature=["pickup_zone_id"],
            reference=train_set,
            free_raw_data=False,
        )
        params = {
            "objective": "poisson",
            "metric": "mae",
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "max_depth": -1,
            "min_data_in_leaf": int(min_data_in_leaf),
            "feature_fraction": float(feature_fraction),
            "verbosity": -1,
            "seed": 42,
            "num_threads": max(1, (os.cpu_count() or 2) - 1),
        }
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(training.EXPERIMENT_NAME)
        with mlflow.start_run(run_name=f"challenger_train_{run_key}") as run:
            booster = lgb.train(
                params,
                train_set,
                num_boost_round=training.MAX_BOOST_ROUNDS,
                valid_sets=[valid_set],
                valid_names=["validation_2021"],
                callbacks=[lgb.early_stopping(training.EARLY_STOPPING_ROUNDS), lgb.log_evaluation(100)],
            )
            booster.save_model(str(model_path))
            mlflow.log_params({
                **params,
                "train_years": "2019,2020",
                "validation_year": 2021,
                "final_holdout_accessed": "false",
            })
            mlflow.log_metric("best_iteration", float(booster.best_iteration))
            mlflow.log_artifact(str(model_path), artifact_path="model")
            training_run_id = run.info.run_id
    finally:
        training.FEATURE_DIR = original_feature_dir

    label = challenger_label or f"LightGBM Challenger (leaves={num_leaves}, lr={learning_rate})"
    return evaluate_candidate_against_champion(
        model_path,
        challenger_label=label,
        challenger_params={
            "num_leaves": int(num_leaves),
            "learning_rate": float(learning_rate),
            "min_data_in_leaf": int(min_data_in_leaf),
            "feature_fraction": float(feature_fraction),
        },
        training_run_id=training_run_id,
        tracking_uri=uri,
        feature_dir=feature_dir,
        report_dir=report_dir,
        governance_dir=governance_dir,
    )


def promote_challenger_to_champion(
    *,
    report_path: Path | None = None,
    challenger_version: str | None = None,
    candidate_model_path: Path | None = None,
    approved: bool = False,
    reviewer: str = "",
    rationale: str = "",
    tracking_uri: str | None = None,
    governance_dir: Path | None = None,
) -> dict[str, Any]:
    """Promote a passing Challenger to Champion ONLY after explicit human approval."""
    import lightgbm as lgb
    import mlflow
    from mlflow import MlflowClient

    if approved is not True:
        raise ApprovalRequiredError(
            "Explicit human approval (approved=True) is required before promoting a Challenger to Champion."
        )
    if not str(reviewer).strip():
        raise ApprovalRequiredError("Reviewer name or identifier is required to approve promotion.")
    if not str(rationale).strip():
        raise ApprovalRequiredError("Promotion rationale is required for the governance audit trail.")

    report: dict[str, Any] = {}
    if report_path is not None:
        rpath = Path(report_path)
        if not rpath.is_file():
            raise FileNotFoundError(f"Evaluation report not found: {rpath}")
        report = json.loads(rpath.read_text(encoding="utf-8"))
        if report.get("final_holdout_accessed") is not False:
            raise ApprovalRequiredError("Cannot promote from a report that accessed the 2022 final holdout.")
        comparison = report.get("comparison") or {}
        if not comparison.get("accepted"):
            reasons = "; ".join(comparison.get("reasons") or report.get("decision_reasons") or ["Validation gate failed."])
            raise ApprovalRequiredError(f"Promotion blocked because Challenger did not pass validation gate: {reasons}")
        if candidate_model_path is None and report.get("candidate_model_path"):
            candidate_model_path = Path(report["candidate_model_path"])
        if challenger_version is None and report.get("challenger_version"):
            challenger_version = str(report["challenger_version"])

    uri = _tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(training.EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=uri)
    previous_champion = resolve_champion_version(client, REGISTERED_MODEL_NAME)
    now = datetime.now(timezone.utc)

    if challenger_version is None:
        if candidate_model_path is None or not Path(candidate_model_path).is_file():
            raise FileNotFoundError("Candidate model artifact is required to register and promote Challenger.")
        booster = lgb.Booster(model_file=str(candidate_model_path))
        experiment = mlflow.get_experiment_by_name(training.EXPERIMENT_NAME)
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name="approved_challenger_registration",
        ) as reg_run:
            mlflow.set_tags({
                "cabcast.approval": "explicit_human_promotion",
                "cabcast.reviewer": str(reviewer).strip(),
                "cabcast.previous_champion_version": str(previous_champion),
                "cabcast.comparison_run_id": str(report.get("comparison_run_id") or ""),
                "cabcast.candidate_training_run_id": str(report.get("candidate_training_run_id") or ""),
            })
            if report.get("candidate_metrics"):
                mlflow.log_metrics({
                    f"validation_2021_{m}": float(report["candidate_metrics"][m])
                    for m in METRIC_NAMES
                    if report["candidate_metrics"].get(m) is not None
                })
            mlflow.lightgbm.log_model(
                lgb_model=booster,
                name="lightgbm_demand_model",
                registered_model_name=REGISTERED_MODEL_NAME,
                metadata={
                    "approved_by": str(reviewer).strip(),
                    "rationale": str(rationale).strip(),
                    "comparison_run_id": str(report.get("comparison_run_id") or ""),
                },
            )
            reg_run_id = reg_run.info.run_id
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        matched = [v for v in versions if v.run_id == reg_run_id]
        if len(matched) != 1:
            raise RuntimeError(f"Expected one newly registered version for run {reg_run_id}, found {len(matched)}")
        challenger_version = str(matched[0].version)

    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, str(challenger_version))
    client.set_model_version_tag(REGISTERED_MODEL_NAME, str(challenger_version), "cabcast.promoted_by", str(reviewer).strip())
    client.set_model_version_tag(REGISTERED_MODEL_NAME, str(challenger_version), "cabcast.promoted_at", now.isoformat())
    client.set_model_version_tag(REGISTERED_MODEL_NAME, str(challenger_version), "cabcast.promotion_rationale", str(rationale).strip())
    client.set_model_version_tag(REGISTERED_MODEL_NAME, str(challenger_version), "cabcast.previous_champion_version", str(previous_champion))

    decision_record = {
        "timestamp": now.isoformat(),
        "action": "PROMOTED_TO_CHAMPION",
        "previous_champion_version": str(previous_champion),
        "new_champion_version": str(challenger_version),
        "model_uri": f"models:/{REGISTERED_MODEL_NAME}/{challenger_version}",
        "reviewer": str(reviewer).strip(),
        "rationale": str(rationale).strip(),
        "report_path": str(report_path) if report_path else None,
        "comparison_run_id": report.get("comparison_run_id"),
        "champion_metrics": report.get("incumbent_metrics"),
        "challenger_metrics": report.get("candidate_metrics"),
    }
    _append_governance_record(decision_record, governance_dir=governance_dir)

    if report_path is not None and Path(report_path).is_file():
        report["approval"] = True
        report["promotion_status"] = "PROMOTED"
        report["registration"] = {
            "model_name": REGISTERED_MODEL_NAME,
            "version": str(challenger_version),
            "model_uri": f"models:/{REGISTERED_MODEL_NAME}/{challenger_version}",
            "previous_champion_version": str(previous_champion),
            "promoted_by": str(reviewer).strip(),
            "promoted_at": now.isoformat(),
        }
        Path(report_path).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    return decision_record


def reject_challenger_candidate(
    *,
    report_path: Path | None = None,
    challenger_version: str | None = None,
    reviewer: str = "",
    rationale: str = "",
    tracking_uri: str | None = None,
    governance_dir: Path | None = None,
) -> dict[str, Any]:
    """Record an explicit human rejection of a Challenger without touching Champion."""
    from mlflow import MlflowClient

    if not str(reviewer).strip():
        raise ValueError("Reviewer name or identifier is required to record rejection.")
    if not str(rationale).strip():
        raise ValueError("Rejection rationale is required for the governance audit trail.")

    report: dict[str, Any] = {}
    if report_path is not None and Path(report_path).is_file():
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))

    uri = _tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=uri)
    champion_version = resolve_champion_version(client, REGISTERED_MODEL_NAME)
    now = datetime.now(timezone.utc)

    if challenger_version is not None:
        try:
            client.set_model_version_tag(
                REGISTERED_MODEL_NAME, str(challenger_version),
                "cabcast.rejected_by", str(reviewer).strip(),
            )
        except Exception:
            pass

    decision_record = {
        "timestamp": now.isoformat(),
        "action": "REJECTED_BY_REVIEWER",
        "champion_version": str(champion_version),
        "challenger_version": str(challenger_version) if challenger_version is not None else report.get("challenger_version"),
        "candidate_model_path": report.get("candidate_model_path"),
        "reviewer": str(reviewer).strip(),
        "rationale": str(rationale).strip(),
        "report_path": str(report_path) if report_path else None,
        "comparison_run_id": report.get("comparison_run_id"),
        "champion_metrics": report.get("incumbent_metrics"),
        "challenger_metrics": report.get("candidate_metrics"),
    }
    _append_governance_record(decision_record, governance_dir=governance_dir)

    if report_path is not None and Path(report_path).is_file():
        report["promotion_status"] = "REJECTED_BY_REVIEWER"
        report["rejected_by"] = str(reviewer).strip()
        report["rejection_rationale"] = str(rationale).strip()
        Path(report_path).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    return decision_record
