"""Confidence-aware demand forecasting via Conformalized Quantile Regression (CQR).

Trains lower (q=0.10) and upper (q=0.90) LightGBM quantile models on 2019-2020
using 2021 H1 (Jan-Jun) only for early stopping, calibrates scale-normalized
conformal intervals per horizon on 2021 Q3 (Jul-Sep), and evaluates out-of-
calibration coverage and width on 2021 Q4 (Oct-Dec).

The 2022 final test set is never read during training or conformal calibration.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models import train as training

LOGGER = logging.getLogger(__name__)
BASE_DIR = training.BASE_DIR
UNCERTAINTY_DIR = BASE_DIR / "output" / "models" / "uncertainty"
EVALUATION_DIR = training.EVALUATION_DIR
DEFAULT_CONFIDENCE_LEVEL = 0.80
ALPHA_LOW = 0.10
ALPHA_HIGH = 0.90
SCALE_FLOOR = 1.0
LOWER_MODEL_FILENAME = "lightgbm_quantile_lower.txt"
UPPER_MODEL_FILENAME = "lightgbm_quantile_upper.txt"
CALIBRATION_FILENAME = "conformal_calibration.json"


@dataclass(frozen=True)
class UncertaintyModelBundle:
    lower_booster: Any
    upper_booster: Any
    calibration: dict[str, Any]
    uncertainty_dir: Path


def _conformal_quantile(scores: np.ndarray, confidence_level: float) -> float:
    """Finite-sample split conformal quantile ceil((n + 1) * level) / n."""
    finite = np.asarray(scores, dtype="float64")
    finite = finite[np.isfinite(finite)]
    n = len(finite)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile from an empty score array")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1); received {confidence_level}")
    rank = min(n, max(1, int(math.ceil((n + 1) * confidence_level))))
    sorted_scores = np.sort(finite)
    return float(sorted_scores[rank - 1])


def _demand_tier_keys(raw_upper: np.ndarray) -> np.ndarray:
    """Assign each row to a feature-determined demand tier for Mondrian CQR."""
    high = np.asarray(raw_upper, dtype="float64")
    return np.where(high < 5.0, "low", np.where(high < 25.0, "moderate", "high"))


def calibrate_cqr_scores(
    y_true: np.ndarray,
    raw_lower: np.ndarray,
    raw_upper: np.ndarray,
    horizons: np.ndarray | None = None,
    *,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    scale_floor: float = SCALE_FLOOR,
) -> dict[str, Any]:
    """Compute global, horizon, and demand-tier Mondrian CQR adjustment factors."""
    y = np.asarray(y_true, dtype="float64")
    low = np.maximum(0.0, np.asarray(raw_lower, dtype="float64"))
    high = np.maximum(low, np.asarray(raw_upper, dtype="float64"))
    if not (y.shape == low.shape == high.shape):
        raise ValueError("y_true, raw_lower, and raw_upper must have matching shapes")
    valid = np.isfinite(y) & np.isfinite(low) & np.isfinite(high)
    if not valid.any():
        raise ValueError("Calibration set contains no finite target/quantile rows")

    scale = np.maximum(high[valid] - low[valid], float(scale_floor))
    scores = np.maximum(low[valid] - y[valid], y[valid] - high[valid]) / scale
    q_global = _conformal_quantile(scores, confidence_level)

    tiers = _demand_tier_keys(high[valid])
    q_by_tier: dict[str, float] = {}
    tier_counts: dict[str, int] = {}
    for tier_name in ("low", "moderate", "high"):
        mask = tiers == tier_name
        count = int(mask.sum())
        tier_counts[tier_name] = count
        q_by_tier[tier_name] = (
            _conformal_quantile(scores[mask], confidence_level) if count >= 20 else q_global
        )

    q_by_horizon: dict[str, float] = {}
    horizon_counts: dict[str, int] = {}
    if horizons is not None:
        h_vals = np.asarray(horizons)[valid]
        for h in sorted({int(val) for val in h_vals}):
            mask = h_vals == h
            count = int(mask.sum())
            horizon_counts[str(h)] = count
            q_by_horizon[str(h)] = (
                _conformal_quantile(scores[mask], confidence_level) if count >= 20 else q_global
            )

    return {
        "confidence_level": float(confidence_level),
        "alpha_low": float((1.0 - confidence_level) / 2.0),
        "alpha_high": float(1.0 - (1.0 - confidence_level) / 2.0),
        "scale_floor": float(scale_floor),
        "calibration_rows": int(valid.sum()),
        "q_cal_global": float(q_global),
        "q_cal_by_tier": q_by_tier,
        "tier_calibration_counts": tier_counts,
        "q_cal_by_horizon": q_by_horizon,
        "horizon_calibration_counts": horizon_counts,
    }


def apply_cqr_calibration(
    raw_lower: np.ndarray,
    raw_upper: np.ndarray,
    horizons: np.ndarray | pd.Series,
    calibration: dict[str, Any],
    *,
    expected_predictions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Mondrian demand-tier (with horizon fallback) scale-normalized CQR."""
    low = np.maximum(0.0, np.asarray(raw_lower, dtype="float64"))
    high = np.maximum(low, np.asarray(raw_upper, dtype="float64"))
    h_arr = np.asarray(horizons, dtype="int64")
    if low.shape != high.shape or low.shape != h_arr.shape:
        raise ValueError("raw_lower, raw_upper, and horizons must share the same 1D shape")

    scale_floor = float(calibration.get("scale_floor", SCALE_FLOOR))
    q_global = float(calibration["q_cal_global"])
    q_tier_map = {str(k): float(v) for k, v in calibration.get("q_cal_by_tier", {}).items()}
    if q_tier_map:
        tier_keys = _demand_tier_keys(high)
        q_vec = np.array([q_tier_map.get(str(t), q_global) for t in tier_keys], dtype="float64")
    else:
        q_map = {int(k): float(v) for k, v in calibration.get("q_cal_by_horizon", {}).items()}
        q_vec = np.array([q_map.get(int(h), q_global) for h in h_arr], dtype="float64")

    scale = np.maximum(high - low, scale_floor)
    adj_low = np.maximum(0.0, low - q_vec * scale)
    adj_high = np.maximum(adj_low, high + q_vec * scale)

    if expected_predictions is not None:
        expected = np.maximum(0.0, np.asarray(expected_predictions, dtype="float64"))
        if expected.shape != low.shape:
            raise ValueError("expected_predictions must match raw_lower shape")
        adj_low = np.maximum(0.0, np.minimum(adj_low, expected))
        adj_high = np.maximum(adj_high, expected)

    if not (np.isfinite(adj_low).all() and np.isfinite(adj_high).all()):
        raise ValueError("Calibrated prediction intervals contain non-finite values")
    return adj_low, adj_high


def evaluate_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> dict[str, float | int | None]:
    """Compute empirical coverage, interval width statistics, and Winkler interval score."""
    y = np.asarray(y_true, dtype="float64")
    lo = np.asarray(lower, dtype="float64")
    hi = np.asarray(upper, dtype="float64")
    if not (y.shape == lo.shape == hi.shape):
        raise ValueError("y_true, lower, and upper must share the same shape")
    valid = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    n = int(valid.sum())
    if n == 0:
        return {
            "n": 0,
            "nominal_coverage": float(confidence_level),
            "empirical_coverage": None,
            "coverage_error": None,
            "mean_width": None,
            "median_width": None,
            "p90_width": None,
            "below_lower_rate": None,
            "above_upper_rate": None,
            "mean_winkler_score": None,
        }

    yv, lov, hiv = y[valid], lo[valid], hi[valid]
    covered = (yv >= lov) & (yv <= hiv)
    width = np.maximum(0.0, hiv - lov)
    alpha = max(1e-9, 1.0 - float(confidence_level))
    winkler = (
        width
        + (2.0 / alpha) * np.maximum(0.0, lov - yv)
        + (2.0 / alpha) * np.maximum(0.0, yv - hiv)
    )
    empirical = float(covered.mean())
    return {
        "n": n,
        "nominal_coverage": float(confidence_level),
        "empirical_coverage": empirical,
        "coverage_error": float(empirical - float(confidence_level)),
        "mean_width": float(width.mean()),
        "median_width": float(np.median(width)),
        "p90_width": float(np.quantile(width, 0.90)),
        "below_lower_rate": float((yv < lov).mean()),
        "above_upper_rate": float((yv > hiv).mean()),
        "mean_winkler_score": float(winkler.mean()),
    }


def _construct_month_range_samples(year: int, months: range, stride: int, feature_dir: Path) -> pd.DataFrame:
    original_dir = training.FEATURE_DIR
    training.FEATURE_DIR = Path(feature_dir)
    try:
        rows = []
        for month in months:
            month_frame = training._read_month(year, month)
            prev_year, prev_month = (year - 1, 12) if month == 1 else (year, month - 1)
            boundary = None
            try:
                previous = training._read_month(prev_year, prev_month)
                previous["pickup_hour"] = pd.to_datetime(previous.pickup_hour)
                boundary = previous.loc[previous.pickup_hour == previous.pickup_hour.max()].copy()
                del previous
            except FileNotFoundError:
                pass
            samples = training.build_direct_horizon_samples(
                month_frame, history=boundary, sample_stride_days=stride
            )
            rows.append(samples)
            del month_frame, samples
        return pd.concat(rows, ignore_index=True)
    finally:
        training.FEATURE_DIR = original_dir


def _train_quantile_booster(
    train_df: pd.DataFrame,
    early_stop_df: pd.DataFrame,
    *,
    alpha: float,
    max_boost_rounds: int = training.MAX_BOOST_ROUNDS,
    early_stopping_rounds: int = training.EARLY_STOPPING_ROUNDS,
):
    import lightgbm as lgb

    train_set = lgb.Dataset(
        train_df[training.MODEL_FEATURES],
        label=train_df["target"].astype(float),
        categorical_feature=["pickup_zone_id"],
        free_raw_data=False,
    )
    valid_set = lgb.Dataset(
        early_stop_df[training.MODEL_FEATURES],
        label=early_stop_df["target"].astype(float),
        categorical_feature=["pickup_zone_id"],
        reference=train_set,
        free_raw_data=False,
    )
    params = {
        "objective": "quantile",
        "alpha": float(alpha),
        "metric": "quantile",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.9,
        "verbosity": -1,
        "seed": 42,
        "num_threads": max(1, (os.cpu_count() or 2) - 1),
    }
    return lgb.train(
        params,
        train_set,
        num_boost_round=max_boost_rounds,
        valid_sets=[valid_set],
        valid_names=["early_stop_2021_h1"],
        callbacks=[lgb.early_stopping(early_stopping_rounds), lgb.log_evaluation(100)],
    )


def _demand_tier_metrics(y_true: np.ndarray, expected: np.ndarray, lower: np.ndarray, upper: np.ndarray, confidence_level: float) -> list[dict]:
    tiers = [
        ("Low (expected < 5)", expected < 5.0),
        ("Moderate (5 <= expected < 25)", (expected >= 5.0) & (expected < 25.0)),
        ("High (expected >= 25)", expected >= 25.0),
    ]
    rows = []
    for label, mask in tiers:
        stats = evaluate_interval_metrics(y_true[mask], lower[mask], upper[mask], confidence_level=confidence_level)
        rows.append({"tier": label, **stats})
    return rows


def train_and_calibrate_uncertainty(
    *,
    feature_dir: Path | None = None,
    uncertainty_dir: Path | None = None,
    evaluation_dir: Path | None = None,
    point_model_path: Path | None = None,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    max_boost_rounds: int = training.MAX_BOOST_ROUNDS,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train lower/upper quantile LightGBM boosters and calibrate CQR on 2021 only.

    Protocol:
    - Training: 2019-2020 (stride 3 days)
    - Early stopping: 2021-01 through 2021-06
    - Conformal calibration: 2021-07 through 2021-09
    - Out-of-calibration evaluation: 2021-10 through 2021-12
    - 2022 final test set: NEVER accessed.
    """
    import lightgbm as lgb

    feature_dir = Path(feature_dir) if feature_dir else training.FEATURE_DIR
    uncertainty_dir = Path(uncertainty_dir) if uncertainty_dir else UNCERTAINTY_DIR
    evaluation_dir = Path(evaluation_dir) if evaluation_dir else EVALUATION_DIR
    point_model_path = Path(point_model_path) if point_model_path else training.MODEL_DIR / "lightgbm_demand_model.txt"

    alpha_low = (1.0 - confidence_level) / 2.0
    alpha_high = 1.0 - alpha_low

    train_parts = [_construct_month_range_samples(y, range(1, 13), training.ORIGIN_STRIDE_DAYS, feature_dir) for y in training.TRAIN_YEARS]
    train_df = pd.concat(train_parts, ignore_index=True)
    del train_parts
    train_df = train_df.loc[np.isfinite(pd.to_numeric(train_df["target"], errors="coerce"))].copy()

    early_stop_df = _construct_month_range_samples(2021, range(1, 7), 1, feature_dir)
    early_stop_df = early_stop_df.loc[np.isfinite(pd.to_numeric(early_stop_df["target"], errors="coerce"))].copy()

    cal_df = _construct_month_range_samples(2021, range(7, 10), 1, feature_dir)
    cal_df = cal_df.loc[np.isfinite(pd.to_numeric(cal_df["target"], errors="coerce"))].copy()

    eval_df = _construct_month_range_samples(2021, range(10, 13), 1, feature_dir)
    eval_df = eval_df.loc[np.isfinite(pd.to_numeric(eval_df["target"], errors="coerce"))].copy()

    LOGGER.info(
        "Training quantile models: train=%d, early_stop_2021H1=%d, cal_2021Q3=%d, eval_2021Q4=%d",
        len(train_df), len(early_stop_df), len(cal_df), len(eval_df),
    )

    lower_booster = _train_quantile_booster(train_df, early_stop_df, alpha=alpha_low, max_boost_rounds=max_boost_rounds)
    upper_booster = _train_quantile_booster(train_df, early_stop_df, alpha=alpha_high, max_boost_rounds=max_boost_rounds)

    del train_df, early_stop_df

    cal_raw_low = np.maximum(0.0, np.asarray(lower_booster.predict(cal_df[training.MODEL_FEATURES], num_iteration=lower_booster.best_iteration), dtype="float64"))
    cal_raw_high = np.maximum(cal_raw_low, np.asarray(upper_booster.predict(cal_df[training.MODEL_FEATURES], num_iteration=upper_booster.best_iteration), dtype="float64"))
    cal_y = pd.to_numeric(cal_df["target"], errors="coerce").to_numpy(dtype="float64")
    cal_horizons = cal_df["horizon"].to_numpy(dtype="int64")

    calibration = calibrate_cqr_scores(
        cal_y, cal_raw_low, cal_raw_high, cal_horizons, confidence_level=confidence_level,
    )
    del cal_df

    eval_X = eval_df[training.MODEL_FEATURES]
    eval_y = pd.to_numeric(eval_df["target"], errors="coerce").to_numpy(dtype="float64")
    eval_horizons = eval_df["horizon"].to_numpy(dtype="int64")

    eval_raw_low = np.maximum(0.0, np.asarray(lower_booster.predict(eval_X, num_iteration=lower_booster.best_iteration), dtype="float64"))
    eval_raw_high = np.maximum(eval_raw_low, np.asarray(upper_booster.predict(eval_X, num_iteration=upper_booster.best_iteration), dtype="float64"))

    point_expected = None
    if point_model_path.is_file() and point_model_path.stat().st_size > 0:
        point_booster = lgb.Booster(model_file=str(point_model_path))
        point_expected = training.predict_nonnegative(point_booster, eval_df)

    eval_cqr_low, eval_cqr_high = apply_cqr_calibration(
        eval_raw_low, eval_raw_high, eval_horizons, calibration, expected_predictions=None,
    )
    eval_serving_low, eval_serving_high = apply_cqr_calibration(
        eval_raw_low, eval_raw_high, eval_horizons, calibration, expected_predictions=point_expected,
    )

    uncalibrated_metrics = evaluate_interval_metrics(eval_y, eval_raw_low, eval_raw_high, confidence_level=confidence_level)
    cqr_metrics = evaluate_interval_metrics(eval_y, eval_cqr_low, eval_cqr_high, confidence_level=confidence_level)
    serving_metrics = evaluate_interval_metrics(eval_y, eval_serving_low, eval_serving_high, confidence_level=confidence_level)

    by_horizon = []
    for h in range(1, 25):
        mask = eval_horizons == h
        by_horizon.append({
            "horizon": h,
            "uncalibrated": evaluate_interval_metrics(eval_y[mask], eval_raw_low[mask], eval_raw_high[mask], confidence_level=confidence_level),
            "calibrated_cqr": evaluate_interval_metrics(eval_y[mask], eval_cqr_low[mask], eval_cqr_high[mask], confidence_level=confidence_level),
            "serving_interval": evaluate_interval_metrics(eval_y[mask], eval_serving_low[mask], eval_serving_high[mask], confidence_level=confidence_level),
        })

    ref_expected = point_expected if point_expected is not None else 0.5 * (eval_serving_low + eval_serving_high)
    by_demand_tier = _demand_tier_metrics(eval_y, ref_expected, eval_serving_low, eval_serving_high, confidence_level)

    uncertainty_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    lower_path = uncertainty_dir / LOWER_MODEL_FILENAME
    upper_path = uncertainty_dir / UPPER_MODEL_FILENAME
    cal_path = uncertainty_dir / CALIBRATION_FILENAME
    report_path = evaluation_dir / "uncertainty_calibration_2021.json"

    lower_booster.save_model(str(lower_path))
    upper_booster.save_model(str(upper_path))

    artifact = {
        "method": "Mondrian Conformalized Quantile Regression (scale-normalized demand-tier CQR over LightGBM Quantile Regression)",
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "train_years": [2019, 2020],
            "early_stopping_period": "2021-01 through 2021-06",
            "calibration_period": "2021-07 through 2021-09",
            "evaluation_period": "2021-10 through 2021-12",
            "final_test_year": 2022,
            "final_test_accessed": False,
            "lower_best_iteration": int(lower_booster.best_iteration),
            "upper_best_iteration": int(upper_booster.best_iteration),
        },
        **calibration,
        "evaluation_2021_q4": {
            "uncalibrated_quantile": uncalibrated_metrics,
            "calibrated_cqr": cqr_metrics,
            "serving_interval": serving_metrics,
            "by_horizon": by_horizon,
            "by_demand_tier": by_demand_tier,
        },
        "artifacts": {
            "lower_model": str(lower_path),
            "upper_model": str(upper_path),
            "calibration_json": str(cal_path),
        },
    }
    cal_path.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")
    report_path.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")

    if log_mlflow:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{(BASE_DIR / 'output' / 'mlflow.db').as_posix()}")
        mlflow.set_experiment(training.EXPERIMENT_NAME)
        with mlflow.start_run(run_name="uncertainty_quantile_cqr_calibration") as run:
            mlflow.log_params({
                "method": "scale_normalized_cqr",
                "confidence_level": confidence_level,
                "alpha_low": alpha_low,
                "alpha_high": alpha_high,
                "calibration_period": "2021-07..2021-09",
                "evaluation_period": "2021-10..2021-12",
                "final_test_accessed": "false",
            })
            mlflow.log_metrics({
                "eval_2021q4_uncalibrated_coverage": float(uncalibrated_metrics["empirical_coverage"]),
                "eval_2021q4_uncalibrated_width": float(uncalibrated_metrics["mean_width"]),
                "eval_2021q4_cqr_coverage": float(cqr_metrics["empirical_coverage"]),
                "eval_2021q4_cqr_width": float(cqr_metrics["mean_width"]),
                "eval_2021q4_serving_coverage": float(serving_metrics["empirical_coverage"]),
                "eval_2021q4_serving_width": float(serving_metrics["mean_width"]),
                "eval_2021q4_winkler_score": float(serving_metrics["mean_winkler_score"]),
            })
            mlflow.log_artifact(str(lower_path), artifact_path="uncertainty")
            mlflow.log_artifact(str(upper_path), artifact_path="uncertainty")
            mlflow.log_artifact(str(cal_path), artifact_path="uncertainty")
            artifact["mlflow_run_id"] = run.info.run_id
            cal_path.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")
            report_path.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")

    return artifact


def load_uncertainty_bundle(uncertainty_dir: Path | None = None) -> UncertaintyModelBundle:
    """Load the saved lower/upper quantile boosters and conformal calibration metadata."""
    import lightgbm as lgb

    target_dir = Path(uncertainty_dir) if uncertainty_dir else UNCERTAINTY_DIR
    lower_path = target_dir / LOWER_MODEL_FILENAME
    upper_path = target_dir / UPPER_MODEL_FILENAME
    cal_path = target_dir / CALIBRATION_FILENAME
    for path in (lower_path, upper_path, cal_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required uncertainty model artifact is missing or empty: {path}")

    lower_booster = lgb.Booster(model_file=str(lower_path))
    upper_booster = lgb.Booster(model_file=str(upper_path))
    for name, booster in (("lower", lower_booster), ("upper", upper_booster)):
        if list(booster.feature_name()) != training.MODEL_FEATURES:
            raise ValueError(
                f"Uncertainty {name} booster feature order {booster.feature_name()!r} "
                f"does not match {training.MODEL_FEATURES!r}"
            )
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    if calibration.get("protocol", {}).get("final_test_accessed") is not False:
        raise ValueError("Uncertainty calibration artifact must confirm final_test_accessed is False")
    return UncertaintyModelBundle(
        lower_booster=lower_booster,
        upper_booster=upper_booster,
        calibration=calibration,
        uncertainty_dir=target_dir,
    )


def predict_uncertainty_intervals(
    bundle: UncertaintyModelBundle,
    features: pd.DataFrame,
    expected_predictions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Predict calibrated lower and upper bounds for validated model features."""
    raw_low = np.maximum(0.0, np.asarray(bundle.lower_booster.predict(features), dtype="float64"))
    raw_high = np.maximum(raw_low, np.asarray(bundle.upper_booster.predict(features), dtype="float64"))
    lower, upper = apply_cqr_calibration(
        raw_low,
        raw_high,
        features["horizon"].to_numpy(dtype="int64"),
        bundle.calibration,
        expected_predictions=expected_predictions,
    )
    eval_summary = bundle.calibration.get("evaluation_2021_q4", {}).get("serving_interval", {})
    metadata = {
        "method": bundle.calibration.get("method"),
        "confidence_level": float(bundle.calibration.get("confidence_level", DEFAULT_CONFIDENCE_LEVEL)),
        "calibration_period": bundle.calibration.get("protocol", {}).get("calibration_period"),
        "evaluation_period": bundle.calibration.get("protocol", {}).get("evaluation_period"),
        "evaluated_coverage": eval_summary.get("empirical_coverage"),
        "evaluated_mean_width": eval_summary.get("mean_width"),
    }
    return lower, upper, metadata


def evaluate_frozen_uncertainty_on_2022(
    *,
    feature_dir: Path | None = None,
    uncertainty_dir: Path | None = None,
    point_model_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Read-only evaluation of already-calibrated CQR intervals on the 2022 holdout."""
    import lightgbm as lgb

    feature_dir = Path(feature_dir) if feature_dir else training.FEATURE_DIR
    uncertainty_dir = Path(uncertainty_dir) if uncertainty_dir else UNCERTAINTY_DIR
    point_model_path = Path(point_model_path) if point_model_path else training.MODEL_DIR / "lightgbm_demand_model.txt"
    output_dir = Path(output_dir) if output_dir else EVALUATION_DIR

    bundle = load_uncertainty_bundle(uncertainty_dir)
    point_booster = lgb.Booster(model_file=str(point_model_path))
    confidence_level = float(bundle.calibration["confidence_level"])

    actual_parts, expected_parts, raw_low_parts, raw_high_parts, cal_low_parts, cal_high_parts, horizon_parts = [], [], [], [], [], [], []
    for month in range(1, 13):
        samples = _construct_month_range_samples(2022, range(month, month + 1), 1, feature_dir)
        actual = pd.to_numeric(samples["target"], errors="coerce").to_numpy(dtype="float64")
        horizons = samples["horizon"].to_numpy(dtype="int64")
        expected = training.predict_nonnegative(point_booster, samples)
        lower, upper, _ = predict_uncertainty_intervals(bundle, samples[training.MODEL_FEATURES], expected)
        raw_low = np.maximum(0.0, np.asarray(bundle.lower_booster.predict(samples[training.MODEL_FEATURES]), dtype="float64"))
        raw_high = np.maximum(raw_low, np.asarray(bundle.upper_booster.predict(samples[training.MODEL_FEATURES]), dtype="float64"))
        actual_parts.append(actual)
        expected_parts.append(expected)
        raw_low_parts.append(raw_low)
        raw_high_parts.append(raw_high)
        cal_low_parts.append(lower)
        cal_high_parts.append(upper)
        horizon_parts.append(horizons)

    all_y = np.concatenate(actual_parts)
    all_expected = np.concatenate(expected_parts)
    all_raw_low = np.concatenate(raw_low_parts)
    all_raw_high = np.concatenate(raw_high_parts)
    all_cal_low = np.concatenate(cal_low_parts)
    all_cal_high = np.concatenate(cal_high_parts)
    all_h = np.concatenate(horizon_parts)

    by_horizon = []
    for h in range(1, 25):
        mask = all_h == h
        by_horizon.append({
            "horizon": h,
            "serving_interval": evaluate_interval_metrics(all_y[mask], all_cal_low[mask], all_cal_high[mask], confidence_level=confidence_level),
        })

    result = {
        "period": "2022-01 through 2022-12",
        "calibrated_on_test": False,
        "confidence_level": confidence_level,
        "rows_evaluated": int(len(all_y)),
        "uncalibrated_quantile": evaluate_interval_metrics(all_y, all_raw_low, all_raw_high, confidence_level=confidence_level),
        "serving_interval": evaluate_interval_metrics(all_y, all_cal_low, all_cal_high, confidence_level=confidence_level),
        "by_horizon": by_horizon,
        "by_demand_tier": _demand_tier_metrics(all_y, all_expected, all_cal_low, all_cal_high, confidence_level),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "uncertainty_final_test_2022.json"
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = train_and_calibrate_uncertainty()
    print(json.dumps(summary["evaluation_2021_q4"], indent=2))
