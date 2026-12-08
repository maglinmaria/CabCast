"""Final untouched 2022 evaluation for the saved CabCast LightGBM model."""
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.train import (
    BASE_DIR,
    FEATURE_COLUMNS,
    MODEL_FEATURES,
    _monthly_path,
    build_direct_horizon_samples,
    predict_nonnegative,
)

FEATURE_DIR = BASE_DIR / "data" / "features"
MODEL_PATH = BASE_DIR / "output" / "models" / "lightgbm_demand_model.txt"
OUTPUT_DIR = BASE_DIR / "output" / "model_evaluation"
YEAR = 2022


def metric_summary(actual, prediction):
    """MAE, RMSE, WAPE and valid row count, excluding non-finite pairs."""
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if actual.shape != prediction.shape:
        raise ValueError("Actual and prediction arrays must have matching shapes")
    valid = np.isfinite(actual) & np.isfinite(prediction)
    if not valid.any():
        return {"n": 0, "mae": None, "rmse": None, "wape_percent": None}
    errors = prediction[valid] - actual[valid]
    absolute_error = float(np.abs(errors).sum())
    actual_sum = float(np.abs(actual[valid]).sum())
    return {
        "n": int(valid.sum()),
        "mae": absolute_error / int(valid.sum()),
        "rmse": math.sqrt(float(np.square(errors).sum()) / int(valid.sum())),
        "wape_percent": 100 * absolute_error / actual_sum if actual_sum else None,
    }


def _add_group_sums(store, keys, actual, model_pred, baseline_pred):
    frame = pd.DataFrame({
        "key": keys,
        "actual": actual,
        "model": model_pred,
        "baseline": baseline_pred,
    })
    for key, group in frame.groupby("key", sort=True, dropna=False):
        entry = store.setdefault(key, {name: [0, 0.0, 0.0, 0.0] for name in ("lightgbm", "168_hour_baseline")})
        for name, column in (("lightgbm", "model"), ("168_hour_baseline", "baseline")):
            actual_values = group.actual.to_numpy(dtype=float)
            predicted = group[column].to_numpy(dtype=float)
            valid = np.isfinite(actual_values) & np.isfinite(predicted)
            errors = predicted[valid] - actual_values[valid]
            entry[name][0] += int(valid.sum())
            entry[name][1] += float(np.abs(errors).sum())
            entry[name][2] += float(np.square(errors).sum())
            entry[name][3] += float(np.abs(actual_values[valid]).sum())


def _finalize(sums):
    n, abs_error, square_error, actual_abs = sums
    return {"n": n, "mae": abs_error / n if n else None,
            "rmse": math.sqrt(square_error / n) if n else None,
            "wape_percent": 100 * abs_error / actual_abs if actual_abs else None}


def _group_metrics(store, group_name):
    rows = []
    for key, models in sorted(store.items()):
        row = {group_name: int(key)}
        row.update({model: _finalize(sums) for model, sums in models.items()})
        rows.append(row)
    return rows


def evaluate_final_test(feature_dir=None, model_path=None, output_dir=None):
    """Score all 2022 hourly-zone targets; performs no fitting or tuning."""
    import lightgbm as lgb

    feature_dir = Path(feature_dir) if feature_dir else FEATURE_DIR
    model_path = Path(model_path) if model_path else MODEL_PATH
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    if not model_path.is_file() or not model_path.stat().st_size:
        raise FileNotFoundError(f"Updated model is missing or empty: {model_path}")
    model = lgb.Booster(model_file=str(model_path))
    overall = {name: [0, 0.0, 0.0, 0.0] for name in ("lightgbm", "168_hour_baseline")}
    horizon_sums, hour_sums = {}, {}
    total_rows = 0

    for month in range(1, 13):
        current_path = _monthly_path(feature_dir, YEAR, month)
        if not current_path.is_file() or not current_path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty 2022 feature partition: {current_path}")
        month_frame = pd.read_parquet(current_path, columns=FEATURE_COLUMNS)
        # Only the preceding month’s final hour is needed for Jan 1 origin joins.
        prior_year, prior_month = (YEAR - 1, 12) if month == 1 else (YEAR, month - 1)
        prior_path = _monthly_path(feature_dir, prior_year, prior_month)
        if not prior_path.is_file() or not prior_path.stat().st_size:
            raise FileNotFoundError(f"Missing boundary feature partition: {prior_path}")
        prior_frame = pd.read_parquet(prior_path, columns=FEATURE_COLUMNS)
        prior_frame["pickup_hour"] = pd.to_datetime(prior_frame.pickup_hour)
        boundary = prior_frame.loc[prior_frame.pickup_hour == prior_frame.pickup_hour.max()].copy()
        del prior_frame

        samples = build_direct_horizon_samples(month_frame, history=boundary)
        del month_frame, boundary
        if samples.pickup_hour.dt.year.ne(YEAR).any() or samples.pickup_hour.dt.month.ne(month).any():
            raise ValueError(f"Rows do not match requested 2022 month {month:02d}")
        actual = pd.to_numeric(samples.target, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        prediction = predict_nonnegative(model, samples)
        baseline = pd.to_numeric(samples.target_lag_168h, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        total_rows += len(samples)

        for name, pred in (("lightgbm", prediction), ("168_hour_baseline", baseline)):
            m = metric_summary(actual, pred)
            # Store sums so overall metrics are weighted by valid observation count.
            valid = np.isfinite(actual) & np.isfinite(pred)
            errors = pred[valid] - actual[valid]
            overall[name][0] += int(valid.sum())
            overall[name][1] += float(np.abs(errors).sum())
            overall[name][2] += float(np.square(errors).sum())
            overall[name][3] += float(np.abs(actual[valid]).sum())

        _add_group_sums(horizon_sums, samples.horizon.to_numpy(), actual, prediction, baseline)
        _add_group_sums(hour_sums, samples.pickup_hour.dt.hour.to_numpy(), actual, prediction, baseline)
        logging.info("Evaluated 2022-%02d: %d rows", month, len(samples))
        del samples, actual, prediction, baseline

    result = {
        "period": "2022-01 through 2022-12",
        "target": "pickup_count",
        "model": str(model_path),
        "rows_scored": total_rows,
        "model_retrained_or_tuned_on_test": False,
        "overall": {name: _finalize(sums) for name, sums in overall.items()},
        "by_horizon": _group_metrics(horizon_sums, "horizon"),
        "by_hour": _group_metrics(hour_sums, "hour"),
    }
    if total_rows != 2_321_400:
        raise ValueError(f"Expected 2,321,400 2022 hourly-zone rows, found {total_rows:,}")

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "lightgbm_final_test_2022.json"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    horizon_path = output_dir / "lightgbm_final_test_by_horizon_2022.csv"
    hour_path = output_dir / "lightgbm_final_test_by_hour_2022.csv"
    pd.DataFrame(result["by_horizon"]).to_csv(horizon_path, index=False)
    pd.DataFrame(result["by_hour"]).to_csv(hour_path, index=False)
    report_path = output_dir / "lightgbm_final_test_report_2022.md"
    lines = [
        "# CabCast final test evaluation (2022)", "",
        "The saved LightGBM model was scored without retraining or tuning. The 2022 feature partitions were used only for final evaluation; the 2021 validation artifacts remain unchanged.", "",
        f"- Rows scored: {total_rows:,}",
        "- Prediction: updated LightGBM model with nonnegative predictions",
        "- Baseline: target-aligned 168-hour lag (`lag_168h`)", "",
        "## Overall metrics", "",
        "| Model | MAE | RMSE | WAPE | Valid rows |", "|---|---:|---:|---:|---:|",
    ]
    for model_name, title in (("lightgbm", "LightGBM"), ("168_hour_baseline", "168-hour baseline")):
        metric = result["overall"][model_name]
        lines.append(f"| {title} | {metric['mae']:.4f} | {metric['rmse']:.4f} | {metric['wape_percent']:.2f}% | {metric['n']:,} |")
    lines += ["", "## Metrics by forecast horizon", "", "| Horizon | Model MAE | Baseline MAE | Model RMSE | Baseline RMSE | Model WAPE | Baseline WAPE |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["by_horizon"]:
        a, b = row["lightgbm"], row["168_hour_baseline"]
        lines.append(f"| {row['horizon']} | {a['mae']:.4f} | {b['mae']:.4f} | {a['rmse']:.4f} | {b['rmse']:.4f} | {a['wape_percent']:.2f}% | {b['wape_percent']:.2f}% |")
    lines += ["", "## Metrics by target hour", "", "| Hour | Model MAE | Baseline MAE | Model RMSE | Baseline RMSE | Model WAPE | Baseline WAPE |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["by_hour"]:
        a, b = row["lightgbm"], row["168_hour_baseline"]
        lines.append(f"| {row['hour']:02d}:00 | {a['mae']:.4f} | {b['mae']:.4f} | {a['rmse']:.4f} | {b['rmse']:.4f} | {a['wape_percent']:.2f}% | {b['wape_percent']:.2f}% |")
    lines += ["", "Detailed results are in `lightgbm_final_test_2022.json`, `lightgbm_final_test_by_horizon_2022.csv`, and `lightgbm_final_test_by_hour_2022.csv`.", ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logging.info("Final 2022 evaluation completed: %s", result["overall"])
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(evaluate_final_test(), indent=2))
