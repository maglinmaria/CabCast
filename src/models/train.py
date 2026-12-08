"""Train the daily-origin, 24-hour direct CabCast LightGBM forecaster.

An origin is the last completed hourly bucket (23:00 on the prior date). The
forecast is issued after that bucket closes. Horizons 1..24 target the next
calendar day's 00:00..23:00 buckets. In particular, target_lag_168h is target
demand from 168 hours earlier; it is observable 144..167 hours before issue.
"""
import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(os.environ.get("CABCAST_BASE_DIR", Path(__file__).resolve().parents[2]))
FEATURE_DIR = BASE_DIR / "data" / "features"
MODEL_DIR = BASE_DIR / "output" / "models"
EVALUATION_DIR = BASE_DIR / "output" / "model_evaluation"
EXPERIMENT_NAME = "CabCast_Demand_Forecasting"
TRAIN_YEARS = (2019, 2020)
VALIDATION_YEAR = 2021
FINAL_TEST_YEAR = 2022
ORIGIN_STRIDE_DAYS = 3
MAX_BOOST_ROUNDS = 1000
EARLY_STOPPING_ROUNDS = 75

# Calendar is target-known. Demand predictors are exclusively joined from the
# last completed origin row. `hour` is redundant with horizon under this timing.
MODEL_FEATURES = [
    "pickup_zone_id", "horizon", "target_day_of_week", "target_month",
    "target_is_weekend", "target_is_holiday", "target_lag_168h",
    "origin_pickup_count", "origin_lag_1h", "origin_lag_24h",
    "origin_lag_168h", "origin_rolling_24h_mean", "origin_rolling_168h_mean",
]
FEATURE_COLUMNS = [
    "pickup_hour", "pickup_zone_id", "pickup_count", "day_of_week", "month",
    "is_weekend", "is_holiday", "lag_1h", "lag_24h", "lag_168h",
    "rolling_24h_mean", "rolling_168h_mean",
]
ORIGIN_COLUMNS = ["pickup_zone_id", "pickup_count", "lag_1h", "lag_24h", "lag_168h", "rolling_24h_mean", "rolling_168h_mean"]


def split_for_target_year(year):
    if year in TRAIN_YEARS:
        return "train"
    if year == VALIDATION_YEAR:
        return "validation"
    if year == FINAL_TEST_YEAR:
        return "test"
    raise ValueError(f"Unsupported target year: {year}")


def forecast_timing(target_hours):
    """Return 1..24 target horizons and their prior-day 23:00 origins."""
    target = pd.Series(pd.to_datetime(target_hours))
    horizon = target.dt.hour + 1
    origin = target.dt.normalize() - pd.Timedelta(hours=1)
    return horizon.astype("int8"), origin


def build_direct_horizon_samples(targets, history=None, sample_stride_days=1):
    """Build target rows joined to same-zone predictors at the forecast origin."""
    all_rows = targets.copy()
    all_rows["pickup_hour"] = pd.to_datetime(all_rows["pickup_hour"], errors="raise")
    if not 1 <= int(sample_stride_days):
        raise ValueError("sample_stride_days must be a positive integer")
    targets = all_rows.copy()
    target_date = all_rows.pickup_hour.dt.normalize()
    if sample_stride_days > 1:
        targets = all_rows.loc[(target_date.dt.dayofyear - 1) % sample_stride_days == 0].copy()
    targets["horizon"], targets["origin_hour"] = forecast_timing(targets.pickup_hour)
    targets["target"] = pd.to_numeric(targets["pickup_count"], errors="coerce")
    # Target aligned seasonal value (the baseline): available at every origin.
    targets["target_lag_168h"] = pd.to_numeric(targets["lag_168h"], errors="coerce")
    for target_name, source_name in (("target_day_of_week", "day_of_week"), ("target_month", "month"),
                                     ("target_is_weekend", "is_weekend"), ("target_is_holiday", "is_holiday")):
        targets[target_name] = targets[source_name]

    origin_frames = []
    if history is not None and len(history):
        origin_frames.append(history.copy())
    origin_frames.append(all_rows)
    origin_rows = pd.concat(origin_frames, ignore_index=True)
    origin_rows["pickup_hour"] = pd.to_datetime(origin_rows["pickup_hour"], errors="raise")
    origin_rows = origin_rows[["pickup_hour", "pickup_zone_id"] + [c for c in ORIGIN_COLUMNS if c != "pickup_zone_id"]]
    origin_rows = origin_rows.rename(columns={c: f"origin_{c}" for c in ORIGIN_COLUMNS if c != "pickup_zone_id"})
    origin_rows = origin_rows.rename(columns={"pickup_hour": "origin_hour"})
    origin_rows = origin_rows[["origin_hour", "pickup_zone_id"] + [f"origin_{c}" for c in ORIGIN_COLUMNS if c != "pickup_zone_id"]]
    # Deduplicate overlap between history and target rows, favoring latest copy.
    origin_rows = origin_rows.drop_duplicates(["origin_hour", "pickup_zone_id"], keep="last")
    result = targets.merge(origin_rows, on=["origin_hour", "pickup_zone_id"], how="left", validate="many_to_one")
    return result.sort_values(["pickup_hour", "pickup_zone_id"], kind="stable").reset_index(drop=True)


def predict_nonnegative(model, frame):
    """Poisson predictions are nonnegative; clipping protects against numeric drift."""
    return np.maximum(0.0, np.asarray(model.predict(frame[MODEL_FEATURES]), dtype=float))


def _monthly_path(root, year, month):
    return root / f"year={year}" / f"month={month:02d}" / "part-00000.parquet"


def _read_month(year, month):
    path = _monthly_path(FEATURE_DIR, year, month)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty feature file: {path}")
    return pd.read_parquet(path, columns=FEATURE_COLUMNS)


def _construct_year_samples(year, stride):
    """Stream monthly feature files, retaining only the 23:00 origin rows."""
    rows = []
    for month in range(1, 13):
        month_frame = _read_month(year, month)
        # Keep only the previous month's final completed hour as boundary state.
        if month == 1:
            previous_year, previous_month = year - 1, 12
        else:
            previous_year, previous_month = year, month - 1
        boundary = None
        try:
            previous = _read_month(previous_year, previous_month)
            previous["pickup_hour"] = pd.to_datetime(previous.pickup_hour)
            boundary = previous.loc[previous.pickup_hour == previous.pickup_hour.max()].copy()
            del previous
        except FileNotFoundError:
            # The first available month (2019-01) has no prior-hour feature file.
            pass
        # A monthly file supplies target rows and origin rows. The 23:00 rows
        # are the only origin values needed for that target date.
        samples = build_direct_horizon_samples(month_frame, history=boundary, sample_stride_days=stride)
        rows.append(samples)
        logging.info("Constructed %s-%02d samples: %s rows", year, month, len(samples))
        del month_frame, samples
    return pd.concat(rows, ignore_index=True)


def _metric_sums(actual, predicted):
    valid = np.isfinite(actual) & np.isfinite(predicted)
    error = predicted[valid] - actual[valid]
    return int(valid.sum()), float(np.abs(error).sum()), float(np.square(error).sum()), float(np.abs(actual[valid]).sum())


def _finish_metrics(sums):
    n, absolute, squared, actual_abs = sums
    return {"n": n, "mae": absolute / n if n else None,
            "rmse": math.sqrt(squared / n) if n else None,
            "wape_percent": 100 * absolute / actual_abs if actual_abs else None}


def evaluate_predictions(samples, predictions):
    """Overall and per-horizon model/baseline metrics; null pairs are excluded."""
    actual = pd.to_numeric(samples.target, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    baseline = pd.to_numeric(samples.target_lag_168h, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    model = np.asarray(predictions, dtype=float)
    result = {"overall": {}, "by_horizon": []}
    for name, pred in (("lightgbm", model), ("168_hour_baseline", baseline)):
        result["overall"][name] = _finish_metrics(_metric_sums(actual, pred))
    horizon = samples.horizon.to_numpy()
    for h in range(1, 25):
        mask = horizon == h
        result["by_horizon"].append({"horizon": h,
            **{name: _finish_metrics(_metric_sums(actual[mask], pred[mask]))
               for name, pred in (("lightgbm", model), ("168_hour_baseline", baseline))}})
    return result


def run_training(feature_dir=None, model_dir=None, evaluation_dir=None):
    """Train on 2019-20, early-stop on all 2021, never read 2022 features."""
    import lightgbm as lgb
    import mlflow
    global FEATURE_DIR
    if feature_dir is not None:
        FEATURE_DIR = Path(feature_dir)
    model_dir = Path(model_dir) if model_dir else MODEL_DIR
    evaluation_dir = Path(evaluation_dir) if evaluation_dir else EVALUATION_DIR
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    train_parts = [_construct_year_samples(y, ORIGIN_STRIDE_DAYS) for y in TRAIN_YEARS]
    validation = _construct_year_samples(VALIDATION_YEAR, 1)
    train = pd.concat(train_parts, ignore_index=True)
    del train_parts
    train = train.loc[np.isfinite(pd.to_numeric(train.target, errors="coerce"))].copy()
    validation = validation.loc[np.isfinite(pd.to_numeric(validation.target, errors="coerce"))].copy()
    logging.info("Training rows=%d; full 2021 validation rows=%d", len(train), len(validation))

    train_set = lgb.Dataset(train[MODEL_FEATURES], label=train.target.astype(float), categorical_feature=["pickup_zone_id"], free_raw_data=False)
    valid_set = lgb.Dataset(validation[MODEL_FEATURES], label=validation.target.astype(float), categorical_feature=["pickup_zone_id"], reference=train_set, free_raw_data=False)
    params = {"objective": "poisson", "metric": "mae", "learning_rate": 0.05,
              "num_leaves": 31, "max_depth": -1, "min_data_in_leaf": 100,
              "feature_fraction": 0.9, "verbosity": -1, "seed": 42,
              "num_threads": max(1, (os.cpu_count() or 2) - 1)}

    mlflow.set_tracking_uri(f"sqlite:///{(BASE_DIR / 'output' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="daily_origin_weekly_lag_2021_validation") as run:
        booster = lgb.train(params, train_set, num_boost_round=MAX_BOOST_ROUNDS,
            valid_sets=[valid_set], valid_names=["validation_2021"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS), lgb.log_evaluation(50)])
        raw_pred = booster.predict(validation[MODEL_FEATURES], num_iteration=booster.best_iteration)
        predictions = np.maximum(0.0, raw_pred)
        metrics = evaluate_predictions(validation, predictions)
        model_dir.mkdir(parents=True, exist_ok=True)
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "lightgbm_demand_model.txt"
        booster.save_model(str(model_path))
        importance = pd.DataFrame({"feature": MODEL_FEATURES,
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split")}).sort_values("gain", ascending=False)
        importance.to_csv(model_dir / "lightgbm_feature_importance.csv", index=False)
        by_horizon = pd.DataFrame([{"horizon": row["horizon"], **{f"{model}_{metric}": value
            for model in ("lightgbm", "168_hour_baseline") for metric, value in row[model].items() if metric != "n"}}
            for row in metrics["by_horizon"]])
        by_horizon.to_csv(evaluation_dir / "lightgbm_validation_by_horizon_2021.csv", index=False)
        report_json = {"protocol": {"train_years": list(TRAIN_YEARS), "validation_year": VALIDATION_YEAR,
            "final_test_year": FINAL_TEST_YEAR, "final_test_accessed": False,
            "origin": "last completed hour, 23:00 local time; issued after close",
            "horizons": "1..24 target following day's 00:00..23:00",
            "training_origin_stride_days": ORIGIN_STRIDE_DAYS,
            "weekly_lag": "target demand at t-168h; available 144..167 hours before origin",
            "nonnegative": "LightGBM Poisson objective plus inference clipping at zero",
            "best_iteration": booster.best_iteration, "train_rows": len(train), "validation_rows": len(validation)},
            "metrics": metrics, "feature_importance": importance.to_dict(orient="records")}
        json_path = evaluation_dir / "lightgbm_validation_2021.json"
        json_path.write_text(json.dumps(report_json, indent=2, allow_nan=False), encoding="utf-8")
        report_path = evaluation_dir / "lightgbm_validation_report_2021.md"
        lm, bm = metrics["overall"]["lightgbm"], metrics["overall"]["168_hour_baseline"]
        lines = ["# LightGBM validation report (2021)", "", "## Protocol", "",
            "Forecast origin is the prior day's last completed 23:00 demand hour; forecasts issue after it closes. Horizons 1–24 predict the following day's 00:00–23:00 hours.",
            "The model uses a target-aligned 168-hour lag, observable before every forecast origin. LightGBM uses a Poisson objective and predictions are clipped at zero.",
            "Training uses 2019–2020 with every-third-day origins; validation scores the complete 2021 hourly-zone grid. 2022 feature files were not read.", "",
            f"Training rows: {len(train):,}; 2021 validation rows: {len(validation):,}; best iteration: {booster.best_iteration}.", "",
            "## Overall metrics", "", "| Model | MAE | RMSE | WAPE |", "|---|---:|---:|---:|"]
        for name, title in (("lightgbm", "LightGBM"), ("168_hour_baseline", "168-hour baseline")):
            m = metrics["overall"][name]
            lines.append(f"| {title} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['wape_percent']:.2f}% |")
        lines += ["", "## Metrics by forecast horizon", "", "| Horizon | Model MAE | Baseline MAE | Model RMSE | Baseline RMSE | Model WAPE | Baseline WAPE |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for row in metrics["by_horizon"]:
            a, b = row["lightgbm"], row["168_hour_baseline"]
            lines.append(f"| {row['horizon']} | {a['mae']:.4f} | {b['mae']:.4f} | {a['rmse']:.4f} | {b['rmse']:.4f} | {a['wape_percent']:.2f}% | {b['wape_percent']:.2f}% |")
        lines += ["", "Full metrics and feature importance are in `lightgbm_validation_2021.json`; detailed horizon values are in `lightgbm_validation_by_horizon_2021.csv`.", ""]
        report_path.write_text("\n".join(lines), encoding="utf-8")

        mlflow.log_params({**params, "train_years": "2019,2020", "validation_year": 2021,
            "origin_stride_days": ORIGIN_STRIDE_DAYS, "forecast_horizons": "1-24",
            "weekly_lag": "target_lag_168h", "nonnegative_method": "poisson_and_clip",
            "max_boost_rounds": MAX_BOOST_ROUNDS})
        mlflow.log_metrics({f"validation_2021_{model}_{metric}": value for model, values in metrics["overall"].items()
            for metric, value in values.items() if value is not None and metric != "n"})
        mlflow.log_metric("best_iteration", booster.best_iteration)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(model_dir / "lightgbm_feature_importance.csv"), artifact_path="reports")
        mlflow.log_artifact(str(json_path), artifact_path="reports")
        mlflow.log_artifact(str(report_path), artifact_path="reports")
        mlflow.log_artifact(str(evaluation_dir / "lightgbm_validation_by_horizon_2021.csv"), artifact_path="reports")
        logging.info("Completed MLflow run %s with validation metrics %s", run.info.run_id, metrics["overall"])
    return {"run_id": run.info.run_id, "metrics": metrics, "model_path": str(model_path), "report_path": str(report_path)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run_training(), indent=2))
