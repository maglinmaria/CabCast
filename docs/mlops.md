# CabCast MLOps: tracking, loading, and forecasting

This page describes the checked-in MLflow and forecasting implementation. It covers the existing registered model and saved evaluation; it does not describe a model retraining or deployment process.

## MLflow tracking architecture

`src/models/train.py` sets the MLflow tracking URI to `sqlite:///<CABCAST_BASE_DIR>/output/mlflow.db` and uses the experiment **`CabCast_Demand_Forecasting`**. `CABCAST_BASE_DIR` defaults to the repository root. The SQLite database stores experiment, run, and Model Registry metadata. Run artifacts and the packaged model are stored in the local `mlruns` file store (experiment ID `1`). This is a local project setup; it is not a remote tracking or artifact service.

The training run `93ab2e0a522949c892af67ebf8315098` records the 2021 validation for the daily-origin model trained on 2019–2020. The registration script `src/models/register_model.py` creates a separate run in the same experiment, records the final 2022 metrics and provenance, and packages the existing saved Booster using MLflow's LightGBM flavor.

## Registered model and version

The registered model is **`CabCast_Demand_Forecaster`**, version **1**. It is `READY` in the local registry. Version 1 was logged by registration run `0d243674a762483096f3a4274a7bf491` and records source training run `93ab2e0a522949c892af67ebf8315098` in its metadata. The final 2022 evaluation JSON and Markdown report are logged as provenance artifacts on the registration run.

Use the versioned Registry URI:

```text
models:/CabCast_Demand_Forecaster/1
```

`src/models/model_loader.py` resolves this URI with `mlflow.lightgbm.load_model`. Its tracking URI defaults to the project SQLite database; `MLFLOW_TRACKING_URI` can override that value. `CABCAST_BASE_DIR` also controls the default path to the taxi zone lookup.

The logged model environment records these package versions: MLflow 3.18.0, LightGBM 4.7.0, NumPy 2.5.5, and pandas 2.3.3. `load_model` loads into the active Python environment; it does not create or activate a separate environment. Install compatible dependencies before loading. The project-level `requirements.txt` specifies version ranges, while the packaged model's `requirements.txt` pins the versions above.

## Model input contract

`src/models/train.py` defines the model feature names and order. `model_loader.validate_feature_data` requires this exact ordered set:

1. `pickup_zone_id`
2. `horizon`
3. `target_day_of_week`
4. `target_month`
5. `target_is_weekend`
6. `target_is_holiday`
7. `target_lag_168h`
8. `origin_pickup_count`
9. `origin_lag_1h`
10. `origin_lag_24h`
11. `origin_lag_168h`
12. `origin_rolling_24h_mean`
13. `origin_rolling_168h_mean`

The loader checks integer dtypes for zone, horizon, weekday, and month; boolean dtypes for weekend and holiday; and numeric dtypes for demand history features. Horizons must be 1–24, weekdays 0–6, and months 1–12. The weekend flag must agree with the weekday. Zone IDs must be integer IDs from the TLC `LocationID` lookup at `data/bronze/reference/taxi_zone_lookup.csv`.

Nulls are rejected in zone and calendar fields. The history-dependent features may contain NaN because the training feature pipeline can produce missing lags at the start of available history and LightGBM handles missing values. Infinity and negative demand-feature values are rejected. The prediction wrapper clips raw LightGBM predictions at zero and rejects non-finite results.

There is no MLflow model signature. The registered model input does not include a target timestamp, so the generic model loader cannot independently check that the supplied calendar and holiday fields match a particular date. The forecasting service constructs those fields from the requested target hours using the existing holiday feature logic.

## Forecasting workflow

Use `src/models/forecast_service.py`'s `forecast_next_24_hours(origin_timestamp, zone_ids, ...)`. If no model bundle is passed, it loads Registry version 1 through `load_registered_model`. A previously loaded bundle can be passed to reuse the model during a long-running process.

The FastAPI routes and HTTP response/error contract are documented in [api.md](api.md).

The origin must be a timezone-naive timestamp aligned to an exact hour at **23:00**, meaning the prior day's 23:00 bucket has closed. The service returns the next day's 00:00–23:00 forecasts. This preserves the schedule used during training; other origin hours are rejected.

`zone_ids` must be a nonempty sequence of unique integer TLC zone IDs. The service reads the persisted monthly features under `data/features/year=YYYY/month=MM/part-00000.parquet`. It requires a complete **169-hour** hourly-by-zone grid from origin minus 168 hours through the origin for every zone in the model's zone lookup, even when the request asks for only a subset of zones. It uses the observed origin features, historical target-aligned 168-hour lag values, and calendar fields known for the forecast hours. It reuses `build_direct_horizon_samples` from `src/models/train.py` to assemble the model rows.

The service does not fill gaps or use observed demand after the origin. Missing partitions or rows, duplicate zone-hour records, off-hour timestamps, unexpected zone IDs, and invalid historical counts/features raise an `InsufficientHistoryError` with the affected data or partition. Model feature validation runs in `model_loader`; the service validates the final result for missing values, non-finite predictions, negative predictions, and hourly timestamp alignment.

The return value is a pandas DataFrame with one row per forecast hour and requested zone, in timestamp-major order:

| Column | Meaning |
|---|---|
| `forecast_timestamp` | Naive hourly target timestamp |
| `pickup_zone_id` | Requested TLC zone ID |
| `predicted_pickup_count` | Finite, nonnegative predicted pickup count |
| `model_name` | `CabCast_Demand_Forecaster` |
| `model_version` | Registry version, currently `1` |

## Reproduce model loading and a forecast

Run these commands from the repository root in PowerShell. The Python environment must have the model's MLflow and LightGBM dependencies installed and be able to read `output/mlflow.db`, `mlruns`, the zone lookup, and feature partitions.

For a fresh project environment, install the repository dependencies first:

```powershell
python -m pip install -r requirements.txt
```

Load and identify the registered model:

```powershell
.\.venv\Scripts\python.exe -c "from src.models.model_loader import load_registered_model; m=load_registered_model(); print({'uri': m.uri, 'name': m.name, 'version': m.version, 'run_id': m.run_id})"
```

Run a forecast using the latest available repository origin (two zones, 24 hours each):

```powershell
.\.venv\Scripts\python.exe -c "from src.models.forecast_service import forecast_next_24_hours; print(forecast_next_24_hours('2022-12-31 23:00', [132, 161]).head())"
```

This forecast example uses only existing history through the 2022-12-31 23:00 origin; its target timestamps are on 2023-01-01. It does not evaluate those forecasts against future labels.

## Evaluation results

The untouched 2022 test evaluation is recorded in `output/model_evaluation/lightgbm_final_test_report_2022.md` and `output/model_evaluation/lightgbm_final_test_2022.json`. The evaluator states that the saved model was scored without retraining or tuning and that 2022 features were used only for final evaluation. It scored 2,321,400 hourly-zone rows.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| LightGBM | 3.2388 | 11.4531 | 20.18% |
| 168-hour baseline | 3.5343 | 12.8654 | 22.03% |

The values logged on the registration run retain the evaluation JSON's full precision: LightGBM MAE 3.2388276968, RMSE 11.4530612237, and WAPE 20.1836931439%. These test metrics are also in the report artifact; the original validation run is preserved.

## Reproduce forecasting and model tests

From the repository root, run the feature pipeline, training-sample, final-evaluation, loader, registration-metadata, and forecasting-service tests:

```powershell
python -m pytest tests/test_feature_engineering.py tests/test_lightgbm_training.py tests/test_final_evaluate.py tests/test_model_loader.py tests/test_model_registration.py tests/test_forecast_service.py -q
```

The focused test modules exercise the implementation without training a model or creating a Registry version. The registration tests check metadata helpers and mocked model loading; they do not register another model. `test_final_evaluate.py` tests metric calculations and aggregation; it does not rescore the 2022 dataset.

## Limitations

- The repository's `data/features` partitions currently end in **December 2022**. Forecasting requires an origin row and the preceding 168 hours for the complete model zone grid. Origins without that coverage fail; current data cannot support a current-date forecast without new historical features.
- The registered model has no input signature, and the generic feature frame has no target timestamp. The service enforces known dtypes, feature order, ranges, origin schedule, and zone membership, but downstream request serialization and date-to-holiday consistency outside this service are not specified.
- The registry, tracking database, and artifact store are local files. Moving the database or `mlruns` directory requires keeping their configured paths and artifact URIs resolvable.
- The 23:00 origin schedule and timezone-naive timestamps reflect the stored training features. The service does not define a timezone-aware or daylight-saving-time serving contract.

## Confidence-Aware Forecasting (Mondrian CQR)

`src/models/uncertainty.py` implements 80% prediction intervals (`predicted_lower`, `predicted_pickup_count`, `predicted_upper`) using **Mondrian Conformalized Quantile Regression (CQR)** over LightGBM quantile models (`alpha=0.10` and `alpha=0.90`):

- **Training & early stopping**: Quantile boosters train on `2019–2020` (stride 3 days) and early-stop on `2021-01` through `2021-06`.
- **Conformal calibration**: Scale-normalized nonconformity scores are calibrated separately across Low (`<5`), Moderate (`5–25`), and High (`>=25`) demand regimes on `2021-07` through `2021-09` (`2021 Q3`).
- **Out-of-calibration evaluation**: Coverage, mean/median width, and Winkler interval scores are evaluated on `2021-10` through `2021-12` (`2021 Q4`). The untouched 2022 test set is never read during training or calibration (`final_test_accessed: false`).
- **Serving**: `forecast_next_24_hours(..., include_uncertainty=True)` attaches calibrated bounds bracketed around the Champion point forecast (`0 <= lower <= expected <= upper`).

## Champion–Challenger Model Management

`src/models/champion_challenger.py` and `src/models/model_loader.py` extend MLflow Registry governance (`CabCast_Demand_Forecaster`):

- **Champion resolution**: `model_loader.load_registered_model()` resolves the MLflow `"champion"` alias (defaulting safely to version `1` when unset).
- **Same-dataset evaluation**: `evaluate_candidate_against_champion()` and `train_and_evaluate_challenger()` score both the active Champion and Challenger on the exact same `2021` chronological validation rows using MAE, RMSE, and WAPE, reporting per-metric `IMPROVED` / `REGRESSED` / `UNCHANGED` outcomes and per-horizon curves.
- **Explicit human approval**: Candidates never replace the Champion automatically. `promote_challenger_to_champion()` requires `approved=True`, reviewer identity, rationale, and a passing validation gate (`<= 1.00%` relative regression per metric and `>= 0.50%` improvement on at least one metric). All evaluations, promotions, and rejections are appended to `output/model_evaluation/governance/promotion_decisions.jsonl` and prior MLflow Registry versions are preserved.
