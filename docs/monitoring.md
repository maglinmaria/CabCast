# Monitoring foundation

`src.monitoring` exposes independently callable batch data-quality, drift,
prediction-recording, and controlled-retraining functions. The existing Airflow
DAG (`dags/cabcast_tlc_ingestion.py`) only runs ingestion through feature
engineering; it does not schedule monitoring. FastAPI and the forecast service
also do not call monitoring. This separation is deliberate: a future workflow
can invoke the same functions without placing monitoring side effects inside
forecast execution.

## Setup and report envelope

From the repository root, install the project requirements in the project
environment:

```powershell
python -m pip install -r requirements.txt
```

The commands below use the repository virtual environment. Set
`CABCAST_BASE_DIR` when the project data/output root differs from the repository
root. Monitoring reports share UTC `monitoring_timestamp` and
`monitoring_run_timestamp`, a unique `monitoring_run_id`, `monitoring_type`,
`scope`, `real_time_monitoring: false`, and provenance fields where relevant.
Quality and prediction-record reports use `status`; drift reports also provide
`drift_status`; retraining reports use `status` and `decision` (`ACCEPTED`,
`REJECTED`, or `FAILED`). Reports are JSON and returned by the Python functions.

## Feature data quality

Call `monitor_feature_dataset()` to scan the monthly Parquet feature partitions
under `data/features`. The report checks the engineered columns defined by
`src.processing.feature_engineering.FEATURE_COLUMNS`, required-value nulls,
hourly timestamps, taxi zone IDs from the TLC lookup, duplicate zone-hour keys,
the complete hourly-by-zone grid, and finite nonnegative `pickup_count` values.
Null lag and rolling values are warnings because the feature pipeline
intentionally retains unavailable history at the beginning of a zone's history.

The JSON report is written under `output/monitoring/data_quality/` and returned
to the caller. It includes a UTC monitoring timestamp, an overall `PASS`,
`WARN`, or `FAIL`, and per-partition checks. Supply `expected_periods` to check
for missing leading or trailing months; otherwise coverage is inferred between
the first and last discovered partitions.

Run it from the CLI, optionally passing expected months to detect missing
partitions at the boundaries:

```powershell
.\.venv\Scripts\python.exe -m src.monitoring data-quality
.\.venv\Scripts\python.exe -m src.monitoring data-quality --expected-period 2022-01 --expected-period 2022-12
```

The second command checks the two specified periods. To check every expected
month in a larger range, pass each month with a repeated `--expected-period`
option or rely on the discovered first-to-last range for interior gaps.

## Forecast prediction records

Call `monitor_forecast_predictions(frame)` with the forecast service's DataFrame
columns: `forecast_timestamp`, `pickup_zone_id`, `predicted_pickup_count`,
`model_name`, and `model_version`. Valid batches are saved as Parquet under
`output/monitoring/prediction_records/`; a JSON status report is always written
under `output/monitoring/prediction_reports/`. Invalid batches receive a `FAIL`
report and are not persisted as prediction records. Each stored record includes
the monitoring run timestamp.

Both functions accept an alternate output directory and a run timestamp for
scheduled workflows and deterministic tests. They report batch observations;
they do not collect streaming events or establish live monitoring.

The standalone CLI accepts forecast-service output as a Parquet file with the
five columns above:

```powershell
.\.venv\Scripts\python.exe -m src.monitoring log-predictions --input .\output\forecast_batch.parquet
```

## Historical scope

The checked-in feature data covers 2019 through December 2022. Running the
feature monitor against it is a historical data-quality demonstration. It does
not measure current data freshness or current real-world demand. Prediction
records exist only after a caller supplies actual model forecast results; this
package does not fabricate forecasts or run the forecasting service itself.

## Batch drift detection

`detect_data_drift(reference, comparison)` compares the engineered feature
distributions from two caller-supplied batches. By default it checks `pickup_count`,
zone/calendar fields, historical lags, and rolling averages from the existing
feature contract; `pickup_hour` is used for period reporting, not as a predictor
distribution. `detect_prediction_drift(reference, comparison)` compares the
`predicted_pickup_count` distributions from two prediction batches. Both return
a structured report and write JSON under `output/monitoring/drift/` by default.
Pass `report_dir=None` to return without writing a report.

Example commands compare existing feature partitions and already logged
prediction batches:

```powershell
.\.venv\Scripts\python.exe -m src.monitoring data-drift --reference .\data\features\year=2022\month=01\part-00000.parquet --comparison .\data\features\year=2022\month=11\part-00000.parquet
.\.venv\Scripts\python.exe -m src.monitoring prediction-drift --reference .\output\monitoring\prediction_records\predictions_<reference-run-id>.parquet --comparison .\output\monitoring\prediction_records\predictions_<comparison-run-id>.parquet
```

Numeric distributions use Population Stability Index (PSI) with up to ten bins
defined by reference quantiles. Categorical distributions (zone IDs and calendar
fields) use total variation distance (TVD), in the range 0 to 1. Scores below
0.10 are `STABLE`; scores from 0.10 up to (but not including) 0.20 are `WARN`;
scores at or above 0.20 are `DRIFT`. A feature needs at least 20 non-null values
in each batch; missing columns, empty inputs, or smaller samples are reported as
`INSUFFICIENT_DATA`, not as stable. These are operational alert thresholds, not
validated CabCast performance limits. PSI and TVD indicate distribution change;
neither confirms forecasting error or degradation. Confirm impact with target
labels and evaluation metrics when those outcomes become available. Drift does
not trigger model promotion or registration.

Historical demonstrations can compare existing monthly feature partitions or
prediction records from two periods. The repository currently contains
historical feature data only through December 2022; no live batches are created
or implied by these functions.

## Controlled candidate retraining

Candidate retraining is an explicit manual operation, separate from drift
detection and forecasting. From the repository root, run in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.monitoring.retraining
```

This trains and compares a candidate but does not register it. Registration
requires both passing the validation gate and an explicit approval flag:

```powershell
.\.venv\Scripts\python.exe -m src.monitoring.retraining --approve
```

The workflow reuses `src.models.train.run_training()`: 2019–2020 are training
years (every-third-day origins), and the complete 2021 feature year is the
validation period. It compares the candidate with registered version 1 on the
same 2021 rows using MAE, RMSE, and WAPE. The 2022 final holdout is not read.
Candidate model files and training artifacts are written to a unique directory
under `output/candidate_models/`; comparison reports go to
`output/model_evaluation/retraining/`. Training parameters, candidate model
artifacts, candidate/incumbent validation metrics, the comparison run, and the
completed decision report are logged in the existing MLflow experiment
`CabCast_Demand_Forecasting` using the configured tracking database
(`output/mlflow.db` by default). Reports record the incumbent model name,
version, registry URI and run provenance, plus candidate training/comparison
run IDs and (after approved registration) the new version URI.

The default acceptance gate requires equal nonempty validation row counts, no
more than a 1.00% relative regression on each of MAE, RMSE, and WAPE, and at
least a 0.50% improvement on one or more of those metrics. These are explicit
operational criteria, not statistically calibrated guarantees. A failed or
unapproved candidate remains an artifact only. Even with `--approve`, a passing
candidate creates a new Registry version; the workflow does not change aliases,
stages, or the existing version. Confirm comparison validity and review the
generated report before providing approval.

The workflow requires the full 2019–2021 feature data and an available
registered version 1 for the baseline comparison. Missing data or model access
prevents a reliable comparison; it does not fall back to the 2022 holdout or
fabricated values.

Neither drift detection nor any other monitoring command invokes this
retraining command. It must be started manually. The CLI's `--approve` flag is
the explicit registration approval; calling the Python function requires
`run_controlled_retraining(approved=True)`. Tests use mocks for both the training
and registration boundaries. No automatic registry promotion is implemented.

## Data Quality Guard & Quarantine

`src/monitoring/quarantine.py` extends ingestion (`src/ingestion/tlc_ingestion.py`), Silver transformation (`src/processing/silver_transform.py`), and the monitoring CLI (`python -m src.monitoring data-guard`) with non-destructive validation and quarantine:

- **Source preservation**: Original source files are strictly read-only and never modified or deleted.
- **File-level quarantine**: Empty files, invalid Parquet headers, unreadable files, and missing required schemas are copied byte-for-byte into `data/quarantine/files/` with SHA-256 provenance and `QUARANTINED_FILE` audit JSON under `data/quarantine/history/`.
- **Record-level quarantine**: Invalid timestamps, non-positive or >24h trip durations, out-of-period timestamps, unknown or out-of-range TLC zone IDs, invalid passenger counts, negative/non-finite numeric fields, and duplicate records are separated from accepted rows and persisted with `source_row_index`, `quarantined_at`, `source_file`, and `rejection_reasons` under `data/quarantine/records/`.

Run the guard from the CLI:

```powershell
.\.venv\Scripts\python.exe -m src.monitoring data-guard --input .\data\features\year=2022\month=12\part-00000.parquet --layer feature_partition --expected-period 2022-12
```
