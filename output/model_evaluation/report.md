# Baseline model evaluation

## Protocol

The prediction is the same taxi zone's pickup count 168 hours earlier. Evaluation uses the untouched chronological 2022 test period; feature rows from 2019–2021 are not scored. Rows with a null or non-finite actual or lag prediction are excluded. WAPE is reported as a percentage.

- Test period: 2022-01 through 2022-12
- Monthly files read: 12
- Evaluated rows: 2,321,400
- Excluded rows: 0

## Overall metrics

| MAE | RMSE | WAPE |
|---:|---:|---:|
| 3.534 | 12.865 | 22.03% |

## Largest group MAE values

- Forecast hour: 18:00 (MAE 5.479), 17:00 (MAE 5.076), 19:00 (MAE 5.008)
- Taxi zone ID: 132 (MAE 42.847), 237 (MAE 36.339), 161 (MAE 34.141)

Detailed metrics by hour and zone are in `metrics_by_hour.csv` and `metrics_by_zone.csv`.
