# LightGBM direct 24-hour demand model

## Evaluation protocol

A single model predicts horizons 1–24 from daily midnight origins. Predictors use origin-time demand history and known target-time calendar fields. Training uses 2019–2020, validation uses 2021, and the final chronological test uses 2022 only. Training and validation origins are sampled every third day; all 2022 hourly targets are scored.

## Untouched 2022 test metrics

| Model | Evaluated rows | Excluded | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|---:|
| LightGBM | 2,321,400 | 0 | 4.188 | 14.815 | 26.10% |
| 168-hour baseline | 2,321,400 | 0 | 3.534 | 12.865 | 22.03% |

The 168-hour baseline outperformed LightGBM on all three overall test metrics.

Validation MAE: 3.282; RMSE: 11.817; WAPE: 26.68%.

Per-hour and per-zone comparisons are in the accompanying CSV files.
