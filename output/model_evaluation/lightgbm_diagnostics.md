# LightGBM baseline diagnostic

## Scope

This diagnosis uses the saved LightGBM model and 2019–2021 feature data only. The 2022 files were not opened or used to choose recommendations. The MLflow run inspected was `870c45d6fdf44f03add883bbd034b45f` in `CabCast_Demand_Forecasting`.

## 2021 validation comparison

The run's validation set uses the training code's every-third-day origin sample (775,920 rows). I also scored every hourly-zone target in 2021 (2,321,400 rows) with the saved model and the same direct-horizon construction. Both comparisons exclude no rows.

| 2021 validation set | Predictor | MAE | RMSE | WAPE |
|---|---|---:|---:|---:|
| Sampled, as logged in MLflow | LightGBM | 3.282 | 11.817 | 26.68% |
| Sampled, as logged in MLflow | 168-hour baseline | 2.646 | 9.429 | 21.51% |
| Full 2021 hourly grid | LightGBM | 3.296 | 11.914 | 26.79% |
| Full 2021 hourly grid | 168-hour baseline | 2.684 | 9.722 | 21.81% |

The sampled and full-year results are close, so the sampling pattern does not explain the overall gap. The baseline has lower MAE for **all 24 horizons** on the 2021 sampled validation set. Each horizon has 32,330 sampled rows; the sample table below matches the MLflow validation split. WAPE is high at low-demand hours because its denominator is small.

| Horizon | Model MAE | Baseline MAE | Model RMSE | Baseline RMSE | Model WAPE | Baseline WAPE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.778 | 1.572 | 9.136 | 6.893 | 42.56% | 37.63% |
| 2 | 1.474 | 1.124 | 8.067 | 5.505 | 54.12% | 41.28% |
| 3 | 1.302 | 0.788 | 6.604 | 3.988 | 75.89% | 45.91% |
| 4 | 1.018 | 0.582 | 3.637 | 2.219 | 90.12% | 51.52% |
| 5 | 1.393 | 0.704 | 4.657 | 2.330 | 91.16% | 46.05% |
| 6 | 3.014 | 1.308 | 10.876 | 4.556 | 68.40% | 29.68% |
| 7 | 3.748 | 2.155 | 12.190 | 7.562 | 45.39% | 26.10% |
| 8 | 4.144 | 2.805 | 12.932 | 9.976 | 35.70% | 24.16% |
| 9 | 3.785 | 2.839 | 11.604 | 9.341 | 28.35% | 21.26% |
| 10 | 3.292 | 2.924 | 10.361 | 9.312 | 21.93% | 19.48% |
| 11 | 3.145 | 3.043 | 10.127 | 9.460 | 19.17% | 18.55% |
| 12 | 3.516 | 3.205 | 11.469 | 9.844 | 19.49% | 17.76% |
| 13 | 3.598 | 3.201 | 11.660 | 9.690 | 19.45% | 17.31% |
| 14 | 4.145 | 3.536 | 14.241 | 11.015 | 20.79% | 17.74% |
| 15 | 4.472 | 3.649 | 15.523 | 11.621 | 22.00% | 17.95% |
| 16 | 4.268 | 3.538 | 14.490 | 10.909 | 21.62% | 17.92% |
| 17 | 4.542 | 3.846 | 15.893 | 12.309 | 21.68% | 18.36% |
| 18 | 4.813 | 4.111 | 16.149 | 13.409 | 22.53% | 19.25% |
| 19 | 3.997 | 3.755 | 12.907 | 12.409 | 21.43% | 20.13% |
| 20 | 3.447 | 3.331 | 11.145 | 10.856 | 22.65% | 21.89% |
| 21 | 3.670 | 3.265 | 12.281 | 11.180 | 26.68% | 23.74% |
| 22 | 3.750 | 3.215 | 12.870 | 11.263 | 30.56% | 26.20% |
| 23 | 3.462 | 2.780 | 12.409 | 9.825 | 36.00% | 28.90% |
| 24 | 2.996 | 2.236 | 12.240 | 8.433 | 45.77% | 34.16% |

## Construction and leakage checks

- For a target row at `t`, the builder sets `horizon` to 1–23 from the target hour, or 24 for the 00:00 row, then joins same-zone origin features at exactly `t - horizon`. This yields one daily 00:00-row origin and target horizons 1 through 24. The forecast target construction is internally consistent for that daily-origin schedule.
- I spot-checked a 2021 target at 08:00: horizon 8 joined to the same zone at 00:00. `origin_pickup_count`, all three origin lags, and both rolling means matched the stored feature values at 00:00.
- Feature engineering creates lags with per-zone `shift()` and rolling means from `shift(1).rolling(...)`. The direct-sample join uses only the earlier origin row. Target-time hour, weekday, month, weekend, and holiday fields are known calendar values. `baseline_prediction` is retained for comparison but is not in `MODEL_FEATURES`.
- No future demand value was found in the model inputs. There is a timing ambiguity: `origin_pickup_count` is the demand for the origin's 00:00 bucket. It is valid only if the forecast is issued after that hourly bucket has been observed. If “midnight origin” means a forecast issued at the start of the 00:00 bucket, this predictor is not yet available and is a one-hour timing leak. The intended issue time should be documented before deployment.

## Sampling and feature behavior

- `ORIGIN_STRIDE_DAYS=3` selects 122 of 365 days in 2021 and 244 of 731 days in 2019–2020. Each selected origin contributes all 24 horizons. This leaves two-day gaps between training origins, but the selected weekdays are nearly balanced (34–36 selected days per weekday across 2019–2020; 17–18 in 2021). Each month has 9–11 selected origins. The full-2021 comparison above remains close to the sampled score, so sampling is not the main cause; fixed day-of-year residues can still underrepresent particular dates and events.
- The feature importance report ranks `pickup_zone_id` first (gain 23.58M), `origin_rolling_168h_mean` second (11.01M), then `origin_rolling_24h_mean` (3.56M). `origin_lag_168h` contributes only 0.022M gain. `hour` and `horizon` encode the same information under this schedule (`hour == horizon` for 1–23 and both identify 00/24), so their importance is split across redundant columns.
- In full 2021 validation, 67.5% of targets are zero. The model is better than the baseline on zero targets (MAE 0.084 vs 0.132), but worse in every positive-demand band: MAE 1.613 vs 1.383 for counts 1–4; 4.434 vs 3.542 for 5–9; 7.967 vs 6.186 for 10–24; and 22.068 vs 17.634 for 25+. This indicates the baseline's weekly seasonal signal is more useful for nonzero demand.
- The unconstrained regressor predicts negative counts for 688,853 of 2,321,400 full-2021 rows (29.7%); 645,653 of those are zero-demand targets. Negative predictions are invalid for pickup counts.
- Training uses 600 boosting rounds and the MLflow run's best iteration is 600; 2021 validation L1 was still improving at the cap. This may leave some model capacity unused, but the seasonal feature gap is a more direct explanation for the consistent baseline advantage.
- The training window includes the 2020 COVID demand collapse while validation is 2021 recovery. The EDA shows April 2020 demand was 97.1% below April 2019, so a distribution shift between training years and validation is also plausible.

## Likely causes and recommended follow-up

1. The model does not receive the prediction the baseline uses. `baseline_prediction` is the target row's `lag_168h`, but it is excluded from `MODEL_FEATURES`. Add the target-aligned weekly lag as an input in a later change; it is known before all horizons 1–24. Compare a model-plus-seasonal-lag approach against the baseline on 2021.
2. The model overrelies on zone identity and smoothed rolling averages, while the exact target-aligned weekly lag has no feature importance because it is absent. Test the weekly-lag input and a simple residual/blended model before more tuning.
3. Enforce nonnegative predictions at inference and measure the change on 2021 validation. Consider a count-appropriate objective only after adding the strong seasonal predictor.
4. Keep the daily-origin schedule if that is the product contract. If forecasts should be refreshed at other hours, construct matching origin-time samples and use a nonredundant horizon/calendar encoding.
5. The every-third-day sample is not the primary failure, but compare it with all days or a representative stratified sample on 2021 before settling the training sample policy. Increase the boosting-round cap only if the 2021 validation curve continues to improve.

No model, feature, or layer data was changed for this diagnosis.
