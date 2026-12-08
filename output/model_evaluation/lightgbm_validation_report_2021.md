# LightGBM validation report (2021)

## Protocol

Forecast origin is the prior day's last completed 23:00 demand hour; forecasts issue after it closes. Horizons 1–24 predict the following day's 00:00–23:00 hours.
The model uses a target-aligned 168-hour lag, observable before every forecast origin. LightGBM uses a Poisson objective and predictions are clipped at zero.
Training uses 2019–2020 with every-third-day origins; validation scores the complete 2021 hourly-zone grid. 2022 feature files were not read.

Training rows: 1,551,840; 2021 validation rows: 2,321,400; best iteration: 1000.

## Overall metrics

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| LightGBM | 2.4841 | 8.5142 | 20.19% |
| 168-hour baseline | 2.6835 | 9.7217 | 21.81% |

## Metrics by forecast horizon

| Horizon | Model MAE | Baseline MAE | Model RMSE | Baseline RMSE | Model WAPE | Baseline WAPE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.7993 | 2.1854 | 6.5907 | 8.3180 | 27.35% | 33.22% |
| 2 | 1.4623 | 1.6687 | 6.6817 | 8.0020 | 34.79% | 39.70% |
| 3 | 1.0794 | 1.1654 | 4.7672 | 5.6002 | 39.72% | 42.88% |
| 4 | 0.8082 | 0.8029 | 3.6179 | 4.0929 | 47.44% | 47.13% |
| 5 | 0.6212 | 0.5938 | 2.1913 | 2.3362 | 55.49% | 53.04% |
| 6 | 0.7333 | 0.7058 | 2.2223 | 2.3495 | 48.06% | 46.26% |
| 7 | 1.3303 | 1.3115 | 4.3155 | 4.6652 | 30.30% | 29.87% |
| 8 | 2.2553 | 2.1285 | 7.2517 | 7.5237 | 27.37% | 25.83% |
| 9 | 2.7103 | 2.7765 | 8.6762 | 9.8519 | 23.36% | 23.93% |
| 10 | 2.6071 | 2.8469 | 8.0072 | 9.5442 | 19.59% | 21.39% |
| 11 | 2.6316 | 2.9711 | 8.0048 | 9.6431 | 17.56% | 19.83% |
| 12 | 2.7789 | 3.1425 | 8.3272 | 9.9287 | 16.90% | 19.11% |
| 13 | 3.0226 | 3.3411 | 9.0526 | 10.5417 | 16.77% | 18.54% |
| 14 | 3.0765 | 3.3563 | 9.2364 | 10.5908 | 16.61% | 18.13% |
| 15 | 3.4135 | 3.6594 | 10.4652 | 11.6728 | 17.02% | 18.25% |
| 16 | 3.5890 | 3.7583 | 11.2291 | 12.2146 | 17.54% | 18.37% |
| 17 | 3.4023 | 3.6132 | 10.3879 | 11.3907 | 17.25% | 18.32% |
| 18 | 3.6364 | 3.9263 | 11.4736 | 12.8280 | 17.42% | 18.81% |
| 19 | 3.8472 | 4.1698 | 12.1609 | 13.8268 | 18.07% | 19.58% |
| 20 | 3.4197 | 3.7676 | 10.7626 | 12.5399 | 18.31% | 20.17% |
| 21 | 3.0001 | 3.3459 | 9.5305 | 11.0376 | 19.82% | 22.11% |
| 22 | 2.9293 | 3.2251 | 9.7134 | 11.1161 | 21.34% | 23.49% |
| 23 | 2.9562 | 3.1763 | 9.9885 | 11.1331 | 23.97% | 25.76% |
| 24 | 2.5083 | 2.7667 | 8.4290 | 9.8516 | 25.96% | 28.63% |

Full metrics and feature importance are in `lightgbm_validation_2021.json`; detailed horizon values are in `lightgbm_validation_by_horizon_2021.csv`.
