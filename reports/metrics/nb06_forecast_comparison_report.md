# NB06 Forecast comparison report

Chronological split: train 2025-10-01..2025-10-29, val ..2025-11-05, test ..2025-11-12. Rolling-origin folds at days [15, 22, 29], horizon 7.

## Best model per target
| target | selected_on | best_model | val_metric | test_metric | test_seasonal_naive | test_gain_vs_snaive_pct | test_winner_hindsight |
|---|---|---|---|---|---|---|---|
| volume_total | WAPE_pooled | EXP-03b Holt-Winters | 3.95 | 4.93 | 5.23 | 5.80 | EXP-05 XGBoost lags |
| volume_company | WAPE_pooled | EXP-03b Holt-Winters | 22.79 | 38.65 | 46.77 | 17.40 | EXP-05 XGBoost lags |
| si_market | MAE | EXP-02b MA(7) | 1.26 | 3.36 | 3.54 | 5.10 | EXP-01a Naive |
| si_company | MAE | EXP-03a SES | 10.39 | 13.88 | 16.08 | 13.70 | EXP-04a ARIMA |
| industry_volume | WAPE_pooled | EXP-03b Holt-Winters | 14.31 | 12.70 | 17.97 | 29.30 | EXP-03b Holt-Winters |

## volume_total — validation (rolling folds)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 189.38 | 276.71 | 16.93 | 16.93 | 22.87 |
| EXP-01b Seasonal naive | 48.62 | 57.93 | 4.35 | 4.34 | 4.47 |
| EXP-02a MA(3) | 181.21 | 267.96 | 16.20 | 16.20 | 22.01 |
| EXP-02b MA(7) | 212.66 | 240.36 | 19.01 | 19.00 | 22.43 |
| EXP-03a SES | 206.98 | 239.12 | 18.50 | 18.50 | 22.18 |
| EXP-03b Holt-Winters | 44.22 | 55.63 | 3.95 | 3.95 | 4.01 |
| EXP-04a ARIMA | 210.78 | 282.62 | 18.84 | 18.82 | 24.29 |
| EXP-04b ARIMA+weekend | 46.88 | 55.43 | 4.19 | 4.19 | 4.28 |
| EXP-05 XGBoost lags | 46.74 | 56.86 | 4.18 | 4.18 | 4.27 |

## volume_total — test (single week)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 231.71 | 334.33 | 21.60 | 21.60 | 29.96 |
| EXP-01b Seasonal naive | 56.14 | 77.72 | 5.23 | 5.23 | 5.95 |
| EXP-02a MA(3) | 211.48 | 315.66 | 19.71 | 19.71 | 27.75 |
| EXP-02b MA(7) | 193.86 | 250.43 | 18.07 | 18.07 | 23.56 |
| EXP-03a SES | 196.14 | 249.31 | 18.28 | 18.28 | 23.66 |
| EXP-03b Holt-Winters | 52.87 | 66.12 | 4.93 | 4.93 | 5.23 |
| EXP-04a ARIMA | 201.48 | 249.88 | 18.78 | 18.78 | 23.62 |
| EXP-04b ARIMA+weekend | 58.01 | 61.37 | 5.41 | 5.41 | 5.65 |
| EXP-05 XGBoost lags | 47.30 | 61.68 | 4.41 | 4.41 | 4.57 |

## volume_company — validation (rolling folds)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 30.19 | 36.94 | 58.11 | 57.60 | 113.58 |
| EXP-01b Seasonal naive | 14.48 | 18.75 | 27.86 | 27.69 | 28.45 |
| EXP-02a MA(3) | 23.16 | 28.37 | 44.58 | 44.66 | 85.78 |
| EXP-02b MA(7) | 21.67 | 25.50 | 41.72 | 42.18 | 60.47 |
| EXP-03a SES | 29.92 | 35.95 | 57.60 | 57.01 | 103.11 |
| EXP-03b Holt-Winters | 11.84 | 16.05 | 22.79 | 22.70 | 20.93 |
| EXP-04a ARIMA | 24.06 | 30.45 | 46.32 | 46.50 | 90.85 |
| EXP-04b ARIMA+weekend | 12.38 | 15.28 | 23.82 | 23.91 | 25.92 |
| EXP-05 XGBoost lags | 12.49 | 16.93 | 24.03 | 23.88 | 25.58 |

## volume_company — test (single week)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 22.43 | 24.91 | 59.70 | 59.70 | 98.19 |
| EXP-01b Seasonal naive | 17.57 | 21.52 | 46.77 | 46.77 | 57.47 |
| EXP-02a MA(3) | 27.90 | 30.52 | 74.27 | 74.27 | 122.28 |
| EXP-02b MA(7) | 23.24 | 25.68 | 61.87 | 61.87 | 101.78 |
| EXP-03a SES | 22.43 | 24.91 | 59.70 | 59.70 | 98.19 |
| EXP-03b Holt-Winters | 14.52 | 16.96 | 38.65 | 38.65 | 38.34 |
| EXP-04a ARIMA | 18.63 | 22.26 | 49.58 | 49.58 | 79.18 |
| EXP-04b ARIMA+weekend | 18.91 | 20.74 | 50.33 | 50.33 | 58.64 |
| EXP-05 XGBoost lags | 9.31 | 13.05 | 24.78 | 24.78 | 21.01 |

## si_market — validation (rolling folds)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 2.63 | 3.12 | 34.98 | 34.87 | nan |
| EXP-01b Seasonal naive | 1.74 | 2.10 | 23.17 | 23.14 | nan |
| EXP-02a MA(3) | 1.45 | 1.85 | 19.30 | 19.32 | nan |
| EXP-02b MA(7) | 1.26 | 1.56 | 16.82 | 16.83 | nan |
| EXP-03a SES | 1.45 | 1.81 | 19.35 | 19.37 | nan |
| EXP-03b Holt-Winters | 1.85 | 2.23 | 24.63 | 24.59 | nan |
| EXP-04a ARIMA | 1.72 | 2.14 | 22.86 | 22.84 | nan |
| EXP-04b ARIMA+weekend | 1.70 | 2.14 | 22.69 | 22.66 | nan |
| EXP-05 XGBoost lags | 1.58 | 1.98 | 21.00 | 21.00 | nan |

## si_market — test (single week)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 2.77 | 3.26 | 25.67 | 25.67 | nan |
| EXP-01b Seasonal naive | 3.54 | 3.90 | 32.84 | 32.84 | nan |
| EXP-02a MA(3) | 3.31 | 4.26 | 30.72 | 30.72 | nan |
| EXP-02b MA(7) | 3.36 | 4.31 | 31.17 | 31.17 | nan |
| EXP-03a SES | 3.79 | 4.67 | 35.13 | 35.13 | nan |
| EXP-03b Holt-Winters | 3.20 | 3.83 | 29.70 | 29.70 | nan |
| EXP-04a ARIMA | 3.36 | 4.30 | 31.12 | 31.12 | nan |
| EXP-04b ARIMA+weekend | 3.42 | 4.24 | 31.72 | 31.72 | nan |
| EXP-05 XGBoost lags | 3.19 | 3.88 | 29.61 | 29.61 | nan |

## si_company — validation (rolling folds)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 12.68 | 15.32 | 133.33 | 132.50 | nan |
| EXP-01b Seasonal naive | 16.41 | 20.47 | 172.58 | 171.70 | nan |
| EXP-02a MA(3) | 14.54 | 17.02 | 152.94 | 151.55 | nan |
| EXP-02b MA(7) | 10.41 | 13.25 | 109.50 | 108.92 | nan |
| EXP-03a SES | 10.39 | 12.74 | 109.26 | 109.72 | nan |
| EXP-03b Holt-Winters | 14.11 | 17.07 | 148.36 | 147.11 | nan |
| EXP-04a ARIMA | 10.62 | 13.37 | 111.72 | 112.10 | nan |
| EXP-04b ARIMA+weekend | 12.93 | 15.16 | 136.03 | 135.51 | nan |
| EXP-05 XGBoost lags | 16.13 | 19.17 | 169.62 | 169.22 | nan |

## si_company — test (single week)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 16.09 | 19.17 | 117.37 | 117.37 | nan |
| EXP-01b Seasonal naive | 16.08 | 18.55 | 117.27 | 117.27 | nan |
| EXP-02a MA(3) | 16.05 | 19.10 | 117.07 | 117.07 | nan |
| EXP-02b MA(7) | 14.19 | 15.90 | 103.53 | 103.53 | nan |
| EXP-03a SES | 13.88 | 15.09 | 101.22 | 101.22 | nan |
| EXP-03b Holt-Winters | 16.22 | 18.21 | 118.33 | 118.33 | nan |
| EXP-04a ARIMA | 13.88 | 15.08 | 101.22 | 101.22 | nan |
| EXP-04b ARIMA+weekend | 14.10 | 15.90 | 102.87 | 102.87 | nan |
| EXP-05 XGBoost lags | 15.21 | 17.41 | 110.91 | 110.91 | nan |

## industry_volume — validation (rolling folds)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 32.64 | 41.95 | 29.18 | 30.67 | 44.10 |
| EXP-01b Seasonal naive | 17.32 | 21.85 | 15.48 | 19.27 | 20.27 |
| EXP-02a MA(3) | 28.98 | 38.09 | 25.90 | 29.40 | 44.17 |
| EXP-02b MA(7) | 28.71 | 33.94 | 25.66 | 26.74 | 35.50 |
| EXP-03a SES | 30.35 | 37.95 | 27.13 | 28.72 | 41.63 |
| EXP-03b Holt-Winters | 16.01 | 20.00 | 14.31 | 17.70 | 19.20 |
| EXP-04a ARIMA | 31.40 | 38.10 | 28.07 | 29.73 | 42.68 |
| EXP-04b ARIMA+weekend | 17.38 | 21.58 | 15.54 | 18.17 | 20.66 |
| EXP-05 XGBoost lags | 16.57 | 20.55 | 14.81 | 18.07 | 19.40 |

## industry_volume — test (single week)
| model | MAE | RMSE | WAPE_pooled | WAPE_macro | MAPE |
|---|---|---|---|---|---|
| EXP-01a Naive | 32.49 | 40.41 | 30.28 | 30.44 | 48.85 |
| EXP-01b Seasonal naive | 19.27 | 23.13 | 17.97 | 20.48 | 23.68 |
| EXP-02a MA(3) | 28.20 | 37.09 | 26.28 | 28.83 | 48.39 |
| EXP-02b MA(7) | 25.80 | 32.01 | 24.05 | 26.01 | 39.49 |
| EXP-03a SES | 24.65 | 30.42 | 22.98 | 25.29 | 38.25 |
| EXP-03b Holt-Winters | 13.63 | 15.91 | 12.70 | 15.26 | 18.22 |
| EXP-04a ARIMA | 25.84 | 31.89 | 24.09 | 26.40 | 40.07 |
| EXP-04b ARIMA+weekend | 14.29 | 17.03 | 13.32 | 15.77 | 18.41 |
| EXP-05 XGBoost lags | 15.61 | 19.27 | 14.55 | 17.69 | 20.58 |

## Caveats
- Only ~6 weeks of data: 3 rolling folds and a 7-day test week. Model differences are tendencies, not firm rankings.
- Volume is the size of the News Categories sample per day, not true market-wide news volume.
- Company sentiment comes from model predictions (NB4/NB5), not human labels; headlines were not evaluated in NB4.
- SI forecasts measure media sentiment, not price movement.