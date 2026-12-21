"""Reusable forecasting models for NewsPulse-AI.

The public model contract is:
    forecast(series: pd.Series, horizon: int) -> np.ndarray

The input series must be a chronological, daily DatetimeIndex series.
Forecast outputs are not automatically clipped because sentiment-index
forecasts may legitimately be negative.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ForecastFunction = Callable[[pd.Series, int], np.ndarray]

MODEL_NAMES = {
    "NAIVE": "EXP-01a Naive",
    "SEASONAL_NAIVE": "EXP-01b Seasonal naive",
    "MA3": "EXP-02a MA(3)",
    "MA7": "EXP-02b MA(7)",
    "SES": "EXP-03a SES",
    "HOLT_WINTERS": "EXP-03b Holt-Winters",
    "ARIMA": "EXP-04a ARIMA",
    "ARIMA_WEEKEND": "EXP-04b ARIMA+weekend",
    "XGBOOST": "EXP-05 XGBoost lags",
}

SEASON_LENGTH = 7


def _validate_input(series: pd.Series, horizon: int) -> pd.Series:
    """Validate and normalize a forecasting input series."""

    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex.")

    if series.empty:
        raise ValueError("series cannot be empty.")

    y = pd.to_numeric(series, errors="coerce").astype(float)

    if y.isna().any():
        raise ValueError("series contains missing or non-numeric values.")

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("series contains infinite values.")

    if not y.index.is_monotonic_increasing:
        raise ValueError("series dates must be chronological.")

    if y.index.has_duplicates:
        raise ValueError("series contains duplicate dates.")

    if len(y) > 1:
        differences = y.index.to_series().diff().dropna()

        if not (differences == pd.Timedelta(days=1)).all():
            raise ValueError("series must contain consecutive daily observations.")

    return y


def _validate_forecast(values: np.ndarray, horizon: int) -> np.ndarray:
    """Validate a model's forecast output."""

    result = np.asarray(values, dtype=float).reshape(-1)

    if len(result) != horizon:
        raise ValueError(f"Expected {horizon} predictions, received {len(result)}.")

    if not np.isfinite(result).all():
        raise ValueError("Forecast contains non-finite values.")

    return result


def _future_dates(y: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """Create future daily dates following the input series."""

    return pd.date_range(start=y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")


def forecast_naive(series: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the latest observed value."""

    y = _validate_input(series, horizon)

    return np.repeat(float(y.iloc[-1]), horizon)


def forecast_seasonal_naive(series: pd.Series, horizon: int, season_length: int = SEASON_LENGTH) -> np.ndarray:
    """Repeat the latest observed weekly seasonal pattern."""

    y = _validate_input(series, horizon)

    if season_length < 1:
        raise ValueError("season_length must be positive.")

    if len(y) < season_length:
        raise ValueError(f"At least {season_length} observations are required.")

    pattern = y.iloc[-season_length:].to_numpy(dtype=float)

    return np.resize(pattern, horizon)


def forecast_moving_average(series: pd.Series, horizon: int, window: int) -> np.ndarray:
    """Forecast using the mean of the latest observations."""

    y = _validate_input(series, horizon)

    if window < 1:
        raise ValueError("window must be positive.")

    values = y.iloc[-min(window, len(y)):].to_numpy(dtype=float)
    prediction = float(np.mean(values))

    return np.repeat(prediction, horizon)


def forecast_ma3(series: pd.Series, horizon: int) -> np.ndarray:
    return forecast_moving_average(series, horizon, window=3)


def forecast_ma7(series: pd.Series, horizon: int) -> np.ndarray:
    return forecast_moving_average(series, horizon, window=7)


def forecast_ses(series: pd.Series, horizon: int) -> np.ndarray:
    """Simple Exponential Smoothing."""

    y = _validate_input(series, horizon)

    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        fitted = SimpleExpSmoothing(y, initialization_method="estimated").fit(optimized=True)
        prediction = fitted.forecast(horizon)

    return _validate_forecast(prediction, horizon)


def forecast_holt_winters(series: pd.Series, horizon: int) -> np.ndarray:
    """Holt-Winters additive weekly seasonality without trend.

    Falls back to SES when fewer than two complete seasonal cycles
    are available, matching the notebook's short-history safeguard.
    """

    y = _validate_input(series, horizon)

    if len(y) < 2 * SEASON_LENGTH:
        return forecast_ses(y, horizon)

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        fitted = ExponentialSmoothing(
            y,
            trend=None,
            seasonal="add",
            seasonal_periods=SEASON_LENGTH,
            initialization_method="estimated",
        ).fit(optimized=True)

        prediction = fitted.forecast(horizon)
    return _validate_forecast(prediction, horizon)


def _select_arima_order(values: np.ndarray, exog: np.ndarray | None = None) -> tuple[int, int, int]:
    """Select an ARIMA order using AIC on the supplied training data."""

    from statsmodels.tsa.arima.model import ARIMA

    best_aic = np.inf
    best_order = None

    # Small, controlled search space for repeatable production inference.
    candidate_orders = [
        (p, d, q)
        for p in range(3)
        for d in range(2)
        for q in range(3)
    ]

    for order in candidate_orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                fitted = ARIMA(
                    values,
                    order=order,
                    exog=exog,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit()

            if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                best_aic = float(fitted.aic)
                best_order = order

        except Exception:
            continue

    if best_order is None:
        raise RuntimeError("No valid ARIMA order could be fitted.")

    return best_order


def forecast_arima(series: pd.Series, horizon: int) -> np.ndarray:
    """ARIMA with order selected by AIC."""

    y = _validate_input(series, horizon)

    if len(y) < 10:
        raise ValueError("ARIMA requires at least 10 observations.")

    from statsmodels.tsa.arima.model import ARIMA

    values = y.to_numpy(dtype=float)
    order = _select_arima_order(values)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        fitted = ARIMA(
            values,
            order=order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()
        prediction = fitted.forecast(steps=horizon)

    return _validate_forecast(prediction, horizon)


def _weekend_features(dates: pd.DatetimeIndex) -> np.ndarray:
    """Create a weekend indicator."""

    return np.asarray((dates.day_of_week >= 5).astype(float)).reshape(-1, 1)


def forecast_arima_weekend(series: pd.Series, horizon: int) -> np.ndarray:
    """ARIMA with a weekend indicator as an exogenous feature."""

    y = _validate_input(series, horizon)

    if len(y) < 10:
        raise ValueError("ARIMA+weekend requires at least 10 observations.")

    from statsmodels.tsa.arima.model import ARIMA

    train_exog = _weekend_features(y.index)
    future_exog = _weekend_features(_future_dates(y, horizon))
    values = y.to_numpy(dtype=float)

    order = _select_arima_order(values, exog=train_exog)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        fitted = ARIMA(
            values,
            order=order,
            exog=train_exog,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()

        prediction = fitted.forecast(steps=horizon, exog=future_exog)
    return _validate_forecast(prediction, horizon)


def _xgb_features(history: list[float], target_date: pd.Timestamp) -> list[float]:
    """Construct recursive lag and rolling-window features."""

    values = np.asarray(history, dtype=float)

    def lag(k: int) -> float:
        return float(values[-k]) if len(values) >= k else float(values[0])

    features = [
        lag(1),
        lag(2),
        lag(3),
        lag(7),
        lag(14),
        float(np.mean(values[-3:])),
        float(np.mean(values[-7:])),
        float(np.mean(values[-14:])),
        float(target_date.day_of_week >= 5),
    ]

    return features


def forecast_xgboost(series: pd.Series, horizon: int) -> np.ndarray:
    """Recursive XGBoost forecast using lag and calendar features."""

    y = _validate_input(series, horizon)
    if len(y) < 15:
        raise ValueError("XGBoost lag forecasting requires at least 15 observations.")

    values = y.to_numpy(dtype=float)

    X_train = []
    y_train = []

    for i in range(14, len(values)):
        target_date = y.index[i]

        history = values[:i].tolist()
        X_train.append(_xgb_features(history, target_date))

        y_train.append(float(values[i]))

    if len(X_train) < 2:
        raise ValueError("Insufficient training rows for XGBoost.")

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float))

    history = values.tolist()
    predictions = []
    dates = _future_dates(y, horizon)

    for target_date in dates:
        features = np.asarray(
            [_xgb_features(history, target_date)],
            dtype=float,
        )

        prediction = float(model.predict(features)[0])

        predictions.append(prediction)
        history.append(prediction)

    return _validate_forecast(predictions, horizon)


def get_forecasting_models() -> dict[str, ForecastFunction]:
    """Return the notebook-compatible forecasting model registry."""

    return {
        MODEL_NAMES["NAIVE"]: forecast_naive,
        MODEL_NAMES["SEASONAL_NAIVE"]: forecast_seasonal_naive,
        MODEL_NAMES["MA3"]: forecast_ma3,
        MODEL_NAMES["MA7"]: forecast_ma7,
        MODEL_NAMES["SES"]: forecast_ses,
        MODEL_NAMES["HOLT_WINTERS"]: forecast_holt_winters,
        MODEL_NAMES["ARIMA"]: forecast_arima,
        MODEL_NAMES["ARIMA_WEEKEND"]: forecast_arima_weekend,
        MODEL_NAMES["XGBOOST"]: forecast_xgboost,
    }
