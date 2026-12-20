"""
Rolling-origin backtesting for NewsPulse-AI.

Supports:
    - Expanding training windows.
    - Configurable forecast horizon.
    - Configurable rolling step.
    - Explicit chronological forecast origins.
    - Multiple forecasting strategies.
    - Fold-level and aggregate evaluation metrics.

The forecasting function receives training data only.
Future actual observations are used exclusively for evaluation.

Default forecast horizon: 7 days.
"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from src.evaluation.metrics import evaluate_forecasts

ForecastFunction = Callable[[pd.Series, int], Sequence[float]]


def _validate_series(series: pd.Series) -> pd.Series:
    """
    Validate and normalize the input time series.
    """

    if not isinstance(series, pd.Series):
        raise TypeError("Input data must be a pandas Series.")

    if series.empty:
        raise ValueError("Input time series cannot be empty.")

    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError("Time series must contain numeric values.")

    values = series.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Time series contains NaN or infinite values.")

    if not series.index.is_monotonic_increasing:
        raise ValueError("Time series index must be chronologically ordered.")

    if series.index.has_duplicates:
        raise ValueError("Time series index cannot contain duplicate timestamps.")

    return series.astype(float).copy()


def generate_forecast_origins(series_length: int, initial_train_size: int, horizon: int = 7, step: int = 7) -> List[int]:
    """
    Generate expanding-window forecast origins.

    Each origin represents the number of observations
    available for training before forecasting.

    Example:
        series_length = 50
        initial_train_size = 29
        horizon = 7
        step = 7

        Origins:
            29, 36

        Each origin forecasts the next seven observations.
    """

    if series_length <= 0:
        raise ValueError("series_length must be positive.")

    if initial_train_size <= 0:
        raise ValueError("initial_train_size must be positive.")

    if horizon <= 0:
        raise ValueError("horizon must be positive.")

    if step <= 0:
        raise ValueError("step must be positive.")

    if initial_train_size + horizon > series_length:
        raise ValueError(
            "Insufficient observations for the initial "
            "training window and forecast horizon."
        )

    origins = []

    origin = initial_train_size

    while origin + horizon <= series_length:
        origins.append(origin)
        origin += step

    return origins


def _validate_forecast(forecast: Sequence[float], horizon: int) -> np.ndarray:
    """
    Validate a forecast returned by a forecasting strategy.
    """

    try:
        predictions = np.asarray(forecast, dtype=float)

    except (TypeError, ValueError) as exc:
        raise ValueError("Forecast output must contain numeric values.") from exc

    if predictions.ndim != 1:
        raise ValueError("Forecast output must be one-dimensional.")

    if len(predictions) != horizon:
        raise ValueError(
            f"Expected {horizon} predictions, "
            f"received {len(predictions)}."
        )

    if not np.isfinite(predictions).all():
        raise ValueError("Forecast contains NaN or infinite values.")

    return predictions


def rolling_origin_backtest(
    series: pd.Series, forecast_fn: ForecastFunction, initial_train_size: int, horizon: int = 7, step: int = 7,
    origins: Optional[Sequence[int]] = None, model_name: str = "forecast_model") -> pd.DataFrame:
    """
    Perform expanding-window rolling-origin backtesting.

    Parameters
    series:
        Complete chronological time series.

    forecast_fn:
        Callable with signature:

            forecast_fn(training_series, horizon)

        It must return exactly `horizon` predictions.

    initial_train_size:
        Number of observations in the first training window.

    horizon:
        Number of future observations to forecast.
        Defaults to 7.

    step:
        Number of observations between consecutive origins.
        Defaults to 7.

    origins:
        Optional explicit forecast origins.

        Each origin is the number of observations available
        for training. This allows reproduction of predefined
        NB06 chronological evaluation origins.

    model_name:
        Name of the forecasting strategy.

    Returns
    -------
    pandas.DataFrame:
        One row per forecast observation, containing:
            model
            fold
            origin
            horizon_step
            timestamp
            actual
            predicted
    """

    data = _validate_series(series)

    if not callable(forecast_fn):
        raise TypeError("forecast_fn must be callable.")

    if horizon <= 0:
        raise ValueError("horizon must be positive.")

    if step <= 0:
        raise ValueError("step must be positive.")

    if initial_train_size <= 0:
        raise ValueError("initial_train_size must be positive.")

    if origins is None:
        selected_origins = generate_forecast_origins(
            series_length=len(data),
            initial_train_size=initial_train_size,
            horizon=horizon,
            step=step,
        )

    else:
        selected_origins = list(origins)

        if not selected_origins:
            raise ValueError("At least one forecast origin is required.")

        if any(
            not isinstance(origin, (int, np.integer))
            or isinstance(origin, (bool, np.bool_))
            for origin in selected_origins
        ):
            raise ValueError("Every forecast origin must be an integer.")

        if selected_origins != sorted(selected_origins):
            raise ValueError("Forecast origins must be chronologically ordered.")

        if len(set(selected_origins)) != len(selected_origins):
            raise ValueError("Forecast origins cannot contain duplicates.")

        for origin in selected_origins:
            if origin < initial_train_size:
                raise ValueError(
                    "Every origin must be at least "
                    "initial_train_size."
                )

            if origin + horizon > len(data):
                raise ValueError(
                    f"Origin {origin} does not have enough "
                    f"future observations for horizon {horizon}."
                )

    records: List[Dict[str, Any]] = []

    for fold_number, origin in enumerate(selected_origins, start=1):
        # Expanding window: all observations before the origin.
        training_data = data.iloc[:origin].copy()

        # Future observations are reserved for evaluation.
        actual_values = data.iloc[origin:origin + horizon].to_numpy(dtype=float)

        predictions = _validate_forecast(forecast_fn(training_data, horizon), horizon)

        future_index = data.index[origin:origin + horizon]

        for position in range(horizon):
            records.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "origin": origin,
                    "horizon_step": position + 1,
                    "timestamp": future_index[position],
                    "actual": float(actual_values[position]),
                    "predicted": float(predictions[position]),
                }
            )

    if not records:
        raise ValueError("No valid backtesting folds were generated.")

    return pd.DataFrame(records)


def evaluate_backtest_results(predictions: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate aggregate and fold-level backtesting metrics.

    Parameters
    predictions:
        Output from rolling_origin_backtest().

    Returns
    dict:
        Contains:
            overall_metrics
            fold_metrics
            model
            total_folds
            total_predictions
    """

    required_columns = {
        "model",
        "fold",
        "actual",
        "predicted",
    }

    missing = required_columns.difference(predictions.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if predictions.empty:
        raise ValueError("Backtesting predictions cannot be empty.")

    models = predictions["model"].dropna().unique()

    if len(models) != 1:
        raise ValueError("Evaluate one model at a time.")

    overall_metrics = evaluate_forecasts(
        predictions["actual"].to_numpy(),
        predictions["predicted"].to_numpy(),
    )

    fold_metrics = []

    for fold_number, fold_data in predictions.groupby("fold", sort=True):
        metrics = evaluate_forecasts(
            fold_data["actual"].to_numpy(),
            fold_data["predicted"].to_numpy(),
        )

        fold_metrics.append(
            {
                "fold": int(fold_number),
                "model": str(models[0]),
                "n_predictions": len(fold_data),
                **metrics,
            }
        )

    return {
        "model": str(models[0]),
        "total_folds": int(
            predictions["fold"].nunique()
        ),
        "total_predictions": len(predictions),
        "overall_metrics": overall_metrics,
        "fold_metrics": pd.DataFrame(fold_metrics),
    }


def compare_backtesting_models(series: pd.Series, forecasting_models: Dict[str, ForecastFunction], initial_train_size: int,
                               horizon: int = 7, step: int = 7, origins: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """
    Compare multiple forecasting strategies using
    identical chronological forecast origins.

    Parameters
    series:
        Complete chronological time series.

    forecasting_models:
        Dictionary mapping model names to forecast functions.

    initial_train_size:
        Initial training window size.

    horizon:
        Forecast horizon.

    step:
        Rolling-origin step.

    origins:
        Optional explicit chronological forecast origins.

    Returns
    pandas.DataFrame:
        One row per model with aggregate evaluation metrics.
    """

    if not forecasting_models:
        raise ValueError("At least one forecasting model is required.")

    comparison_records = []

    for model_name, forecast_fn in forecasting_models.items():
        predictions = rolling_origin_backtest(
            series=series,
            forecast_fn=forecast_fn,
            initial_train_size=initial_train_size,
            horizon=horizon,
            step=step,
            origins=origins,
            model_name=model_name,
        )

        evaluation = evaluate_backtest_results(predictions)

        comparison_records.append(
            {
                "model": model_name,
                "total_folds": evaluation["total_folds"],
                "total_predictions": evaluation[
                    "total_predictions"
                ],
                **evaluation["overall_metrics"],
            }
        )

    return pd.DataFrame(comparison_records).sort_values(by="wape", ascending=True, na_position="last").reset_index(drop=True)
