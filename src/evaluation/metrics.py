"""
Forecasting evaluation metrics for NewsPulse-AI.

Supported metrics:
    - MAE: Mean Absolute Error
    - RMSE: Root Mean Squared Error
    - WAPE: Weighted Absolute Percentage Error
    - MAPE: Mean Absolute Percentage Error
    - sMAPE: Symmetric Mean Absolute Percentage Error

MAPE is calculated only for observations with positive actual values,
following the NB06 evaluation methodology.
"""

from __future__ import annotations
from typing import Any, Dict, Optional
import numpy as np


def _validate_inputs(actual: Any, predicted: Any) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert actual and predicted values into validated NumPy arrays.

    Both arrays must:
        - Be one-dimensional.
        - Have equal lengths.
        - Contain finite numeric values.
        - Contain at least one observation.
    """

    try:
        y_true = np.asarray(actual, dtype=float)
        y_pred = np.asarray(predicted, dtype=float)

    except (TypeError, ValueError) as exc:
        raise ValueError("Actual and predicted values must be numeric.") from exc

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Actual and predicted values must be one-dimensional.")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Actual and predicted arrays cannot be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted arrays must have equal lengths.")

    if not np.isfinite(y_true).all():
        raise ValueError("Actual values contain NaN or infinite values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Predicted values contain NaN or infinite values.")

    return y_true, y_pred

def mae(actual: Any, predicted: Any) -> float:
    """
    Calculate Mean Absolute Error.

    MAE = mean(|actual - predicted|)
    """

    y_true, y_pred = _validate_inputs(actual, predicted)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(actual: Any, predicted: Any) -> float:
    """
    Calculate Root Mean Squared Error.

    RMSE = sqrt(mean((actual - predicted)^2))
    """

    y_true, y_pred = _validate_inputs(actual, predicted)

    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(actual: Any, predicted: Any) -> float:
    """
    Calculate Weighted Absolute Percentage Error.

    WAPE = sum(|actual - predicted|) / sum(|actual|) * 100

    Returns NaN when the total absolute actual value is zero.
    """

    y_true, y_pred = _validate_inputs(actual, predicted)

    denominator = float(np.sum(np.abs(y_true)))

    if denominator == 0:
        return float("nan")
    numerator = float(np.sum(np.abs(y_true - y_pred)))

    return float((numerator / denominator) * 100.0)


def mape(actual: Any, predicted: Any) -> float:
    """
    Calculate Mean Absolute Percentage Error.

    Only observations with positive actual values are included.

    MAPE = mean(|actual - predicted| / actual) * 100

    Returns NaN when no positive actual observations exist.
    """

    y_true, y_pred = _validate_inputs(actual, predicted)

    valid_mask = y_true > 0

    if not np.any(valid_mask):
        return float("nan")

    errors = (np.abs(y_true[valid_mask] - y_pred[valid_mask]) / y_true[valid_mask])

    return float(np.mean(errors) * 100.0)


def smape(actual: Any, predicted: Any) -> float:
    """
    Calculate Symmetric Mean Absolute Percentage Error.

    sMAPE = mean(
        2 * |actual - predicted|
        / (|actual| + |predicted|)
    ) * 100

    Observations with a zero denominator contribute zero.
    """

    y_true, y_pred = _validate_inputs(actual, predicted)
    numerator = 2.0 * np.abs(y_true - y_pred)

    denominator = (np.abs(y_true) + np.abs(y_pred))

    values = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0,
    )
    return float(np.mean(values) * 100.0)


def evaluate_forecasts(actual: Any, predicted: Any, include_smape: bool = True) -> Dict[str, Optional[float]]:
    """
    Calculate all supported forecasting metrics.

    Parameters
    actual:
        Observed target values.

    predicted:
        Forecasted target values.
    include_smape:
        Whether to include sMAPE in the returned metrics.

    Returns
    dict:
        Dictionary containing MAE, RMSE, WAPE, MAPE,
        and optionally sMAPE.
    """

    y_true, y_pred = _validate_inputs(actual, predicted)

    results: Dict[str, Optional[float]] = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }

    if include_smape:
        results["smape"] = smape(y_true, y_pred)

    return results
