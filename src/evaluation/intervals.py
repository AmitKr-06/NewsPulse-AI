"""
Empirical prediction intervals for NewsPulse-AI.

Provides:
    - Empirical residual-based prediction intervals.
    - Configurable prediction coverage.
    - Lower and upper residual quantiles.
    - Empirical interval coverage.
    - Mean and median interval width.
    - Mean interval score.

Calibration residuals must come from historical out-of-sample
forecasts rather than training-set fitted predictions.

Intervals are empirical estimates, not guaranteed coverage.
"""

from __future__ import annotations
from typing import Any, Dict

import numpy as np
import pandas as pd


def _validate_numeric_array(values: Any, name: str, minimum_size: int = 1) -> np.ndarray:
    """Validate and convert numeric input into a 1D array."""

    try:
        array = np.asarray(values, dtype=float)

    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if len(array) < minimum_size:
        raise ValueError(f"{name} must contain at least " f"{minimum_size} observations.")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

    return array


def _validate_coverage(coverage: float) -> float:
    """Validate the requested prediction interval coverage."""

    try:
        coverage = float(coverage)

    except (TypeError, ValueError) as exc:
        raise ValueError("Coverage must be numeric.") from exc

    if not np.isfinite(coverage):
        raise ValueError("Coverage must be finite.")

    if not 0.0 < coverage < 1.0:
        raise ValueError("Coverage must be between 0 and 1, exclusive.")

    return coverage


def calculate_calibration_residuals(actual: Any, predicted: Any) -> np.ndarray:
    """
    Calculate historical calibration residuals.

    Residual = actual - predicted.

    Use out-of-sample predictions for calibration.
    """

    y_true = _validate_numeric_array(actual, "actual")

    y_pred = _validate_numeric_array(predicted, "predicted")

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted arrays must have equal lengths.")

    return y_true - y_pred


def empirical_residual_quantiles(calibration_residuals: Any, coverage: float = 0.80) -> Dict[str, float]:
    """
    Calculate empirical lower and upper residual quantiles.

    For 80% coverage:
        lower quantile = 0.10
        upper quantile = 0.90

    The residual distribution is not assumed to be symmetric.
    """

    residuals = _validate_numeric_array(calibration_residuals, "calibration_residuals", minimum_size=2)

    coverage = _validate_coverage(coverage)
    alpha = 1.0 - coverage

    lower_quantile = alpha / 2.0
    upper_quantile = 1.0 - alpha / 2.0

    lower_residual = np.quantile(residuals, lower_quantile)
    upper_residual = np.quantile(residuals, upper_quantile)

    return {
        "coverage": coverage,
        "lower_quantile": float(lower_quantile),
        "upper_quantile": float(upper_quantile),
        "lower_residual": float(lower_residual),
        "upper_residual": float(upper_residual),
        "calibration_samples": int(len(residuals)),
    }


def generate_prediction_intervals(point_forecasts: Any, calibration_residuals: Any,
                                  coverage: float = 0.80, index: Any = None) -> pd.DataFrame:
    """
    Generate empirical residual-based prediction intervals.

    Parameters
    point_forecasts:
        Future point predictions.

    calibration_residuals:
        Historical out-of-sample residuals.

    coverage:
        Desired nominal coverage, e.g. 0.80 or 0.95.

    index:
        Optional index for the output DataFrame.

    Returns
    pandas.DataFrame:
        point_forecast, lower_bound, upper_bound,
        interval_width.
    """

    forecasts = _validate_numeric_array(point_forecasts, "point_forecasts")
    quantiles = empirical_residual_quantiles(calibration_residuals, coverage=coverage)

    lower = forecasts + quantiles["lower_residual"]
    upper = forecasts + quantiles["upper_residual"]

    if np.any(lower > upper):
        raise ValueError("Generated lower bounds exceed upper bounds.")

    result = pd.DataFrame(
        {
            "point_forecast": forecasts,
            "lower_bound": lower,
            "upper_bound": upper,
            "interval_width": upper - lower,
        },
        index=index,
    )

    result.attrs["coverage"] = coverage
    result.attrs["calibration_samples"] = (quantiles["calibration_samples"])

    return result


def evaluate_prediction_intervals(actual: Any, lower_bound: Any, upper_bound: Any,
                                  coverage: float = 0.80) -> Dict[str, float]:
    """
    Evaluate empirical prediction interval performance.

    Metrics:
        - Empirical coverage.
        - Coverage percentage.
        - Nominal coverage.
        - Mean interval width.
        - Median interval width.
        - Mean interval score.

    Interval score penalizes intervals that are too wide
    and observations falling outside the interval.
    """

    y_true = _validate_numeric_array(actual, "actual")

    lower = _validate_numeric_array(lower_bound, "lower_bound")
    upper = _validate_numeric_array(upper_bound, "upper_bound")

    coverage = _validate_coverage(coverage)

    if not (len(y_true) == len(lower) == len(upper)):
        raise ValueError("Actual values and interval bounds " "must have equal lengths.")

    if np.any(lower > upper):
        raise ValueError("Lower bounds cannot exceed upper bounds.")

    inside = ((y_true >= lower) & (y_true <= upper))
    widths = upper - lower
    alpha = 1.0 - coverage

    below_penalty = np.maximum(lower - y_true, 0.0)
    above_penalty = np.maximum(y_true - upper, 0.0)

    interval_scores = (widths + (2.0 / alpha) * below_penalty + (2.0 / alpha) * above_penalty)

    empirical_coverage = float(np.mean(inside))

    return {
        "nominal_coverage": float(coverage),
        "empirical_coverage": empirical_coverage,
        "empirical_coverage_pct": (
            empirical_coverage * 100.0
        ),
        "mean_interval_width": float(
            np.mean(widths)
        ),
        "median_interval_width": float(
            np.median(widths)
        ),
        "mean_interval_score": float(
            np.mean(interval_scores)
        ),
        "n_observations": int(len(y_true)),
        "observations_inside": int(
            np.sum(inside)
        ),
        "observations_outside": int(
            np.sum(~inside)
        ),
    }


def build_interval_report(actual: Any, point_forecasts: Any, calibration_residuals: Any,
                          coverage: float = 0.80, index: Any = None) -> Dict[str, Any]:
    """
    Generate and evaluate prediction intervals together.

    Returns:
        intervals:
            DataFrame of point forecasts and interval bounds.

        calibration:
            Empirical residual quantile information.

        evaluation:
            Coverage and interval quality metrics.
    """

    forecasts = _validate_numeric_array(point_forecasts, "point_forecasts")

    y_true = _validate_numeric_array(actual, "actual")

    if len(forecasts) != len(y_true):
        raise ValueError("Actual and point forecast arrays " "must have equal lengths.")

    calibration = empirical_residual_quantiles(calibration_residuals, coverage=coverage)

    intervals = generate_prediction_intervals(
        point_forecasts=forecasts,
        calibration_residuals=calibration_residuals,
        coverage=coverage,
        index=index,
    )

    evaluation = evaluate_prediction_intervals(
        actual=y_true,
        lower_bound=intervals["lower_bound"].to_numpy(),
        upper_bound=intervals["upper_bound"].to_numpy(),
        coverage=coverage,
    )

    return {
        "intervals": intervals,
        "calibration": calibration,
        "evaluation": evaluation,
    }
