from __future__ import annotations
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.evaluation.backtesting import evaluate_backtest_results
from src.evaluation.diagnostics import run_residual_diagnostics
from src.evaluation.intervals import build_interval_report
from src.evaluation.metrics import evaluate_forecasts


def _validate_forecast_arrays(actual: Sequence[float], predicted: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    actual_array = np.asarray(actual, dtype=float).reshape(-1)
    predicted_array = np.asarray(predicted, dtype=float).reshape(-1)

    if actual_array.size == 0:
        raise ValueError("Actual values cannot be empty.")

    if actual_array.shape != predicted_array.shape:
        raise ValueError("Actual and predicted arrays must have the same length.")

    if not np.isfinite(actual_array).all():
        raise ValueError("Actual values contain NaN or infinite values.")

    if not np.isfinite(predicted_array).all():
        raise ValueError("Predicted values contain NaN or infinite values.")

    return actual_array, predicted_array


def evaluate_forecast(
    actual: Sequence[float],
    predicted: Sequence[float],
    *,
    dates: Sequence[Any] | None = None,
    calibration_residuals: Sequence[float] | None = None,
    interval_coverage: float = 0.80,
    backtest_results: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Evaluate a forecasting model on a chronological holdout period.

    This function does not train models, select models, or promote models.
    Model selection must use validation/backtesting results, not the final
    test-period metrics.
    """
    actual_array, predicted_array = _validate_forecast_arrays(actual, predicted)

    if dates is not None:
        if len(dates) != len(actual_array):
            raise ValueError("The dates length must match the forecast length.")

        date_index = pd.Index(dates)
    else:
        date_index = None

    metrics = evaluate_forecasts(actual_array, predicted_array)
    diagnostics = run_residual_diagnostics(actual_array, predicted_array)

    report: dict[str, Any] = {
        "metrics": metrics,
        "diagnostics": diagnostics,
        "n_observations": int(actual_array.size),
        "evaluation_type": "holdout",
    }

    if date_index is not None:
        report["dates"] = [str(value) for value in date_index.tolist()]

    if backtest_results is not None:
        if not isinstance(backtest_results, pd.DataFrame):
            raise TypeError("backtest_results must be a pandas DataFrame.")

        report["backtesting"] = evaluate_backtest_results(backtest_results)

    if calibration_residuals is not None:
        interval_report = build_interval_report(
            actual=actual_array,
            point_forecasts=predicted_array,
            calibration_residuals=calibration_residuals,
            coverage=interval_coverage,
            index=date_index,
        )

        report["prediction_intervals"] = interval_report

    return report


def evaluate_forecasting_model(
    *,
    model_name: str,
    actual: Sequence[float],
    predicted: Sequence[float],
    dates: Sequence[Any] | None = None,
    calibration_residuals: Sequence[float] | None = None,
    interval_coverage: float = 0.80,
    backtest_results: pd.DataFrame | None = None,
    parameters: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    tracker: Any | None = None,
) -> dict[str, Any]:
    """
    Evaluate one forecasting model and optionally send its report to a tracker.

    The tracker is injected by the caller. This module deliberately does not
    import MLflow or connect to a tracking server.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    report = evaluate_forecast(
        actual=actual,
        predicted=predicted,
        dates=dates,
        calibration_residuals=calibration_residuals,
        interval_coverage=interval_coverage,
        backtest_results=backtest_results,
    )

    report["model_name"] = model_name

    if parameters is not None:
        report["parameters"] = dict(parameters)

    if tags is not None:
        report["tags"] = dict(tags)

    if tracker is not None:
        log_evaluation = getattr(tracker, "log_evaluation", None)

        if not callable(log_evaluation):
            raise TypeError("tracker must provide a callable log_evaluation method.")

        tracker_result = log_evaluation(
            report=report,
            model_name=model_name,
            parameters=parameters,
            tags=tags,
        )

        report["tracking"] = tracker_result

    return report


def compare_validation_results(results: Mapping[str, Mapping[str, Any]], *, metric: str = "wape") -> pd.DataFrame:
    """
    Compare model validation metrics.

    Lower values are better for the supported error metrics.
    This helper is intended for validation results, not test-set selection.
    """
    if not results:
        raise ValueError("At least one model result is required.")

    rows: list[dict[str, Any]] = []

    for model_name, result in results.items():
        if not isinstance(result, Mapping):
            raise TypeError(f"Result for model '{model_name}' must be a mapping.")

        metrics = result.get("metrics", result)

        if not isinstance(metrics, Mapping):
            raise TypeError(f"Metrics for model '{model_name}' must be a mapping.")

        if metric not in metrics:
            raise KeyError(f"Metric '{metric}' is missing for model '{model_name}'.")

        value = float(metrics[metric])

        if not np.isfinite(value):
            raise ValueError(f"Metric '{metric}' for model '{model_name}' is not finite.")

        rows.append(
            {
                "model_name": model_name,
                metric: value,
            }
        )

    comparison = pd.DataFrame(rows)

    return comparison.sort_values(
        by=metric,
        ascending=True,
        ignore_index=True,
    )


__all__ = ["evaluate_forecast", "evaluate_forecasting_model", "compare_validation_results"]
