"""
Residual diagnostics for NewsPulse-AI forecasting models.

Provides:
    - Residual calculation.
    - Residual descriptive statistics.
    - Autocorrelation function (ACF).
    - Ljung-Box autocorrelation test.
    - Residual normality testing.
    - Integrated residual diagnostic reports.

These diagnostics support model evaluation and do not
automatically approve or reject a forecasting model.
"""

from __future__ import annotations
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf


def _validate_residuals(residuals: Any) -> np.ndarray:
    """
    Validate and convert residuals into a NumPy array.
    """

    try:
        values = np.asarray(residuals, dtype=float)

    except (TypeError, ValueError) as exc:
        raise ValueError("Residuals must contain numeric values.") from exc

    if values.ndim != 1:
        raise ValueError("Residuals must be one-dimensional.")

    if len(values) < 2:
        raise ValueError("At least two residual observations are required.")

    if not np.isfinite(values).all():
        raise ValueError("Residuals contain NaN or infinite values.")

    return values


def calculate_residuals(actual: Any, predicted: Any) -> np.ndarray:
    """
    Calculate forecasting residuals.

    Residual = actual - predicted
    """

    try:
        y_true = np.asarray(actual, dtype=float)
        y_pred = np.asarray(predicted, dtype=float)

    except (TypeError, ValueError) as exc:
        raise ValueError("Actual and predicted values must be numeric.") from exc

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Actual and predicted values must be one-dimensional.")

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted arrays must have equal, " "non-zero lengths.")

    if not np.isfinite(y_true).all():
        raise ValueError("Actual values contain NaN or infinite values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Predicted values contain NaN or infinite values.")

    return y_true - y_pred


def residual_summary(residuals: Any) -> Dict[str, float]:
    """
    Calculate descriptive statistics for residuals.
    """

    values = _validate_residuals(residuals)

    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "variance": float(np.var(values, ddof=1)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "median": float(np.median(values)),
        "mae": float(np.mean(np.abs(values))),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
        "skewness": float(stats.skew(values)),
        "kurtosis": float(stats.kurtosis(values)),
    }


def calculate_acf(residuals: Any, nlags: int = 20) -> pd.DataFrame:
    """
    Calculate the residual autocorrelation function.

    Parameters
    residuals:
        Forecast residuals.

    nlags:
        Maximum autocorrelation lag.

    Returns
    pandas.DataFrame:
        Lag and autocorrelation values.
    """

    values = _validate_residuals(residuals)

    if not isinstance(nlags, int) or isinstance(nlags, bool):
        raise ValueError("nlags must be an integer.")

    if nlags < 1:
        raise ValueError("nlags must be at least 1.")

    if nlags >= len(values):
        raise ValueError("nlags must be smaller than the number " "of residual observations.")

    acf_values = acf(values, nlags=nlags, fft=False, adjusted=False)

    return pd.DataFrame(
        {
            "lag": np.arange(len(acf_values)),
            "autocorrelation": acf_values,
        }
    )


def ljung_box_test(residuals: Any, lags: int = 10, model_df: int = 0) -> Dict[str, Any]:
    """
    Perform the Ljung-Box test for residual autocorrelation.

    Null hypothesis:
        Residuals have no autocorrelation up to the
        specified lag.

    A small p-value indicates evidence against the
    null hypothesis.

    Parameters
    residuals:
        Forecast residuals.

    lags:
        Maximum lag to test.

    model_df:
        Degrees of freedom adjustment for fitted model
        parameters. Defaults to zero.

    Returns
    dict:
        Ljung-Box statistics and p-values.
    """

    values = _validate_residuals(residuals)

    if not isinstance(lags, int) or isinstance(lags, bool):
        raise ValueError("lags must be an integer.")

    if lags < 1 or lags >= len(values):
        raise ValueError("lags must be positive and smaller than " "the number of residual observations.")

    if not isinstance(model_df, int) or isinstance(model_df, bool):
        raise ValueError("model_df must be an integer.")

    if model_df < 0:
        raise ValueError("model_df cannot be negative.")

    if model_df >= lags:
        raise ValueError("model_df must be smaller than lags.")

    result = acorr_ljungbox(
        values,
        lags=[lags],
        model_df=model_df,
        return_df=True,
    )

    return {
        "test": "Ljung-Box",
        "lag": lags,
        "model_df": model_df,
        "statistic": float(
            result["lb_stat"].iloc[-1]
        ),
        "p_value": float(
            result["lb_pvalue"].iloc[-1]
        ),
        "significance_level": 0.05,
        "autocorrelation_detected": bool(
            result["lb_pvalue"].iloc[-1] < 0.05
        ),
    }


def normality_test(residuals: Any) -> Dict[str, Any]:
    """
    Perform the D'Agostino-Pearson normality test.

    Null hypothesis:
        Residuals follow a normal distribution.

    Requires at least eight observations.

    A small p-value indicates evidence against normality.
    """

    values = _validate_residuals(residuals)

    if len(values) < 8:
        return {
            "test": "D'Agostino-Pearson",
            "statistic": None,
            "p_value": None,
            "significance_level": 0.05,
            "normality_rejected": None,
            "status": "insufficient_sample_size",
            "required_observations": 8,
            "observed_observations": int(len(values)),
        }

    statistic, p_value = stats.normaltest(values)

    return {
        "test": "D'Agostino-Pearson",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significance_level": 0.05,
        "normality_rejected": bool(p_value < 0.05),
    }


def run_residual_diagnostics(
    actual: Any,
    predicted: Any,
    acf_lags: int = 20,
    ljung_box_lags: int = 10,
    model_df: int = 0,
    include_normality: bool = True,
) -> Dict[str, Any]:
    """
    Run the complete residual diagnostic workflow.

    Automatically adapts ACF and Ljung-Box lag counts to the
    available residual observations.

    Returns:
        Dictionary containing residuals, summary, ACF,
        Ljung-Box results, and normality results.
    """
    if not isinstance(acf_lags, int) or isinstance(acf_lags, bool):
        raise TypeError("acf_lags must be an integer.")

    if not isinstance(ljung_box_lags, int) or isinstance(ljung_box_lags, bool):
        raise TypeError("ljung_box_lags must be an integer.")

    if not isinstance(model_df, int) or isinstance(model_df, bool):
        raise TypeError("model_df must be an integer.")

    if acf_lags < 0:
        raise ValueError("acf_lags cannot be negative.")

    if ljung_box_lags < 1:
        raise ValueError("ljung_box_lags must be at least 1.")

    if model_df < 0:
        raise ValueError("model_df cannot be negative.")

    residuals = calculate_residuals(actual, predicted)
    summary = residual_summary(residuals)

    n_observations = len(residuals)

    if n_observations < 2:
        raise ValueError(
            "At least two residual observations are required "
            "for autocorrelation diagnostics."
        )

    effective_acf_lags = min(
        acf_lags,
        n_observations - 1,
    )

    effective_ljung_box_lags = min(
        ljung_box_lags,
        n_observations - 1,
    )

    acf_results = calculate_acf(
        residuals,
        nlags=effective_acf_lags,
    )

    if effective_ljung_box_lags > model_df:
        ljung_box_results = ljung_box_test(
            residuals,
            lags=effective_ljung_box_lags,
            model_df=model_df,
        )
    else:
        ljung_box_results = None

    normality_results: Optional[Dict[str, Any]] = None

    if include_normality:
        normality_results = normality_test(residuals)

    return {
        "residuals": residuals,
        "summary": summary,
        "acf": acf_results,
        "ljung_box": ljung_box_results,
        "normality": normality_results,
    }
