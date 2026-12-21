import numpy as np
import pandas as pd
import pytest

from src.evaluation.diagnostics import (
    calculate_acf,
    calculate_residuals,
    ljung_box_test,
    normality_test,
    residual_summary,
    run_residual_diagnostics,
)


@pytest.fixture
def residuals():
    return np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5, 0.8, -0.8])


def test_calculate_residuals():
    result = calculate_residuals(
        actual=[10, 20, 30],
        predicted=[8, 22, 27],
    )
    np.testing.assert_allclose(result, [2.0, -2.0, 3.0])


def test_calculate_residuals_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="equal"):
        calculate_residuals([1, 2], [1])

    with pytest.raises(ValueError, match="one-dimensional"):
        calculate_residuals([[1, 2]], [[1, 2]])

    with pytest.raises(ValueError, match="numeric"):
        calculate_residuals(["invalid"], [1])

    with pytest.raises(ValueError, match="Actual values"):
        calculate_residuals([np.nan, 2], [1, 2])

    with pytest.raises(ValueError, match="Predicted values"):
        calculate_residuals([1, 2], [1, np.inf])


def test_residual_summary(residuals):
    result = residual_summary(residuals)

    assert result["count"] == len(residuals)
    assert result["mean"] == pytest.approx(np.mean(residuals))
    assert result["std"] == pytest.approx(np.std(residuals, ddof=1))
    assert result["variance"] == pytest.approx(np.var(residuals, ddof=1))
    assert result["minimum"] == pytest.approx(np.min(residuals))
    assert result["maximum"] == pytest.approx(np.max(residuals))
    assert result["median"] == pytest.approx(np.median(residuals))
    assert result["mae"] == pytest.approx(np.mean(np.abs(residuals)))
    assert result["rmse"] == pytest.approx(np.sqrt(np.mean(residuals ** 2)))


@pytest.mark.parametrize(
    "invalid",
    [
        [1.0],
        [[1.0, 2.0], [3.0, 4.0]],
        [1.0, np.nan, 2.0],
        [1.0, np.inf, 2.0],
        ["invalid", "values"],
    ],
)
def test_residual_summary_rejects_invalid_residuals(invalid):
    with pytest.raises(ValueError):
        residual_summary(invalid)


def test_calculate_acf_returns_expected_columns(residuals):
    result = calculate_acf(residuals, nlags=5)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["lag", "autocorrelation"]
    assert result["lag"].tolist() == [0, 1, 2, 3, 4, 5]
    assert result.iloc[0]["autocorrelation"] == pytest.approx(1.0)


@pytest.mark.parametrize("nlags", [0, -1, 10])
def test_calculate_acf_rejects_invalid_lags(residuals, nlags):
    with pytest.raises(ValueError):
        calculate_acf(residuals, nlags=nlags)


def test_calculate_acf_rejects_non_integer_lags(residuals):
    with pytest.raises(ValueError, match="integer"):
        calculate_acf(residuals, nlags=2.5)


def test_ljung_box_returns_expected_structure(residuals):
    result = ljung_box_test(residuals, lags=5)

    assert result["test"] == "Ljung-Box"
    assert result["lag"] == 5
    assert result["model_df"] == 0
    assert np.isfinite(result["statistic"])
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["significance_level"] == 0.05
    assert isinstance(result["autocorrelation_detected"], bool)


def test_ljung_box_rejects_invalid_lags(residuals):
    with pytest.raises(ValueError):
        ljung_box_test(residuals, lags=0)

    with pytest.raises(ValueError):
        ljung_box_test(residuals, lags=len(residuals))


def test_ljung_box_rejects_invalid_model_degrees_of_freedom(residuals):
    with pytest.raises(ValueError):
        ljung_box_test(residuals, lags=5, model_df=-1)

    with pytest.raises(ValueError):
        ljung_box_test(residuals, lags=5, model_df=5)


def test_normality_test_handles_insufficient_sample_size():
    result = normality_test([1.0, -1.0, 0.5, -0.5])

    assert result["test"] == "D'Agostino-Pearson"
    assert result["status"] == "insufficient_sample_size"
    assert result["statistic"] is None
    assert result["p_value"] is None
    assert result["normality_rejected"] is None
    assert result["required_observations"] == 8
    assert result["observed_observations"] == 4


def test_normality_test_runs_with_sufficient_observations(residuals):
    result = normality_test(residuals)

    assert result["test"] == "D'Agostino-Pearson"
    assert np.isfinite(result["statistic"])
    assert 0.0 <= result["p_value"] <= 1.0
    assert isinstance(result["normality_rejected"], bool)


def test_run_residual_diagnostics_returns_complete_report():
    actual = np.arange(1.0, 31.0)
    predicted = actual + np.sin(actual)

    result = run_residual_diagnostics(
        actual,
        predicted,
        acf_lags=10,
        ljung_box_lags=5,
    )

    assert set(result) == {
        "residuals",
        "summary",
        "acf",
        "ljung_box",
        "normality",
    }
    assert len(result["residuals"]) == 30
    assert result["summary"]["count"] == 30
    assert isinstance(result["acf"], pd.DataFrame)
    assert result["ljung_box"]["lag"] == 5
    assert result["normality"] is not None


def test_run_residual_diagnostics_can_disable_normality():
    actual = np.arange(1.0, 21.0)
    predicted = actual + np.resize(np.array([0.2, 0.5, -0.3, 0.8]), len(actual))

    result = run_residual_diagnostics(
        actual,
        predicted,
        include_normality=False,
    )

    assert result["normality"] is None


def test_run_residual_diagnostics_adapts_lags_for_short_series():
    actual = np.array([10.0, 12.0, 15.0, 17.0, 20.0])
    predicted = np.array([9.0, 10.0, 14.5, 15.0, 18.0])

    result = run_residual_diagnostics(
        actual,
        predicted,
        acf_lags=20,
        ljung_box_lags=10,
    )

    assert len(result["acf"]) == 5
    assert result["acf"]["lag"].max() == 4
    assert result["ljung_box"]["lag"] == 4
    assert result["normality"]["status"] == "insufficient_sample_size"


def test_run_residual_diagnostics_skips_ljung_box_when_model_df_is_too_large():
    result = run_residual_diagnostics(
        actual=np.arange(1.0, 8.0),
        predicted=np.arange(1.0, 8.0) + np.array([1, 2, 0, 3, 1, 4, 2]),
        acf_lags=3,
        ljung_box_lags=3,
        model_df=3,
    )

    assert result["ljung_box"] is None


def test_run_residual_diagnostics_rejects_invalid_lag_arguments():
    actual = np.arange(1.0, 12.0)
    predicted = actual + np.resize(np.array([0.2, 0.5, -0.3, 0.8]), len(actual))

    with pytest.raises(ValueError):
        run_residual_diagnostics(actual, predicted, acf_lags=-1)

    with pytest.raises(ValueError):
        run_residual_diagnostics(actual, predicted, ljung_box_lags=0)

    with pytest.raises(ValueError):
        run_residual_diagnostics(actual, predicted, model_df=-1)

    with pytest.raises(TypeError):
        run_residual_diagnostics(actual, predicted, acf_lags=2.5)


def test_run_residual_diagnostics_requires_at_least_two_observations():
    with pytest.raises(ValueError, match="At least two residual observations"):
        run_residual_diagnostics([1.0], [1.0])
