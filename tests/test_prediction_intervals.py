import numpy as np
import pandas as pd
import pytest

from src.evaluation.intervals import (
    build_interval_report,
    calculate_calibration_residuals,
    empirical_residual_quantiles,
    evaluate_prediction_intervals,
    generate_prediction_intervals,
)


@pytest.fixture
def calibration_residuals():
    return np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 6.0])


def test_calculate_calibration_residuals():
    result = calculate_calibration_residuals(
        actual=[12, 18, 25],
        predicted=[10, 20, 22],
    )
    np.testing.assert_allclose(result, [2.0, -2.0, 3.0])


def test_calculate_calibration_residuals_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        calculate_calibration_residuals([1, 2], [1])


def test_calculate_calibration_residuals_rejects_non_finite_values():
    with pytest.raises(ValueError, match="NaN or infinite"):
        calculate_calibration_residuals([1, np.nan], [1, 2])


def test_empirical_residual_quantiles(calibration_residuals):
    result = empirical_residual_quantiles(
        calibration_residuals,
        coverage=0.80,
    )

    assert result["coverage"] == pytest.approx(0.80)
    assert result["lower_quantile"] == pytest.approx(0.10)
    assert result["upper_quantile"] == pytest.approx(0.90)
    assert result["lower_residual"] == pytest.approx(
        np.quantile(calibration_residuals, 0.10)
    )
    assert result["upper_residual"] == pytest.approx(
        np.quantile(calibration_residuals, 0.90)
    )
    assert result["calibration_samples"] == 8


def test_empirical_quantiles_support_asymmetric_residuals():
    residuals = np.array([-10.0, -5.0, -2.0, 1.0, 2.0, 3.0, 15.0])

    result = empirical_residual_quantiles(residuals, coverage=0.80)

    assert result["lower_residual"] < 0
    assert result["upper_residual"] > 0
    assert abs(result["lower_residual"]) != pytest.approx(
        abs(result["upper_residual"])
    )


@pytest.mark.parametrize("coverage", [0.0, 1.0, -0.1, 1.1, np.nan, np.inf])
def test_empirical_quantiles_reject_invalid_coverage(
    calibration_residuals, coverage
):
    with pytest.raises(ValueError):
        empirical_residual_quantiles(calibration_residuals, coverage)


def test_empirical_quantiles_require_two_calibration_observations():
    with pytest.raises(ValueError, match="at least 2 observations"):
        empirical_residual_quantiles([1.0], coverage=0.80)


def test_generate_prediction_intervals(calibration_residuals):
    forecasts = np.array([100.0, 110.0, 120.0])

    result = generate_prediction_intervals(
        forecasts,
        calibration_residuals,
        coverage=0.80,
    )

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == [
        "point_forecast",
        "lower_bound",
        "upper_bound",
        "interval_width",
    ]
    assert len(result) == 3
    assert np.all(result["lower_bound"] <= result["point_forecast"] + 1e-12)
    assert np.all(result["upper_bound"] >= result["point_forecast"] - 1e-12)
    assert np.all(result["interval_width"] >= 0)
    assert result.attrs["coverage"] == pytest.approx(0.80)
    assert result.attrs["calibration_samples"] == 8


def test_generate_prediction_intervals_preserves_index(calibration_residuals):
    index = pd.date_range("2026-01-01", periods=3, freq="D")

    result = generate_prediction_intervals(
        [10, 20, 30],
        calibration_residuals,
        index=index,
    )

    pd.testing.assert_index_equal(result.index, index)


def test_generate_prediction_intervals_rejects_invalid_forecasts(
    calibration_residuals,
):
    with pytest.raises(ValueError, match="at least 1 observation"):
        generate_prediction_intervals(
            [],
            calibration_residuals,
        )

    with pytest.raises(ValueError, match="NaN or infinite"):
        generate_prediction_intervals(
            [10, np.inf],
            calibration_residuals,
        )


def test_evaluate_prediction_intervals():
    result = evaluate_prediction_intervals(
        actual=[10, 20, 30, 40],
        lower_bound=[8, 18, 28, 38],
        upper_bound=[12, 22, 32, 42],
        coverage=0.80,
    )

    assert result["nominal_coverage"] == pytest.approx(0.80)
    assert result["empirical_coverage"] == pytest.approx(1.0)
    assert result["empirical_coverage_pct"] == pytest.approx(100.0)
    assert result["mean_interval_width"] == pytest.approx(4.0)
    assert result["median_interval_width"] == pytest.approx(4.0)
    assert result["mean_interval_score"] == pytest.approx(4.0)
    assert result["n_observations"] == 4
    assert result["observations_inside"] == 4
    assert result["observations_outside"] == 0


def test_evaluate_prediction_intervals_penalizes_outside_observations():
    result = evaluate_prediction_intervals(
        actual=[5, 15, 30],
        lower_bound=[10, 10, 10],
        upper_bound=[20, 20, 20],
        coverage=0.80,
    )

    assert result["observations_inside"] == 1
    assert result["observations_outside"] == 2
    assert result["empirical_coverage"] == pytest.approx(1 / 3)
    assert result["mean_interval_score"] > result["mean_interval_width"]


def test_evaluate_prediction_intervals_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_prediction_intervals(
            actual=[1, 2],
            lower_bound=[0],
            upper_bound=[3, 4],
        )


def test_evaluate_prediction_intervals_rejects_reversed_bounds():
    with pytest.raises(ValueError, match="cannot exceed"):
        evaluate_prediction_intervals(
            actual=[10, 20],
            lower_bound=[12, 18],
            upper_bound=[8, 22],
        )


def test_build_interval_report_returns_all_sections(calibration_residuals):
    actual = np.array([100.0, 110.0, 120.0])
    forecasts = np.array([101.0, 109.0, 121.0])
    index = pd.date_range("2026-02-01", periods=3, freq="D")

    result = build_interval_report(
        actual=actual,
        point_forecasts=forecasts,
        calibration_residuals=calibration_residuals,
        coverage=0.80,
        index=index,
    )

    assert set(result) == {"intervals", "calibration", "evaluation"}
    assert isinstance(result["intervals"], pd.DataFrame)
    assert result["calibration"]["calibration_samples"] == 8
    assert result["evaluation"]["n_observations"] == 3
    pd.testing.assert_index_equal(result["intervals"].index, index)


def test_build_interval_report_rejects_unequal_actual_and_forecast_lengths(
    calibration_residuals,
):
    with pytest.raises(ValueError, match="equal lengths"):
        build_interval_report(
            actual=[1, 2, 3],
            point_forecasts=[1, 2],
            calibration_residuals=calibration_residuals,
        )
