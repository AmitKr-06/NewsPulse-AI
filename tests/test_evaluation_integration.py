from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import src.evaluation.evaluator as evaluator


@pytest.fixture
def sample_forecasts():
    return {
        "actual": [10.0, 20.0, 30.0, 40.0],
        "predicted": [11.0, 19.0, 31.0, 39.0],
    }


@pytest.fixture
def stub_diagnostics(monkeypatch):
    result = {
        "residual_summary": {"mean": 0.0},
        "acf": pd.DataFrame({"lag": [0], "acf": [1.0]}),
    }
    monkeypatch.setattr(
        evaluator,
        "run_residual_diagnostics",
        Mock(return_value=result),
    )
    return result


def test_evaluate_forecast_returns_holdout_report(
    sample_forecasts, stub_diagnostics
):
    report = evaluator.evaluate_forecast(**sample_forecasts)

    assert report["evaluation_type"] == "holdout"
    assert report["n_observations"] == 4
    assert set(report["metrics"]) >= {"mae", "rmse", "wape"}
    assert report["diagnostics"] == stub_diagnostics


def test_evaluate_forecast_calculates_expected_metrics(
    sample_forecasts, stub_diagnostics
):
    report = evaluator.evaluate_forecast(**sample_forecasts)

    assert report["metrics"]["mae"] == pytest.approx(1.0)
    assert report["metrics"]["rmse"] == pytest.approx(1.0)


def test_evaluate_forecast_includes_dates(
    sample_forecasts, stub_diagnostics
):
    dates = pd.date_range("2026-01-01", periods=4, freq="D")

    report = evaluator.evaluate_forecast(
        **sample_forecasts,
        dates=dates,
    )

    assert report["dates"] == [str(value) for value in dates]


def test_evaluate_forecast_rejects_empty_actual(stub_diagnostics):
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluator.evaluate_forecast(actual=[], predicted=[])


def test_evaluate_forecast_rejects_unequal_lengths(stub_diagnostics):
    with pytest.raises(ValueError, match="same length"):
        evaluator.evaluate_forecast(
            actual=[1.0, 2.0],
            predicted=[1.0],
        )


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([1.0, np.nan], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, np.inf]),
    ],
)
def test_evaluate_forecast_rejects_non_finite_values(
    actual, predicted, stub_diagnostics
):
    with pytest.raises(ValueError, match="NaN or infinite"):
        evaluator.evaluate_forecast(
            actual=actual,
            predicted=predicted,
        )


def test_evaluate_forecast_rejects_dates_length_mismatch(
    sample_forecasts, stub_diagnostics
):
    with pytest.raises(ValueError, match="dates length"):
        evaluator.evaluate_forecast(
            **sample_forecasts,
            dates=["2026-01-01"],
        )


def test_evaluate_forecast_includes_backtesting(
    sample_forecasts, stub_diagnostics, monkeypatch
):
    backtest = pd.DataFrame({"model": ["naive"], "mae": [2.0]})
    expected = {"folds": 3, "mean_mae": 2.0}
    mocked = Mock(return_value=expected)
    monkeypatch.setattr(evaluator, "evaluate_backtest_results", mocked)

    report = evaluator.evaluate_forecast(
        **sample_forecasts,
        backtest_results=backtest,
    )

    mocked.assert_called_once_with(backtest)
    assert report["backtesting"] == expected


def test_evaluate_forecast_rejects_non_dataframe_backtest(
    sample_forecasts, stub_diagnostics
):
    with pytest.raises(TypeError, match="pandas DataFrame"):
        evaluator.evaluate_forecast(
            **sample_forecasts,
            backtest_results={"mae": 2.0},
        )


def test_evaluate_forecast_includes_prediction_intervals(
    sample_forecasts, stub_diagnostics, monkeypatch
):
    residuals = [-2.0, -1.0, 1.0, 2.0]
    expected = {
        "intervals": pd.DataFrame({"lower_bound": [8.0]}),
        "calibration": {"calibration_samples": 4},
        "evaluation": {"n_observations": 4},
    }
    mocked = Mock(return_value=expected)
    monkeypatch.setattr(evaluator, "build_interval_report", mocked)

    report = evaluator.evaluate_forecast(
        **sample_forecasts,
        calibration_residuals=residuals,
        interval_coverage=0.90,
    )

    mocked.assert_called_once()
    call_kwargs = mocked.call_args.kwargs
    np.testing.assert_allclose(call_kwargs["actual"], sample_forecasts["actual"])
    np.testing.assert_allclose(
        call_kwargs["point_forecasts"], sample_forecasts["predicted"]
    )
    assert call_kwargs["calibration_residuals"] == residuals
    assert call_kwargs["coverage"] == pytest.approx(0.90)
    assert report["prediction_intervals"] is expected


def test_evaluate_forecasting_model_adds_model_metadata(
    sample_forecasts, stub_diagnostics
):
    report = evaluator.evaluate_forecasting_model(
        model_name="EXP-01a Naive",
        **sample_forecasts,
        parameters={"horizon": 7},
        tags={"stage": "validation"},
    )

    assert report["model_name"] == "EXP-01a Naive"
    assert report["parameters"] == {"horizon": 7}
    assert report["tags"] == {"stage": "validation"}


@pytest.mark.parametrize("model_name", ["", " ", None, 123])
def test_evaluate_forecasting_model_rejects_invalid_name(
    sample_forecasts, stub_diagnostics, model_name
):
    with pytest.raises(ValueError, match="non-empty string"):
        evaluator.evaluate_forecasting_model(
            model_name=model_name,
            **sample_forecasts,
        )


def test_evaluate_forecasting_model_logs_to_tracker(
    sample_forecasts, stub_diagnostics
):
    tracker = Mock()
    tracker.log_evaluation.return_value = {
        "run_id": "test-run-001",
        "status": "logged",
    }
    parameters = {"horizon": 7}
    tags = {"stage": "test"}

    report = evaluator.evaluate_forecasting_model(
        model_name="EXP-01a Naive",
        **sample_forecasts,
        parameters=parameters,
        tags=tags,
        tracker=tracker,
    )

    tracker.log_evaluation.assert_called_once()
    call_kwargs = tracker.log_evaluation.call_args.kwargs
    assert call_kwargs["model_name"] == "EXP-01a Naive"
    assert call_kwargs["parameters"] == parameters
    assert call_kwargs["tags"] == tags
    assert report["tracking"]["run_id"] == "test-run-001"


def test_evaluate_forecasting_model_rejects_invalid_tracker(
    sample_forecasts, stub_diagnostics
):
    with pytest.raises(TypeError, match="log_evaluation"):
        evaluator.evaluate_forecasting_model(
            model_name="EXP-01a Naive",
            **sample_forecasts,
            tracker=object(),
        )


def test_compare_validation_results_sorts_ascending():
    results = {
        "model_b": {"metrics": {"wape": 0.20}},
        "model_a": {"metrics": {"wape": 0.10}},
        "model_c": {"metrics": {"wape": 0.15}},
    }

    result = evaluator.compare_validation_results(results)

    assert list(result["model_name"]) == ["model_a", "model_c", "model_b"]
    assert list(result["wape"]) == pytest.approx([0.10, 0.15, 0.20])


def test_compare_validation_results_accepts_flat_metrics():
    results = {
        "model_a": {"mae": 2.0},
        "model_b": {"mae": 1.0},
    }

    result = evaluator.compare_validation_results(results, metric="mae")

    assert list(result["model_name"]) == ["model_b", "model_a"]


def test_compare_validation_results_rejects_empty_results():
    with pytest.raises(ValueError, match="At least one model"):
        evaluator.compare_validation_results({})


def test_compare_validation_results_rejects_non_mapping_result():
    with pytest.raises(TypeError, match="must be a mapping"):
        evaluator.compare_validation_results({"model_a": None})


def test_compare_validation_results_rejects_non_mapping_metrics():
    with pytest.raises(TypeError, match="Metrics"):
        evaluator.compare_validation_results(
            {"model_a": {"metrics": [0.1, 0.2]}}
        )


def test_compare_validation_results_rejects_missing_metric():
    with pytest.raises(KeyError, match="missing"):
        evaluator.compare_validation_results(
            {"model_a": {"metrics": {"mae": 1.0}}},
            metric="wape",
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_compare_validation_results_rejects_non_finite_metric(value):
    with pytest.raises(ValueError, match="not finite"):
        evaluator.compare_validation_results(
            {"model_a": {"metrics": {"wape": value}}}
        )
