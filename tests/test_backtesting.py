import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtesting import (
    compare_backtesting_models,
    evaluate_backtest_results,
    generate_forecast_origins,
    rolling_origin_backtest,
)


@pytest.fixture
def time_series():
    index = pd.date_range("2025-01-01", periods=20, freq="D")
    return pd.Series(np.arange(1.0, 21.0), index=index)


def test_generate_forecast_origins():
    assert generate_forecast_origins(
        series_length=50,
        initial_train_size=29,
        horizon=7,
        step=7,
    ) == [29, 36, 43]


def test_generate_forecast_origins_rejects_invalid_sizes():
    with pytest.raises(ValueError):
        generate_forecast_origins(0, 10)

    with pytest.raises(ValueError):
        generate_forecast_origins(20, 0)

    with pytest.raises(ValueError):
        generate_forecast_origins(20, 10, horizon=0)

    with pytest.raises(ValueError):
        generate_forecast_origins(20, 10, step=0)

    with pytest.raises(ValueError):
        generate_forecast_origins(10, 8, horizon=3)


def test_rolling_backtest_uses_expanding_training_windows(time_series):
    training_sizes = []

    def forecast_fn(training, horizon):
        training_sizes.append(len(training))
        return np.repeat(training.iloc[-1], horizon)

    result = rolling_origin_backtest(
        series=time_series,
        forecast_fn=forecast_fn,
        initial_train_size=10,
        horizon=3,
        step=3,
        model_name="test_model",
    )

    assert training_sizes == [10, 13, 16]
    assert len(result) == 9
    assert result["model"].unique().tolist() == ["test_model"]
    assert result["fold"].unique().tolist() == [1, 2, 3]


def test_rolling_backtest_returns_expected_columns(time_series):
    result = rolling_origin_backtest(
        series=time_series,
        forecast_fn=lambda training, horizon: np.repeat(
            training.iloc[-1], horizon
        ),
        initial_train_size=10,
        horizon=3,
        step=3,
    )

    expected_columns = {
        "model",
        "fold",
        "origin",
        "horizon_step",
        "timestamp",
        "actual",
        "predicted",
    }

    assert expected_columns.issubset(result.columns)
    assert result["horizon_step"].tolist() == [1, 2, 3] * 3


def test_explicit_origins_are_respected(time_series):
    result = rolling_origin_backtest(
        series=time_series,
        forecast_fn=lambda training, horizon: np.repeat(
            training.iloc[-1], horizon
        ),
        initial_train_size=10,
        horizon=2,
        origins=[10, 15],
    )

    assert result["origin"].unique().tolist() == [10, 15]
    assert result["fold"].unique().tolist() == [1, 2]
    assert len(result) == 4


def test_future_observations_are_not_used_for_training(time_series):
    training_windows = []

    def forecast_fn(training, horizon):
        training_windows.append(training.copy())
        return np.repeat(training.iloc[-1], horizon)

    rolling_origin_backtest(
        series=time_series,
        forecast_fn=forecast_fn,
        initial_train_size=10,
        horizon=3,
        origins=[10, 15],
    )

    assert len(training_windows) == 2
    assert len(training_windows[0]) == 10
    assert len(training_windows[1]) == 15

    assert training_windows[0].equals(time_series.iloc[:10])
    assert training_windows[1].equals(time_series.iloc[:15])


def test_rolling_backtest_rejects_invalid_forecast_length(time_series):
    with pytest.raises(ValueError, match="Expected 3 predictions"):
        rolling_origin_backtest(
            time_series,
            lambda training, horizon: [1.0, 2.0],
            initial_train_size=10,
            horizon=3,
        )


def test_rolling_backtest_rejects_non_finite_forecasts(time_series):
    with pytest.raises(ValueError, match="NaN or infinite"):
        rolling_origin_backtest(
            time_series,
            lambda training, horizon: [1.0, np.nan, 3.0],
            initial_train_size=10,
            horizon=3,
        )


def test_rolling_backtest_rejects_invalid_series():
    with pytest.raises(TypeError):
        rolling_origin_backtest(
            [1, 2, 3],
            lambda training, horizon: [1],
            initial_train_size=2,
            horizon=1,
        )

    invalid_series = pd.Series([1.0, np.nan, 3.0])

    with pytest.raises(ValueError, match="NaN or infinite"):
        rolling_origin_backtest(
            invalid_series,
            lambda training, horizon: [1],
            initial_train_size=2,
            horizon=1,
        )


def test_evaluate_backtest_results_returns_fold_and_overall_metrics(
    time_series,
):
    predictions = rolling_origin_backtest(
        series=time_series,
        forecast_fn=lambda training, horizon: np.repeat(
            training.iloc[-1], horizon
        ),
        initial_train_size=10,
        horizon=3,
        step=3,
        model_name="baseline",
    )

    result = evaluate_backtest_results(predictions)

    assert result["model"] == "baseline"
    assert result["total_folds"] == 3
    assert result["total_predictions"] == 9
    assert isinstance(result["overall_metrics"], dict)
    assert isinstance(result["fold_metrics"], pd.DataFrame)
    assert len(result["fold_metrics"]) == 3
    assert "wape" in result["overall_metrics"]
    assert "mae" in result["fold_metrics"].columns


def test_evaluate_backtest_results_rejects_invalid_input():
    with pytest.raises(ValueError, match="Missing required columns"):
        evaluate_backtest_results(pd.DataFrame({"actual": [1]}))

    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_backtest_results(
            pd.DataFrame(
                columns=["model", "fold", "actual", "predicted"]
            )
        )

    multiple_models = pd.DataFrame(
        {
            "model": ["model_a", "model_b"],
            "fold": [1, 1],
            "actual": [10.0, 20.0],
            "predicted": [11.0, 19.0],
        }
    )

    with pytest.raises(ValueError, match="one model at a time"):
        evaluate_backtest_results(multiple_models)


def test_compare_backtesting_models(time_series):
    models = {
        "poor_model": lambda training, horizon: np.zeros(horizon),
        "good_model": lambda training, horizon: np.repeat(
            training.iloc[-1] + 1, horizon
        ),
    }

    result = compare_backtesting_models(
        series=time_series,
        forecasting_models=models,
        initial_train_size=10,
        horizon=3,
        step=3,
    )

    assert set(result["model"]) == {"poor_model", "good_model"}
    assert len(result) == 2
    assert "wape" in result.columns
    assert result.iloc[0]["wape"] <= result.iloc[1]["wape"]


def test_compare_backtesting_models_requires_models(time_series):
    with pytest.raises(ValueError, match="At least one forecasting model"):
        compare_backtesting_models(
            series=time_series,
            forecasting_models={},
            initial_train_size=10,
        )
